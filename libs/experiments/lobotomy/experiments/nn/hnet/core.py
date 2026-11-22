"""Experimental H-Net architecture (hierarchical byte-level model).

The shared Mamba-2 and RMSNorm kernels live in :mod:`lobotomy.modeling.nn.mamba_core`.
"""

import itertools

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from lobotomy.modeling.nn.mamba_core import Mamba2, RMSNorm


class Attention(nn.Module):
    def __init__(
        self,
        width,
        *,
        n_heads=8,
        n_kv_heads=None,
        head_dim=None,
        window=None,
        rope_theta=500000.0,
        qk_norm=True,
    ):
        super().__init__()
        if width < 1 or n_heads < 1 or (n_kv_heads is not None and n_kv_heads < 1):
            raise ValueError("Attention dimensions must be positive")
        self.heads, self.kv_heads = n_heads, n_kv_heads or n_heads
        self.head_dim = head_dim or width // n_heads
        if self.heads % self.kv_heads or self.head_dim < 2 or self.head_dim % 2:
            raise ValueError("Attention requires divisible KV heads and an even head dimension")
        self.window, self.rope_theta = window, rope_theta
        self.q_proj = nn.Linear(width, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.heads * self.head_dim, width, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()

    def rotate(self, x, offset):
        pos = torch.arange(offset, offset + x.shape[2], device=x.device, dtype=torch.float32)
        freq = self.rope_theta ** (
            -torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32) / self.head_dim
        )
        phase = pos[:, None] * freq
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        a, b = x.chunk(2, -1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

    def forward(self, x, state=None, use_cache=False):
        b, t, _ = x.shape
        offset = 0 if state is None else state["length"]
        q = self.rotate(
            self.q_norm(self.q_proj(x).view(b, t, self.heads, self.head_dim)).transpose(1, 2),
            offset,
        )
        k = self.rotate(
            self.k_norm(self.k_proj(x).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2),
            offset,
        )
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if state is not None:
            k, v = torch.cat((state["k"], k), 2), torch.cat((state["v"], v), 2)
        start = offset + t - k.shape[2]
        positions = torch.arange(offset, offset + t, device=x.device)[:, None]
        keys = torch.arange(start, offset + t, device=x.device)[None, :]
        mask = keys <= positions
        if self.window:
            mask = mask & (keys > positions - self.window)
        y = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(self.heads // self.kv_heads, 1),
            v.repeat_interleave(self.heads // self.kv_heads, 1),
            attn_mask=mask,
        )
        keep = self.window or k.shape[2]
        cache = (
            {"k": k[:, :, -keep:], "v": v[:, :, -keep:], "length": offset + t}
            if use_cache
            else None
        )
        return self.out_proj(y.transpose(1, 2).reshape(b, t, -1)), cache


class Block(nn.Module):
    mixer_types = {"mamba2": Mamba2, "attention": Attention}

    @classmethod
    def register_mixer(cls, name, mixer_type):
        if name in cls.mixer_types:
            raise ValueError(f"Mixer already registered: {name}")
        cls.mixer_types[name] = mixer_type

    def __init__(self, width, config):
        super().__init__()
        options = dict(config)
        kind = options.pop("kind")
        hidden = options.pop("hidden_size", 4 * width)
        self.norm = RMSNorm(width)
        self.mixer = self.mixer_types[kind](width, **options)
        self.ff_norm = RMSNorm(width) if kind == "attention" else None
        if self.ff_norm is not None:
            self.w1, self.w3, self.w2 = (
                nn.Linear(width, hidden, bias=False),
                nn.Linear(width, hidden, bias=False),
                nn.Linear(hidden, width, bias=False),
            )

    def forward(self, x, state=None, use_cache=False):
        y, state = self.mixer(self.norm(x), state, use_cache)
        x = x + y
        if self.ff_norm is not None:
            y = self.ff_norm(x)
            x = x + self.w2(F.silu(self.w1(y)) * self.w3(y))
        return x, state


class Stack(nn.Module):
    def __init__(self, width, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(Block(width, config) for config in blocks)
        self.norm = RMSNorm(width)
        self.checkpoint_blocks = False

    def forward(self, x, state=None, use_cache=False):
        states = []
        for i, block in enumerate(self.blocks):
            previous = None if state is None else state[i]
            if self.checkpoint_blocks and self.training and not use_cache:
                x = checkpoint(lambda value, module=block: module(value)[0], x, use_reentrant=False)
                current = None
            else:
                x, current = block(x, previous, use_cache)
            states.append(current)
        return self.norm(x), states if use_cache else None


class Stage(nn.Module):
    def __init__(self, stages, backbone):
        super().__init__()
        cfg = stages[0]
        self.width, self.ratio = cfg["width"], cfg["compression_ratio"]
        self.ratio_weight = cfg.get("ratio_loss_weight", 0.03)
        self.encoder, self.decoder = (
            Stack(self.width, cfg["encoder"]),
            Stack(self.width, cfg["decoder"]),
        )
        self.router = nn.Linear(self.width, 1)
        self.skip = nn.Linear(self.width, self.width, bias=False)
        inner_width = stages[1]["width"] if len(stages) > 1 else backbone["width"]
        if self.width < 1 or inner_width < self.width or self.ratio <= 1 or self.ratio_weight < 0:
            raise ValueError(
                "Stage widths must increase inward and compression ratios must exceed one"
            )
        self.extra = nn.Parameter(torch.zeros(inner_width - self.width))
        self.inner = (
            Stage(stages[1:], backbone)
            if len(stages) > 1
            else Stack(inner_width, backbone["blocks"])
        )
        self.reset_routing()

    def reset_routing(self):
        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.zeros_(self.router.bias)
        nn.init.normal_(self.skip.weight, std=0.001)
        nn.init.zeros_(self.extra)

    def forward(self, x, state=None, use_cache=False):
        h, enc_state = self.encoder(x, None if state is None else state["encoder"], use_cache)
        p = self.router(h).squeeze(-1).float().sigmoid()
        selected = p >= 0.5
        first = state is None
        if first:
            selected = selected.clone()
            selected[:, 0] = True
        indices = selected[0].nonzero().flatten()
        compressed = h[:, indices]
        compressed = torch.cat((compressed, self.extra.to(h.dtype).expand(1, len(indices), -1)), -1)
        inner_state = None if state is None else state["inner"]
        ratios, metrics = [], []
        if indices.numel():
            if isinstance(self.inner, Stage):
                z, inner_state, ratios, metrics = self.inner(compressed, inner_state, use_cache)
            else:
                z, inner_state = self.inner(compressed, inner_state, use_cache)
            z = z[..., : self.width]
        last = h.new_zeros(1, self.width, dtype=torch.float32) if state is None else state["last"]
        if indices.numel():
            probability = p[:, indices, None]
            if first:
                probability = torch.cat(
                    (torch.ones_like(probability[:, :1]), probability[:, 1:]), 1
                )
            decay = 1 - probability
            prefix = probability * z.float()
            offset = 1
            while offset < indices.numel():
                prefix = torch.cat(
                    (
                        prefix[:, :offset],
                        prefix[:, offset:] + decay[:, offset:] * prefix[:, :-offset],
                    ),
                    1,
                )
                decay = torch.cat((decay[:, :offset], decay[:, offset:] * decay[:, :-offset]), 1)
                offset *= 2
            smoothed = prefix + decay * last[:, None]
            values = torch.cat((last[:, None], smoothed), 1)
            last = smoothed[:, -1]
        else:
            values = last[:, None]
        smooth = values[:, selected.long().cumsum(-1)[0]]
        confidence = torch.where(selected, p, 1 - p)
        confidence = confidence + (1 - confidence).detach()
        merged = self.skip(h) + (smooth * confidence[..., None]).to(h.dtype)
        output, dec_state = self.decoder(
            merged, None if state is None else state["decoder"], use_cache
        )
        eligible_p, eligible_b = (p[:, 1:], selected[:, 1:]) if first else (p, selected)
        if eligible_p.numel():
            f, g = eligible_b.float().mean().detach(), eligible_p.mean()
            ratio_loss = (
                self.ratio / (self.ratio - 1) * ((self.ratio - 1) * f * g + (1 - f) * (1 - g))
            )
        else:
            ratio_loss = p.sum() * 0
        ratios = [ratio_loss * self.ratio_weight, *ratios]
        metrics = [(x.shape[1], indices.numel(), p.detach().sum(), ratio_loss.detach()), *metrics]
        current = (
            {"encoder": enc_state, "decoder": dec_state, "inner": inner_state, "last": last}
            if use_cache
            else None
        )
        return output, current, ratios, metrics


class HNetCore(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config_dict = config
        self.vocab_size = config["vocab_size"]
        width = config["stages"][0]["width"]
        self.embeddings = nn.Embedding(self.vocab_size, width)
        self.hierarchy = Stage(config["stages"], config["backbone"])
        self.lm_head = nn.Linear(width, self.vocab_size, bias=False)
        if config.get("tie_word_embeddings", True):
            self.lm_head.weight = self.embeddings.weight

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)
        for module in self.modules():
            if isinstance(module, Mamba2):
                module.reset_parameters()
            elif isinstance(module, Stage):
                module.reset_routing()

    def forward_core(
        self,
        input_ids,
        attention_mask=None,
        cache=None,
        use_cache=False,
        cu_doc_lens=None,
        loss_mask=None,
    ):
        batch, length = input_ids.shape
        mask = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is None
            else attention_mask.bool()
        )
        output = self.embeddings.weight.new_zeros(batch, length, self.vocab_size)
        auxiliary = self.embeddings.weight.sum() * 0
        states = [None] * batch if cache is None else list(cache)
        metrics = []
        if cu_doc_lens is not None and use_cache:
            raise ValueError("Packed document metadata cannot be used with inference caches")
        cuts = None if cu_doc_lens is None else set(cu_doc_lens.tolist())
        for row in range(batch):
            valid = mask[row].nonzero().flatten()
            boundaries = [0]
            if cuts is not None:
                boundaries += [
                    j for j in range(1, len(valid)) if row * length + int(valid[j]) in cuts
                ]
            boundaries.append(len(valid))
            for start, end in itertools.pairwise(boundaries):
                positions = valid[start:end]
                if not len(positions):
                    continue
                h = self.embeddings(input_ids[row : row + 1, positions])
                h, current, ratios, stat = self.hierarchy(
                    h, states[row] if use_cache else None, use_cache
                )
                output[row, positions] = self.lm_head(h)[0]
                weight = len(positions) if loss_mask is None else loss_mask[row, positions].sum()
                auxiliary = auxiliary + sum(ratios) * weight
                metrics.append(stat)
                if use_cache:
                    states[row] = current
        return output, auxiliary, states if use_cache else None, metrics
