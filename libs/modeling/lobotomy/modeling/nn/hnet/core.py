import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return (
            x.float()
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
            * self.weight.float()
        ).to(x.dtype)


class Mamba2(nn.Module):
    def __init__(
        self,
        width,
        *,
        state_size=128,
        head_dim=64,
        expand=2,
        groups=1,
        conv_size=4,
        backend="auto",
        norm_before_gate=False,
    ):
        super().__init__()
        self.width, self.inner = width, width * expand
        if self.inner % head_dim or (self.inner // head_dim) % groups:
            raise ValueError("Mamba-2 width/head/group dimensions are incompatible")
        if min(state_size, head_dim, groups, conv_size) < 1 or backend not in (
            "auto",
            "torch",
            "fla",
        ):
            raise ValueError("Invalid Mamba-2 configuration")
        self.heads, self.head_dim = self.inner // head_dim, head_dim
        self.state_size, self.groups, self.conv_size = state_size, groups, conv_size
        self.backend = backend
        self.norm_before_gate = norm_before_gate
        self.conv_dim = self.inner + 2 * groups * state_size
        self.in_proj = nn.Linear(width, self.inner + self.conv_dim + self.heads, bias=False)
        self.conv_weight = nn.Parameter(torch.empty(self.conv_dim, conv_size))
        self.conv_bias = nn.Parameter(torch.zeros(self.conv_dim))
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm = RMSNorm(self.inner)
        self.out_proj = nn.Linear(self.inner, width, bias=False)
        for p in (self.A_log, self.dt_bias, self.D):
            p._no_weight_decay = True
        self.reset_parameters()

    def reset_parameters(self):
        for parameter in (self.A_log, self.dt_bias, self.D):
            parameter._no_weight_decay = True
        with torch.no_grad():
            nn.init.uniform_(
                self.conv_weight, -1 / math.sqrt(self.conv_size), 1 / math.sqrt(self.conv_size)
            )
            self.conv_bias.zero_()
            self.A_log.copy_(torch.empty_like(self.A_log).uniform_(1, 16).log())
            dt = torch.empty_like(self.dt_bias).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            self.D.fill_(1)

    def forward(self, x, state=None, use_cache=False):
        batch, length, _ = x.shape
        if not length:
            return x, state
        gate, conv, dt = self.in_proj(x).split([self.inner, self.conv_dim, self.heads], -1)
        previous = (
            conv.new_zeros(batch, self.conv_dim, self.conv_size - 1)
            if state is None
            else state["conv"]
        )
        conv_input = torch.cat((previous, conv.transpose(1, 2)), -1)
        conv_state = (
            conv_input[:, :, -(self.conv_size - 1) :]
            if self.conv_size > 1
            else conv_input[:, :, :0]
        )
        use_fla = self.backend == "fla" or (self.backend == "auto" and x.is_cuda)
        if use_fla:
            if not x.is_cuda:
                raise ValueError("The FLA backend requires CUDA")
            try:
                from fla.modules.causal_conv1d import causal_conv1d
                from fla.ops.simple_gla import chunk_simple_gla, fused_recurrent_simple_gla
            except ImportError as exc:
                if self.backend == "fla":
                    raise ImportError(
                        "Install the modeling fla extra to use accelerated Mamba-2"
                    ) from exc
                use_fla = False
        if use_fla:
            conv, final_conv = causal_conv1d(
                x=conv.contiguous(),
                weight=self.conv_weight.to(conv.dtype),
                bias=self.conv_bias.to(conv.dtype),
                initial_state=F.pad(previous, (1, 0)).contiguous() if state is not None else None,
                output_final_state=use_cache,
                activation="silu",
                backend="triton",
            )
            if use_cache:
                conv_state = final_conv[:, :, 1:]
        else:
            conv = F.silu(
                F.conv1d(
                    conv_input,
                    self.conv_weight[:, None].to(conv.dtype),
                    self.conv_bias.to(conv.dtype),
                    groups=self.conv_dim,
                ).transpose(1, 2)
            )
        value, b, c = conv.split(
            [self.inner, self.groups * self.state_size, self.groups * self.state_size], -1
        )
        value = value.reshape(batch, length, self.heads, self.head_dim)
        b = b.reshape(batch, length, self.groups, self.state_size).repeat_interleave(
            self.heads // self.groups, 2
        )
        c = c.reshape(batch, length, self.groups, self.state_size).repeat_interleave(
            self.heads // self.groups, 2
        )
        dt = F.softplus(dt.float() + self.dt_bias.float())
        decay = -self.A_log.float().exp() * dt
        recurrent = (
            x.new_zeros(batch, self.heads, self.state_size, self.head_dim, dtype=torch.float32)
            if state is None
            else state["ssm"]
        )
        if use_fla:
            operation = (
                fused_recurrent_simple_gla if use_cache and length == 1 else chunk_simple_gla
            )
            y, final = operation(
                q=c.contiguous(),
                k=b.contiguous(),
                v=(value * dt[..., None]).to(value.dtype).contiguous(),
                g=decay.contiguous(),
                scale=1.0,
                initial_state=recurrent,
                output_final_state=use_cache,
            )
            recurrent = final
        else:
            outputs = []
            for t in range(length):
                recurrent = (
                    recurrent * decay[:, t, :, None, None].exp()
                    + b[:, t].float()[..., None]
                    * (value[:, t].float() * dt[:, t, :, None])[..., None, :]
                )
                outputs.append(torch.einsum("bhk,bhkv->bhv", c[:, t].float(), recurrent))
            y = torch.stack(outputs, 1)
        y = y + value.float() * self.D.float()[None, None, :, None]
        y = y.flatten(2).to(x.dtype)
        gated = y if self.norm_before_gate else y * F.silu(gate)
        grouped = gated.float().reshape(batch, length, self.groups, -1)
        y = (
            grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.norm.eps)
        ).flatten(2)
        y = (y * self.norm.weight.float()).to(x.dtype)
        if self.norm_before_gate:
            y = y * F.silu(gate)
        return self.out_proj(y), {"conv": conv_state, "ssm": recurrent} if use_cache else None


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
        ratios = [ratio_loss * self.ratio_weight] + ratios
        metrics = [(x.shape[1], indices.numel(), p.detach().sum(), ratio_loss.detach())] + metrics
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
            for start, end in zip(boundaries[:-1], boundaries[1:]):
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
