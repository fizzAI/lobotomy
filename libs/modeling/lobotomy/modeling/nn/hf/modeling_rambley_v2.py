"""Portable Hugging Face Rambley v2 backbone and causal language model.

Only PyTorch and Transformers are required by exported checkpoints. The backbone
owns token embeddings, decoder layers, and final normalization; the causal LM
adds the vocabulary projection and optional, independently usable MTP modules.

The hyperconnection gates here duplicate
:mod:`lobotomy.modeling.nn.hyper_connection` on purpose: an exported checkpoint has to
run without the ``lobotomy`` packages installed, so it cannot import them. Keep the two in
sync; the golden tests compare the exported model against the trained one.
"""

import json
import math
from functools import lru_cache
from types import SimpleNamespace
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoModelForCausalLM, PreTrainedModel
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)

from .config_rambley_v2 import RambleyV2Config

_ZERO_CENTRED_SILU_OFFSET = 1.15


def compute_rotary_parameters(base, dim, hope_length=None, scaling=None, device=None):
    """Return inverse frequencies and Q/K magnitude scaling with a fixed HoPE mask.

    HoPE's mask is selected on the original grid (https://arxiv.org/abs/2410.21216),
    then composed with PI or YaRN (https://arxiv.org/abs/2309.00071). This preserves
    position-independent bands even when interpolation crosses the cutoff.
    """
    original = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    inv_freq, attention_factor = original, 1.0
    if scaling is not None:
        factor = scaling["factor"]
        if scaling["rope_type"] == "linear":
            inv_freq = original / factor
            attention_factor = scaling.get("attention_factor", 1.0)
        elif scaling["rope_type"] == "yarn" and factor != 1:
            old_length = scaling["original_max_position_embeddings"]

            def correction_dim(rotations):
                return dim * math.log(old_length / (rotations * 2 * math.pi)) / (2 * math.log(base))

            low = max(math.floor(correction_dim(scaling["beta_fast"])), 0)
            high = min(math.ceil(correction_dim(scaling["beta_slow"])), dim // 2 - 1)
            ramp = (
                (torch.arange(dim // 2, device=device).float() - low) / max(high - low, 1e-3)
            ).clamp(0, 1)
            inv_freq = original / factor * ramp + original * (1 - ramp)
            attention_factor = scaling.get("attention_factor", 1 + 0.1 * math.log(factor))
        elif scaling["rope_type"] != "yarn":
            raise ValueError("Standalone rotary embeddings support only PI or YaRN scaling")
    if hope_length is not None:
        inv_freq = torch.where(original >= 2 * math.pi / hope_length, inv_freq, 0.0)
    return inv_freq, attention_factor


class RambleyV2RMSNorm(nn.Module):
    """Native RMSNorm rounding order, including full precision affine multiplication."""

    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        """Normalize in float32 and return the input dtype."""
        with torch.autocast(x.device.type, enabled=False):
            work = x.float()
            work = work * torch.rsqrt(work.square().mean(-1, keepdim=True) + self.eps)
            return (work * self.weight.float()).to(x.dtype)


class RambleyV2AttentionResidual(nn.Module):
    """Attend over depth using learned queries and RMS-normalized keys."""

    def __init__(self, size, eps):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(size))
        self.key_scale = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, values):
        """Reduce the depth axis in full precision."""
        work = values.to(torch.float64 if values.dtype == torch.float64 else torch.float32)
        query = self.key_scale.to(work.dtype) * self.query.to(work.dtype)
        logits = (work * query).sum(-1) * torch.rsqrt(work.square().mean(-1) + self.eps)
        return (logits.softmax(0).unsqueeze(-1) * work).sum(0).to(values.dtype)


class RambleyV2RotaryEmbedding(nn.Module):
    """Lazy, float32 RoPE/HoPE tables shared by layers with identical frequencies.

    Tables grow geometrically for ordinary contiguous positions. Explicit position
    IDs use the same cached frequencies without allocating a table up to an
    arbitrarily large position. Buffers are disposable and excluded from weights.
    """

    def __init__(self, cfg, max_position_embeddings):
        super().__init__()
        self.cfg = cfg
        self.max_position_embeddings = max_position_embeddings
        self.attention_factor = 1.0
        for name in ("inv_freq", "cos_cached", "sin_cached"):
            self.register_buffer(name, torch.empty(0, dtype=torch.float32), persistent=False)

    def _apply(self, fn, recurse=True):
        # A model.half()/bfloat16() must never round the frequency grid. Drop
        # tables on device/dtype changes and rebuild directly on the next device.
        for name in ("inv_freq", "cos_cached", "sin_cached"):
            setattr(self, name, torch.empty(0, device=self.inv_freq.device))
        return super()._apply(fn, recurse=recurse)

    @torch.no_grad()
    def forward(self, position_ids, sequence_length=None):
        """Return full-precision cosine/sine rotations for the supplied positions."""
        device = position_ids.device
        if self.inv_freq.is_meta or self.inv_freq.device != device or not self.inv_freq.numel():
            self.inv_freq, self.attention_factor = compute_rotary_parameters(
                self.cfg["rope_theta"],
                self.cfg["head_dim"],
                self.cfg.get("hope_length"),
                self.cfg.get("rope_scaling"),
                device=device,
            )
            self.cos_cached = torch.empty(0, device=device)
            self.sin_cached = torch.empty(0, device=device)
        device_type = device.type if device.type != "mps" else "cpu"
        with torch.autocast(device_type, enabled=False):
            if sequence_length is None:
                phases = position_ids.float().unsqueeze(-1) * self.inv_freq
                phases = torch.cat((phases, phases), -1)
                return phases.cos() * self.attention_factor, phases.sin() * self.attention_factor
            if sequence_length > self.cos_cached.shape[0]:
                capacity = max(
                    sequence_length,
                    2 * self.cos_cached.shape[0],
                    min(self.max_position_embeddings, 256),
                )
                phases = torch.arange(capacity, device=device).float().unsqueeze(-1) * self.inv_freq
                phases = torch.cat((phases, phases), -1)
                self.cos_cached = phases.cos() * self.attention_factor
                self.sin_cached = phases.sin() * self.attention_factor
            shape = (*position_ids.shape, -1)
            positions = position_ids.reshape(-1)
            return (
                self.cos_cached.index_select(0, positions).view(shape),
                self.sin_cached.index_select(0, positions).view(shape),
            )


def _apply_rotary_pos_emb(q, k, position_embeddings):
    cos, sin = (value.unsqueeze(2) for value in position_embeddings)
    device_type = q.device.type if q.device.type != "mps" else "cpu"
    with torch.autocast(device_type, enabled=False):
        rotated = []
        for value in (q, k):
            first, second = value.chunk(2, dim=-1)
            rotated.append(
                (value.float() * cos + torch.cat((-second, first), -1).float() * sin).to(
                    value.dtype
                )
            )
    return rotated


def _attn_implementation(config) -> str:
    """The attention implementation transformers chose for this config."""
    # transformers keeps this on the config but exposes no public accessor for it.
    return config._attn_implementation  # noqa: SLF001


def _prepare_attention_mask(length, key_length, past_length, window, attention_mask, device):
    # SDPA's causal flag aligns non-square matrices at the upper left, so only
    # use it for prefill. A one-token decode can attend to all existing keys.
    if attention_mask is None and window == -1:
        if past_length == 0:
            return None, length > 1
        if length == 1:
            return None, False
    query_pos = torch.arange(past_length, past_length + length, device=device)
    key_pos = torch.arange(key_length, device=device)
    mask = key_pos[None, :] <= query_pos[:, None]
    if window != -1:
        mask &= key_pos[None, :] >= query_pos[:, None] - window
    mask = mask[None, None]
    if attention_mask is not None:
        if attention_mask.ndim != 2 or attention_mask.shape[-1] < key_length:
            raise ValueError(
                "attention_mask must cover the complete cached sequence (batch, sequence)"
            )
        mask = mask & attention_mask[:, None, None, :key_length].bool()
    return mask, False


def _prepare_flex_mask(length, key_length, past_length, window, attention_mask, device):
    from torch.nn.attention.flex_attention import create_block_mask

    if attention_mask is not None:
        if attention_mask.ndim != 2 or attention_mask.shape[-1] < key_length:
            raise ValueError(
                "attention_mask must cover the complete cached sequence (batch, sequence)"
            )
        padding_mask = attention_mask[:, :key_length].bool()
    else:
        padding_mask = None

    def mask_mod(batch, _head, query, key):
        position = query + past_length
        valid = key <= position
        if window != -1:
            valid = valid & (key >= position - window)
        if padding_mask is not None:
            valid = valid & padding_mask[batch, key.clamp(max=key_length - 1)]
        return valid

    return create_block_mask(
        mask_mod,
        B=None if padding_mask is None else padding_mask.shape[0],
        H=None,
        Q_LEN=length,
        KV_LEN=key_length,
        device=device,
    ), False


@lru_cache(maxsize=1)
def _compiled_flex_attention():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=False)


class RambleyV2Attention(nn.Module):
    """Grouped-query attention with Q/K normalization, output gating, and sinks."""

    def __init__(self, config, cfg, layer_idx):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.config = config
        q_size = cfg["n_heads"] * cfg["head_dim"]
        kv_size = cfg["n_kv_heads"] * cfg["head_dim"]
        expansion = cfg.get("virtual_expansion")
        postmix_rank = cfg.get("postmix_rank")
        physical_heads = cfg["n_heads"] // expansion if expansion is not None else cfg["n_heads"]
        self.q_proj = nn.Linear(config.hidden_size, physical_heads * cfg["head_dim"], bias=False)
        self.register_parameter(
            "premix",
            nn.Parameter(torch.empty(expansion, cfg["head_dim"], cfg["head_dim"]))
            if expansion is not None
            else None,
        )
        self.register_parameter(
            "postmix_a",
            nn.Parameter(torch.empty(cfg["n_heads"], postmix_rank))
            if postmix_rank is not None
            else None,
        )
        self.register_parameter(
            "postmix_b",
            nn.Parameter(torch.empty(cfg["n_heads"], postmix_rank))
            if postmix_rank is not None
            else None,
        )
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.o_proj = nn.Linear(q_size, config.hidden_size, bias=False)
        norm_dim = cfg["head_dim"] if cfg["use_head_qk_norm"] else None
        self.q_norm = RambleyV2RMSNorm(norm_dim or q_size, cfg["eps"]) if cfg["qk_norm"] else None
        self.k_norm = RambleyV2RMSNorm(norm_dim or kv_size, cfg["eps"]) if cfg["qk_norm"] else None
        gate_size = cfg["n_heads"] if cfg["gate"] == "headwise" else q_size
        self.gate_proj = (
            nn.Linear(config.hidden_size, gate_size, bias=False) if cfg["gate"] else None
        )
        self.register_parameter(
            "sink_bias",
            nn.Parameter(torch.zeros(cfg["n_heads"])) if cfg.get("use_attention_sink") else None,
        )

    def forward(
        self,
        x,
        position_embeddings,
        attention_mask,
        is_causal,
        cache,
        output_attentions=False,
        cache_layer_idx=None,
    ):
        """Apply attention and append compact, unreplicated K/V tensors to the cache."""
        cfg = self.cfg
        x = x.to(self.q_proj.weight.dtype)
        batch, length, _ = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if cfg.get("clip_qkv") is not None:
            q, k, v = (value.clamp(-cfg["clip_qkv"], cfg["clip_qkv"]) for value in (q, k, v))
        if self.premix is not None:
            q = q.reshape(batch, length, -1, cfg["head_dim"])
            q = torch.einsum("btid,gde->btgie", q, self.premix).reshape(batch, length, -1)
        if self.q_norm is not None and not cfg["use_head_qk_norm"]:
            assert self.k_norm is not None
            q, k = self.q_norm(q), self.k_norm(k)
        q = q.view(batch, length, cfg["n_heads"], cfg["head_dim"])
        k = k.view(batch, length, cfg["n_kv_heads"], cfg["head_dim"])
        v = v.view_as(k)
        if self.q_norm is not None and cfg["use_head_qk_norm"]:
            assert self.k_norm is not None
            q, k = self.q_norm(q), self.k_norm(k)
        if position_embeddings is not None:
            q, k = _apply_rotary_pos_emb(q, k, position_embeddings)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if cache is not None:
            cache_idx = self.layer_idx if cache_layer_idx is None else cache_layer_idx
            k, v = cache.update(k, v, cache_idx)
        repeats = cfg["n_heads"] // cfg["n_kv_heads"]
        weights = None
        if _attn_implementation(self.config) == "flex_attention" and not output_attentions:
            from torch.nn.attention.flex_attention import flex_attention

            if q.device.type == "cuda":
                flex_attention = _compiled_flex_attention()
            kwargs = {
                "block_mask": attention_mask,
                "scale": cfg["softmax_scale"],
                "enable_gqa": repeats > 1,
            }
            if q.device.type == "cuda":
                try:
                    from torch.nn.attention.flex_attention import FlexKernelOptions
                except ImportError:
                    FlexKernelOptions = None
                kwargs["kernel_options"] = (
                    {"BACKEND": "TRITON"}
                    if FlexKernelOptions is not None
                    and "BACKEND" in FlexKernelOptions.__annotations__
                    else {"FORCE_USE_FLEX_ATTENTION": True}
                )
            if self.sink_bias is None:
                output = flex_attention(q, k, v, **kwargs)
            else:
                from packaging.version import Version

                if Version(torch.__version__.split("+")[0]) < Version("2.7"):
                    raise RuntimeError("Flex Attention with sinks requires PyTorch >= 2.7")
                try:
                    from torch.nn.attention.flex_attention import AuxRequest
                except ImportError:
                    output, lse = flex_attention(q, k, v, return_lse=True, **kwargs)
                else:
                    output, aux = flex_attention(q, k, v, return_aux=AuxRequest(lse=True), **kwargs)
                    lse = aux.lse
                factor = (lse.float() - self.sink_bias.float()[None, :, None]).sigmoid()
                output = (output.float() * factor.unsqueeze(-1)).to(output.dtype)
        elif not output_attentions and _attn_implementation(self.config) != "eager":
            if self.sink_bias is not None:
                k = torch.cat((k, k.new_zeros(*k.shape[:-2], 1, k.shape[-1])), dim=-2)
                v = torch.cat((v, v.new_zeros(*v.shape[:-2], 1, v.shape[-1])), dim=-2)
                if is_causal:
                    attention_mask = torch.ones(
                        length, k.shape[-2] - 1, device=x.device, dtype=torch.bool
                    ).tril()
                if attention_mask is None:
                    attention_mask = torch.ones(
                        1, 1, length, k.shape[-2] - 1, device=x.device, dtype=torch.bool
                    )
                bias_dtype = q.dtype
                attention_bias = torch.zeros_like(attention_mask, dtype=bias_dtype).masked_fill(
                    ~attention_mask, float("-inf")
                )
                shape = (batch, cfg["n_heads"], length, 1)
                attention_mask = torch.cat(
                    (
                        attention_bias.expand(batch, cfg["n_heads"], length, -1),
                        self.sink_bias.to(bias_dtype).view(1, -1, 1, 1).expand(shape),
                    ),
                    dim=-1,
                )
                is_causal = False
            # CUDA SDPA can consume grouped K/V directly. Other devices retain
            # the portable explicit expansion used by the original implementation.
            enable_gqa = repeats > 1 and q.device.type == "cuda"
            if repeats > 1 and not enable_gqa:
                k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
            output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attention_mask,
                is_causal=is_causal,
                scale=cfg["softmax_scale"],
                enable_gqa=enable_gqa,
            )
        else:
            compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            device_type = x.device.type if x.device.type != "mps" else "cpu"
            with torch.autocast(device_type, enabled=False):
                scale = cfg["softmax_scale"]
                scale = cfg["head_dim"] ** -0.5 if scale is None else scale
                # Broadcasting over the GQA group avoids repeating the K/V history.
                grouped_q = q.to(compute_dtype).reshape(
                    batch, cfg["n_kv_heads"], repeats, length, -1
                )
                logits = (grouped_q @ k.to(compute_dtype).unsqueeze(2).transpose(-1, -2)) * scale
                logits = logits.reshape(batch, cfg["n_heads"], length, k.shape[-2])
                if is_causal:
                    attention_mask = torch.ones(
                        length, k.shape[-2], device=x.device, dtype=torch.bool
                    ).tril()
                if attention_mask is not None:
                    logits = logits.masked_fill(~attention_mask, float("-inf"))
                if self.sink_bias is not None:
                    sink = self.sink_bias.to(compute_dtype).view(1, -1, 1, 1)
                    sink = sink.expand(*logits.shape[:-1], 1)
                    weights = torch.cat((logits, sink), -1).softmax(-1)[..., :-1]
                else:
                    # SDPA returns zero for queries whose keys are all masked.
                    weights = logits.softmax(-1).nan_to_num(0.0)
                grouped_weights = weights.reshape(batch, cfg["n_kv_heads"], repeats, length, -1)
                output = (
                    (grouped_weights @ v.to(compute_dtype).unsqueeze(2))
                    .reshape(batch, cfg["n_heads"], length, cfg["head_dim"])
                    .to(q.dtype)
                )
        output = output.transpose(1, 2).contiguous()
        if self.postmix_a is not None:
            mixed = torch.einsum("bthd,hr->btrd", output, self.postmix_a)
            output = output + torch.einsum("btrd,hr->bthd", mixed, self.postmix_b)
        if self.gate_proj is not None:
            gate = self.gate_proj(x)
            if cfg["gate_full_precision"]:
                gate = gate.float()
            if cfg["gate_activation"] == "silu":
                gate = F.silu(gate + _ZERO_CENTRED_SILU_OFFSET)
            elif cfg["gate_activation"] == "sigmoid":
                gate = gate.sigmoid()
            else:
                raise ValueError(f"Unsupported attention gate activation: {cfg['gate_activation']}")
            gate = gate.to(output.dtype)
            output = (
                output * gate.unsqueeze(-1)
                if cfg["gate"] == "headwise"
                else output.reshape(batch, length, -1) * gate
            )
        return self.o_proj(output.reshape(batch, length, -1)), (
            weights if output_attentions else None
        )


def _film_window(token_embeddings, n):
    """Concatenate the current embedding with the ``n - 1`` preceding sequence embeddings."""
    if n == 1:
        return token_embeddings
    seq_len = token_embeddings.shape[-2]
    padding = token_embeddings.new_zeros(
        (*token_embeddings.shape[:-2], n - 1, token_embeddings.shape[-1])
    )
    padded = torch.cat((padding, token_embeddings), dim=-2)
    return torch.cat(
        [padded[..., start : start + seq_len, :] for start in range(n)],
        dim=-1,
    )


class RambleyV2FiLM(nn.Module):
    """Feature-wise linear modulation of a feed-forward hidden activation."""

    def __init__(self, config, cfg):
        super().__init__()
        self.d_model = config.hidden_size
        self.hidden_size = cfg["hidden_size"]
        self.rank = cfg["film"]["rank"]
        self.n = cfg["film"]["n"]
        input_size = self.d_model * self.n
        in_features = input_size if self.rank is None else self.rank
        self.down_weight = (
            None if self.rank is None else nn.Parameter(torch.empty(self.rank, input_size))
        )
        self.up_weight = nn.Parameter(torch.empty(2 * self.hidden_size, in_features))
        self.bias = nn.Parameter(torch.empty(2 * self.hidden_size))
        if self.down_weight is not None:
            nn.init.normal_(self.down_weight, std=input_size**-0.5)
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize an identity modulation, keeping the down projection when there is one."""
        nn.init.zeros_(self.up_weight)
        nn.init.zeros_(self.bias)

    def _window(self, token_embeddings):
        return _film_window(token_embeddings, self.n)

    def forward(self, token_embeddings):
        """Map token embeddings to the concatenated ``(gamma, beta)``."""
        token_embeddings = self._window(token_embeddings)
        with torch.autocast(token_embeddings.device.type, enabled=False):
            hidden = token_embeddings.float()
            if self.down_weight is not None:
                hidden = F.linear(hidden, self.down_weight.float())
            return F.linear(hidden, self.up_weight.float(), self.bias.float())

    def modulate(self, hidden, token_embeddings):
        """Apply the scale and shift predicted from ``token_embeddings`` to ``hidden``."""
        if token_embeddings is None:
            raise ValueError(
                "This feed-forward is configured with FiLM modulation, which requires the "
                "input token embeddings"
            )
        token_embeddings = self._window(token_embeddings)
        with torch.autocast(token_embeddings.device.type, enabled=False):
            half = self.hidden_size
            bf16 = (
                token_embeddings.dtype == self.up_weight.dtype == self.bias.dtype == torch.bfloat16
                and (self.down_weight is None or self.down_weight.dtype == torch.bfloat16)
            )
            if bf16:
                encoded = token_embeddings
                if self.down_weight is not None:
                    encoded = F.linear(encoded, self.down_weight)
                gamma = F.linear(encoded, self.up_weight[:half], self.bias[:half])
                beta = F.linear(encoded, self.up_weight[half:], self.bias[half:])
            else:
                encoded = token_embeddings.float()
                if self.down_weight is not None:
                    encoded = F.linear(encoded, self.down_weight.float())
                gamma = F.linear(encoded, self.up_weight[:half].float(), self.bias[:half].float())
                beta = F.linear(encoded, self.up_weight[half:].float(), self.bias[half:].float())
        return hidden * (1 + gamma.to(hidden.dtype)) + beta.to(hidden.dtype)

    def project_modulated(self, hidden, token_embeddings, weight, bias):
        """Apply modulation and a following linear in one BF16 path when possible."""
        if token_embeddings is None:
            return None
        token_embeddings = self._window(token_embeddings)
        if not (
            token_embeddings.dtype
            == self.up_weight.dtype
            == self.bias.dtype
            == weight.dtype
            == torch.bfloat16
            and (self.down_weight is None or self.down_weight.dtype == torch.bfloat16)
            and (bias is None or bias.dtype == torch.bfloat16)
        ):
            return None
        with torch.autocast(token_embeddings.device.type, enabled=False):
            encoded = token_embeddings
            if self.down_weight is not None:
                encoded = F.linear(encoded, self.down_weight)
            half = self.hidden_size
            gamma = F.linear(encoded, self.up_weight[:half], self.bias[:half])
            folded_weight = weight @ self.up_weight[half:]
            folded_bias = weight @ self.bias[half:]
            if bias is not None:
                folded_bias = folded_bias + bias
            projected = F.linear(hidden * (1 + gamma), weight)
            return projected + F.linear(encoded, folded_weight, folded_bias)


class RambleyV2MLP(nn.Module):
    """Dense feed-forward with an optional gate branch, activation limit, and FiLM.

    Ungated blocks keep ``gate_proj`` as their only input projection and omit ``up_proj``,
    so a single state-dict layout covers both kinds of block.
    """

    def __init__(self, config, cfg):
        super().__init__()
        self.gated = cfg.get("gated", True)
        self.activation = cfg.get("activation", "silu")
        self.gate_proj = nn.Linear(config.hidden_size, cfg["hidden_size"], bias=False)
        self.down_proj = nn.Linear(cfg["hidden_size"], config.hidden_size, bias=False)
        self.up_proj = (
            nn.Linear(config.hidden_size, cfg["hidden_size"], bias=False) if self.gated else None
        )
        self.limit = cfg["swiglu_limit"]
        self.film = RambleyV2FiLM(config, cfg) if cfg.get("film") is not None else None

    def _activate(self, x):
        return F.relu(x).square() if self.activation == "relu2" else F.silu(x)

    def forward(self, x, token_embeddings=None):
        """Apply the configured activation, clamp when enabled, then the down projection."""
        x = x.to(self.gate_proj.weight.dtype)
        gate = self.gate_proj(x)
        if self.gated:
            assert self.up_proj is not None
            linear = self.up_proj(x)
            if self.limit is not None:
                gate = gate.clamp(max=self.limit)
                linear = linear.clamp(-self.limit, self.limit)
            h = self._activate(gate) * linear
        else:
            h = self._activate(gate)
        if self.film is not None:
            if not (
                self.down_proj._forward_hooks  # noqa: SLF001
                or self.down_proj._forward_pre_hooks  # noqa: SLF001
            ):
                projected = self.film.project_modulated(
                    h, token_embeddings, self.down_proj.weight, self.down_proj.bias
                )
                if projected is not None:
                    return projected
            h = self.film.modulate(h, token_embeddings)
        return self.down_proj(h)


def _hyper_connection_config(config):
    if config.get("preset", "gated_residual") == "identity_hc":
        read = SimpleNamespace(
            granularity="scalar",
            generator="linear",
            context="all_streams",
            activation="sigmoid",
            rank=None,
            learned_base=True,
            scale_mode="learned",
        )
        write = SimpleNamespace(**{**vars(read), "activation": "sigmoid_x2"})
        mixer = SimpleNamespace(kind="identity", generator="linear", context="all_streams")
        return SimpleNamespace(
            streams=config["num_streams"],
            read=read,
            write=write,
            mixer=mixer,
            eps=config["eps"],
            gate_norm="full_state_rms",
            read_norm="none",
            read_reduction="sum",
            stream_affine=False,
            uses_shared_scale=False,
        )
    read = SimpleNamespace(
        granularity="elementwise",
        generator="low_rank_mlp",
        context="all_streams",
        activation="sigmoid",
        rank=config["rank"],
        learned_base=False,
        scale_mode="divide_streams",
    )
    write = SimpleNamespace(
        granularity="scalar",
        generator="linear",
        context="all_streams",
        activation="sigmoid_x2",
        rank=None,
        learned_base=False,
        scale_mode="divide_streams",
    )
    mixer = SimpleNamespace(kind="identity", generator="linear", context="all_streams")
    return SimpleNamespace(
        streams=config["num_streams"],
        read=read,
        write=write,
        mixer=mixer,
        eps=config["eps"],
        gate_norm="per_stream_rms",
        read_norm="per_stream_rms",
        read_reduction="mean",
        stream_affine=True,
        uses_shared_scale=False,
    )


class HyperGate(nn.Module):
    def __init__(self, width, streams, config, *, role, index, device, dtype):
        super().__init__()
        self.width, self.streams, self.config = width, streams, config
        self.role, self.index = role, index
        self.channels = width if config.granularity == "elementwise" else 1
        output_size = self.channels if config.context == "per_stream" else streams * self.channels
        input_size = width if config.context == "per_stream" else streams * width
        self.base = (
            nn.Parameter(torch.zeros(streams, self.channels, device=device, dtype=dtype))
            if config.learned_base
            else None
        )
        self.scale = (
            nn.Parameter(torch.full((1,), 0.01, device=device, dtype=dtype))
            if config.generator != "static" and config.scale_mode == "learned"
            else None
        )
        self.down = None
        self.projection = None
        if config.generator == "low_rank_mlp":
            rank = config.rank or max(1, width // 8)
            self.down = nn.Linear(input_size, rank, bias=False, device=device, dtype=dtype)
            self.projection = nn.Linear(rank, output_size, bias=False, device=device, dtype=dtype)
        elif config.generator == "linear":
            self.projection = nn.Linear(
                input_size, output_size, bias=False, device=device, dtype=dtype
            )
        self.reset_parameters()

    def reset_parameters(self, *, generator=None, std=0.02):
        with torch.no_grad():
            if self.base is not None:
                self.base.zero_()
            if self.base is not None and self.config.activation in ("identity", "base_plus_tanh"):
                if self.role == "write":
                    self.base.fill_(1)
                else:
                    self.base[self.index % self.streams].fill_(1)
            if self.scale is not None:
                self.scale.fill_(0.01)
        for linear in (self.down, self.projection):
            if linear is not None:
                if self.config.activation == "base_plus_tanh" and linear is self.projection:
                    nn.init.zeros_(linear.weight)
                else:
                    nn.init.normal_(linear.weight, std=std, generator=generator)

    def forward(self, normalized):
        if self.projection is None:
            logits = self.base
            if self.config.activation == "base_plus_tanh":
                return logits
        else:
            x = normalized if self.config.context == "per_stream" else normalized.flatten(-2)
            x = x.to(self.projection.weight.dtype)
            if self.down is not None:
                x = self.down(x)
                if self.config.scale_mode == "divide_streams":
                    x = x / self.streams
                x = F.silu(x)
            logits = self.projection(x)
            if self.down is None and self.config.scale_mode == "divide_streams":
                logits = logits / self.streams
            if self.config.context == "all_streams":
                logits = logits.unflatten(-1, (self.streams, self.channels))
            if self.config.activation == "base_plus_tanh":
                dynamic = logits.tanh()
                if self.scale is not None:
                    dynamic = self.scale * dynamic
                return self.base + dynamic
            if self.scale is not None:
                logits = self.scale * logits
            if self.base is not None:
                logits = logits + self.base
        if self.config.activation == "identity":
            return logits
        if self.config.activation == "sigmoid_x2":
            return 2 * logits.sigmoid()
        return logits.sigmoid()


class HyperConnection(nn.Module):
    def __init__(self, d_model, config, *, index=0, write=True, init_device="cpu", dtype=None):
        super().__init__()
        self.d_model, self.config = d_model, config
        n = config.streams
        self.read = HyperGate(
            d_model, n, config.read, role="read", index=index, device=init_device, dtype=dtype
        )
        self.write_gate = (
            HyperGate(
                d_model,
                n,
                config.write,
                role="write",
                index=index,
                device=init_device,
                dtype=dtype,
            )
            if write
            else None
        )
        self.stream_weight = (
            nn.Parameter(torch.zeros(n * d_model, device=init_device, dtype=dtype))
            if config.stream_affine
            else None
        )
        self.gate_layer_norm = (
            nn.LayerNorm(d_model, eps=config.eps, device=init_device, dtype=dtype)
            if config.gate_norm == "per_stream_layer_norm"
            else None
        )
        self.mixer_base = None
        self.mixer_scale = None
        self.mixer_projection = None
        if write and config.mixer.kind == "unconstrained":
            self.mixer_base = nn.Parameter(torch.eye(n, device=init_device, dtype=dtype))
            if config.mixer.generator == "linear":
                self.mixer_scale = (
                    self.read.scale
                    if config.uses_shared_scale
                    else nn.Parameter(torch.full((1,), 0.01, device=init_device, dtype=dtype))
                )
                in_size = d_model if config.mixer.context == "per_stream" else n * d_model
                out_size = n if config.mixer.context == "per_stream" else n * n
                self.mixer_projection = nn.Linear(
                    in_size, out_size, bias=False, device=init_device, dtype=dtype
                )
                nn.init.zeros_(self.mixer_projection.weight)

    def reset_parameters(self, *, generator=None, std=0.02):
        self.read.reset_parameters(generator=generator, std=std)
        if self.write_gate is not None:
            self.write_gate.reset_parameters(generator=generator, std=std)
        if self.stream_weight is not None:
            nn.init.zeros_(self.stream_weight)
        if self.gate_layer_norm is not None:
            self.gate_layer_norm.reset_parameters()
        if self.mixer_base is not None:
            with torch.no_grad():
                self.mixer_base.copy_(
                    torch.eye(
                        self.config.streams,
                        device=self.mixer_base.device,
                        dtype=self.mixer_base.dtype,
                    )
                )
                if self.mixer_scale is not None:
                    self.mixer_scale.fill_(0.01)
                    nn.init.zeros_(self.mixer_projection.weight)

    def forward(self, residual):
        n = self.config.streams
        state = residual.unflatten(-1, (n, self.d_model))
        if self.config.gate_norm == "per_stream_layer_norm":
            normalized = self.gate_layer_norm(state.to(self.gate_layer_norm.weight.dtype))
        elif self.config.gate_norm == "per_stream_rms":
            normalized = F.rms_norm(state.float(), (self.d_model,), eps=self.config.eps)
        else:
            normalized = F.rms_norm(
                residual.float(), (n * self.d_model,), eps=self.config.eps
            ).unflatten(-1, (n, self.d_model))
        if self.stream_weight is not None:
            normalized = (
                (normalized.flatten(-2) * (1 + self.stream_weight.float()))
                .to(self.stream_weight.dtype)
                .unflatten(-1, (n, self.d_model))
            )
        values = (
            normalized
            if self.stream_weight is not None
            else F.rms_norm(state.float(), (self.d_model,), eps=self.config.eps).to(state.dtype)
            if self.config.read_norm == "per_stream_rms"
            else state
        )
        gate = self.read(normalized)
        mixed = (gate * values).sum(-2)
        if self.config.read_reduction == "mean":
            mixed = mixed / n
        write = self.write_gate(normalized) if self.write_gate is not None else None
        matrix = self.mixer_base
        if self.mixer_projection is not None:
            x = normalized if self.config.mixer.context == "per_stream" else normalized.flatten(-2)
            dynamic = self.mixer_projection(x.to(self.mixer_projection.weight.dtype))
            if self.config.mixer.context == "all_streams":
                dynamic = dynamic.unflatten(-1, (n, n))
            matrix = matrix + self.mixer_scale * dynamic.tanh()
        return mixed if self.stream_weight is not None else mixed.to(state.dtype), write, matrix

    def update(self, residual, output, write, matrix):
        state = residual.unflatten(-1, (self.config.streams, self.d_model))
        if matrix is not None:
            state = torch.matmul(matrix.transpose(-1, -2).to(state.dtype), state).to(residual.dtype)
        return (state + (write * output.unsqueeze(-2)).to(state.dtype)).flatten(-2)


class RambleyV2DecoderLayer(nn.Module):
    """Pre-norm decoder layer with optional depth attention before each branch."""

    def __init__(self, config, cfg, layer_idx, *, use_attention_residual=True):
        super().__init__()
        self.cfg = cfg
        self.self_attn = RambleyV2Attention(config, cfg, layer_idx)
        self.mlp = RambleyV2MLP(config, cfg)
        self.post_norm = cfg.get("post_norm", False)
        self.attention_hc = (
            HyperConnection(config.hidden_size, _hyper_connection_config(config.gated_residual))
            if config.gated_residual is not None
            else None
        )
        self.feed_forward_hc = (
            HyperConnection(config.hidden_size, _hyper_connection_config(config.gated_residual))
            if config.gated_residual is not None
            else None
        )
        self.input_layernorm = (
            nn.Identity()
            if self.post_norm
            or (
                config.gated_residual is not None
                and config.gated_residual.get("preset", "gated_residual") == "gated_residual"
            )
            else RambleyV2RMSNorm(config.hidden_size, cfg["eps"])
        )
        self.post_attention_layernorm = (
            nn.Identity()
            if config.gated_residual is not None
            and config.gated_residual.get("preset", "gated_residual") == "gated_residual"
            else RambleyV2RMSNorm(config.hidden_size, cfg["eps"])
        )
        if self.post_norm:
            self.post_feedforward_layernorm = RambleyV2RMSNorm(config.hidden_size, cfg["eps"])
        if use_attention_residual and config.attention_residual_eps is not None:
            self.attention_residual = RambleyV2AttentionResidual(
                config.hidden_size, config.attention_residual_eps
            )
            self.feed_forward_residual = RambleyV2AttentionResidual(
                config.hidden_size, config.attention_residual_eps
            )

    def forward(
        self,
        x,
        sources,
        position_embeddings,
        attention_mask,
        is_causal,
        cache,
        output_attentions=False,
        token_embeddings=None,
        cache_layer_idx=None,
    ):
        """Apply attention and MLP branches and update the depth residual sources."""
        if self.post_norm:
            branch, weights = self.self_attn(
                x,
                position_embeddings,
                attention_mask,
                is_causal,
                cache,
                output_attentions,
                cache_layer_idx=cache_layer_idx,
            )
            x = x + self.post_attention_layernorm(branch)
            x = x + self.post_feedforward_layernorm(self.mlp(x, token_embeddings))
            return x, None, weights
        if self.attention_hc is not None:
            mixed, injection, matrix = self.attention_hc(x)
            branch, weights = self.self_attn(
                self.input_layernorm(mixed),
                position_embeddings,
                attention_mask,
                is_causal,
                cache,
                output_attentions,
                cache_layer_idx=cache_layer_idx,
            )
            x = self.attention_hc.update(x, branch * self.cfg["alphas"][0], injection, matrix)
            mixed, injection, matrix = self.feed_forward_hc(x)
            x = self.feed_forward_hc.update(
                x,
                self.mlp(self.post_attention_layernorm(mixed), token_embeddings)
                * self.cfg["alphas"][1],
                injection,
                matrix,
            )
            return x, None, weights
        if sources is not None:
            x = self.attention_residual(sources)
        branch, weights = self.self_attn(
            self.input_layernorm(x),
            position_embeddings,
            attention_mask,
            is_causal,
            cache,
            output_attentions,
            cache_layer_idx=cache_layer_idx,
        )
        x, sources = self._add_residual(x, sources, branch, 0)
        if sources is not None:
            x = self.feed_forward_residual(sources)
        branch = self.mlp(self.post_attention_layernorm(x), token_embeddings)
        x, sources = self._add_residual(x, sources, branch, 1)
        return x, sources, weights

    def _add_residual(self, x, sources, branch, offset):
        if sources is None:
            return torch.add(x, branch, alpha=self.cfg["alphas"][offset]), None
        branch = branch * self.cfg["alphas"][offset]
        if self.cfg["starts_block"][offset]:
            sources = torch.cat((sources, branch.unsqueeze(0)), 0)
        else:
            sources = torch.cat((sources[:-1], (sources[-1] + branch).unsqueeze(0)), 0)
        return x, sources


class RambleyV2MTPModule(nn.Module):
    """Auxiliary next-token prediction block, independent of ordinary generation."""

    def __init__(self, config, cfg, layer_idx):
        super().__init__()
        self.hidden_norm = RambleyV2RMSNorm(config.hidden_size, cfg["norm_eps"])
        self.embedding_norm = RambleyV2RMSNorm(config.hidden_size, cfg["norm_eps"])
        self.proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.block = RambleyV2DecoderLayer(
            config, cfg["block"], layer_idx, use_attention_residual=False
        )
        self.rotary_emb = (
            RambleyV2RotaryEmbedding(cfg["block"], config.max_position_embeddings)
            if cfg["block"]["rope_theta"] is not None
            else None
        )

    def forward(
        self, hidden_states, next_embeddings, position_ids, attention_mask=None, cache=None
    ):
        """Fuse hidden states and next-token embeddings and apply the auxiliary block."""
        inputs = torch.cat(
            (self.hidden_norm(hidden_states), self.embedding_norm(next_embeddings)), -1
        )
        past_length = (
            cache.get_seq_length(self.block.self_attn.layer_idx) if cache is not None else 0
        )
        prepare_mask = (
            _prepare_flex_mask
            if _attn_implementation(self.block.self_attn.config) == "flex_attention"
            else _prepare_attention_mask
        )
        mask, is_causal = prepare_mask(
            inputs.shape[1],
            past_length + inputs.shape[1],
            past_length,
            self.block.cfg["window"],
            attention_mask,
            inputs.device,
        )
        rotations = self.rotary_emb(position_ids) if self.rotary_emb is not None else None
        hidden, _, _ = self.block(
            self.proj(inputs.to(self.proj.weight.dtype)),
            None,
            rotations,
            mask,
            is_causal,
            cache,
            token_embeddings=next_embeddings,
        )
        return hidden


class RambleyV2PreTrainedModel(PreTrainedModel):
    """Shared configuration, initialization, and HF loading behavior."""

    config_class = RambleyV2Config
    base_model_prefix = "model"
    _supports_sdpa = True
    _supports_flex_attn = True
    _no_split_modules: ClassVar[list[str]] = ["RambleyV2DecoderLayer", "RambleyV2MTPModule"]

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, HyperConnection):
            module.reset_parameters(std=self.config.initializer_range)
        elif isinstance(module, RambleyV2RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, RambleyV2AttentionResidual):
            nn.init.zeros_(module.query)
            nn.init.ones_(module.key_scale)
        elif isinstance(module, RambleyV2FiLM):
            module.reset_parameters()
        elif isinstance(module, RambleyV2Attention):
            if module.sink_bias is not None:
                nn.init.zeros_(module.sink_bias)
            if module.premix is not None:
                nn.init.normal_(module.premix, std=0.002)
                with torch.no_grad():
                    module.premix.add_(
                        torch.eye(module.cfg["head_dim"], device=module.premix.device)
                    )
            if module.postmix_a is not None:
                nn.init.normal_(module.postmix_a, std=0.02)
                nn.init.zeros_(module.postmix_b)


class RambleyV2Model(RambleyV2PreTrainedModel):
    """Rambley v2 decoder backbone returning normalized hidden states and KV cache."""

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            RambleyV2DecoderLayer(config, cfg, i) for i, cfg in enumerate(config.block_configs)
        )
        loop_start = config.num_prelude_blocks
        loop_end = loop_start + config.num_loop_blocks
        schedule = []
        cache_idx = 0
        for layer_idx in range(loop_start):
            schedule.append((layer_idx, cache_idx))
            cache_idx += 1
        for _ in range(config.default_loop_count):
            for layer_idx in range(loop_start, loop_end):
                schedule.append((layer_idx, cache_idx))
                cache_idx += 1
        for layer_idx in range(loop_end, config.num_hidden_layers):
            schedule.append((layer_idx, cache_idx))
            cache_idx += 1
        self._layer_schedule = schedule
        self.final_attention_residual = (
            RambleyV2AttentionResidual(config.hidden_size, config.attention_residual_eps)
            if config.attention_residual_eps is not None
            else None
        )
        self.final_hyper_connection = (
            HyperConnection(
                config.hidden_size, _hyper_connection_config(config.gated_residual), write=False
            )
            if config.gated_residual is not None
            and config.gated_residual.get("preset", "gated_residual") == "gated_residual"
            else None
        )
        self.norm = (
            nn.Identity()
            if config.gated_residual is not None
            and config.gated_residual.get("preset", "gated_residual") == "gated_residual"
            else RambleyV2RMSNorm(config.hidden_size, config.rms_norm_eps)
        )
        self.rotary_emb = nn.ModuleDict()
        self._rotary_keys = []
        signatures: dict[str, str] = {}
        for cfg in config.block_configs:
            key = None
            if cfg["rope_theta"] is not None:
                signature = json.dumps(
                    [
                        cfg["rope_theta"],
                        cfg["head_dim"],
                        cfg.get("hope_length"),
                        cfg.get("rope_scaling"),
                    ],
                    sort_keys=True,
                )
                if signature not in signatures:
                    key = str(len(signatures))
                    signatures[signature] = key
                    self.rotary_emb[key] = RambleyV2RotaryEmbedding(
                        cfg, config.max_position_embeddings
                    )
                key = signatures[signature]
            self._rotary_keys.append(key)
        self.post_init()

    def get_input_embeddings(self):
        """Return the token embeddings."""
        return self.embed_tokens

    def set_input_embeddings(self, value):
        """Replace the token embeddings."""
        self.embed_tokens = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        """Return hidden states, optional intermediate states/attention, and the cache.

        ``attention_mask`` covers the complete KV history when decoding. Position
        IDs may differ from physical cache positions, for example with left padding.
        The default cache keeps full K/V history, including for sliding layers.
        """
        del kwargs  # transformers passes options this implementation does not take.
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if input_ids is not None and self.config.embed_scale is not None:
            x = x * self.config.embed_scale
        use_cache = self.config.use_cache if use_cache is None else use_cache
        output_attentions = (
            self.config.output_attentions if output_attentions is None else output_attentions
        )
        output_hidden_states = (
            self.config.output_hidden_states
            if output_hidden_states is None
            else output_hidden_states
        )
        return_dict = self.config.return_dict if return_dict is None else return_dict
        cache = past_key_values
        if cache is not None and not isinstance(cache, Cache):
            raise ValueError("past_key_values must be a Transformers Cache")
        if use_cache and cache is None:
            cache = DynamicCache()
        past_length = cache.get_seq_length() if cache is not None else 0
        sequence_length = past_length + x.shape[1]
        implicit_positions = position_ids is None
        if position_ids is None:
            if attention_mask is not None:
                if attention_mask.ndim != 2:
                    raise ValueError("attention_mask must have shape (batch, sequence)")
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, -x.shape[1] :]
            else:
                position_ids = torch.arange(past_length, sequence_length, device=x.device)[None]
        position_ids = position_ids.to(device=x.device, dtype=torch.long)
        # Compute each frequency variant and window mask once per forward, then
        # reuse across decoder layers. Explicit IDs avoid a device-to-host max().
        rotations = {
            key: rotary(position_ids, sequence_length if implicit_positions else None)
            for key, rotary in self.rotary_emb.items()
        }
        prepare_mask = (
            _prepare_flex_mask
            if _attn_implementation(self.config) == "flex_attention" and not output_attentions
            else _prepare_attention_mask
        )
        masks = {
            cfg["window"]: prepare_mask(
                x.shape[1],
                sequence_length,
                past_length,
                cfg["window"],
                attention_mask,
                x.device,
            )
            for cfg in {cfg["window"]: cfg for cfg in self.config.block_configs}.values()
        }
        token_embeddings = x
        if self.config.gated_residual is not None:
            if self.config.residual_dtype is not None:
                token_embeddings = token_embeddings.to(getattr(torch, self.config.residual_dtype))
            x = token_embeddings.repeat(1, 1, self.config.gated_residual["num_streams"])
        else:
            x = token_embeddings
        sources = x.unsqueeze(0) if self.final_attention_residual is not None else None
        all_hidden_states: tuple[torch.Tensor, ...] | None = () if output_hidden_states else None
        all_attentions: tuple[torch.Tensor, ...] | None = () if output_attentions else None
        for layer_idx, cache_idx in self._layer_schedule:
            layer = self.layers[layer_idx]
            key = self._rotary_keys[layer_idx]
            if all_hidden_states is not None:
                all_hidden_states += (x,)
            mask, is_causal = masks[layer.cfg["window"]]
            x, sources, weights = layer(
                x,
                sources,
                rotations.get(key),
                mask,
                is_causal,
                cache,
                output_attentions,
                token_embeddings=token_embeddings,
                cache_layer_idx=cache_idx,
            )
            if all_attentions is not None:
                all_attentions += (weights,)
        if sources is not None:
            assert self.final_attention_residual is not None
            x = self.final_attention_residual(sources)
        if self.final_hyper_connection is not None:
            x, _, _ = self.final_hyper_connection(x)
        elif self.config.gated_residual is not None:
            x = x.unflatten(
                -1, (self.config.gated_residual["num_streams"], self.config.hidden_size)
            ).sum(-2)
        x = self.norm(x)
        if all_hidden_states is not None:
            all_hidden_states += (x,)
        result = BaseModelOutputWithPast(
            last_hidden_state=x,
            past_key_values=cache if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )
        return result if return_dict else result.to_tuple()


class RambleyV2ForCausalLM(RambleyV2PreTrainedModel, GenerationMixin):
    """Rambley v2 backbone with a causal LM head and optional auxiliary MTP blocks."""

    _tied_weights_keys: ClassVar[dict[str, str]] = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = RambleyV2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp_modules = nn.ModuleDict(
            {
                str(i): RambleyV2MTPModule(config, cfg, config.unrolled_num_layers + i)
                for i, cfg in enumerate(config.mtp_configs)
            }
        )
        self.post_init()

    def get_input_embeddings(self):
        """Return token embeddings for resizing and weight tying."""
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        """Replace token embeddings."""
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        """Return the vocabulary projection."""
        return self.lm_head

    def set_output_embeddings(self, value):
        """Replace the vocabulary projection."""
        self.lm_head = value

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        """Let the backbone derive ordinary positions so generation reuses RoPE tables."""
        explicit_positions = kwargs.get("position_ids") is not None
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        if not explicit_positions:
            inputs.pop("position_ids", None)
        return inputs

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
    ):
        # A cache initialized from the config has one entry per unique block, while a
        # looped forward needs one entry per loop iteration. Start with a lazy cache so
        # it grows to the unrolled depth.
        if (
            self.config.unrolled_num_layers != self.config.num_hidden_layers
            and model_kwargs.get("past_key_values") is None
            and generation_config.use_cache is not False
            and generation_config.cache_implementation in (None, "dynamic")
        ):
            model_kwargs["past_key_values"] = DynamicCache()
            return
        super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        logits_to_keep=0,
        **kwargs,
    ):
        """Return causal logits, shifted LM loss, optional states, and KV cache.

        ``logits_to_keep`` selects returned positions and avoids projecting the
        full sequence during generation. When labels are supplied the loss always
        uses the complete sequence, independently of the returned logit selection.
        MTP blocks are retained as parameters but are not invoked by this forward.
        """
        return_dict = self.config.return_dict if return_dict is None else return_dict
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        indices = (
            slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        )
        hidden_states = outputs.last_hidden_state.to(self.lm_head.weight.dtype)
        loss = None
        if labels is not None:
            full_logits = self.lm_head(hidden_states)
            loss = self.loss_function(
                full_logits, labels, vocab_size=self.config.vocab_size, **kwargs
            )
            logits = full_logits[:, indices, :]
        else:
            logits = self.lm_head(hidden_states[:, indices, :])
        result = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
        return result if return_dict else result.to_tuple()


AutoModel.register(RambleyV2Config, RambleyV2Model, exist_ok=True)
AutoModelForCausalLM.register(RambleyV2Config, RambleyV2ForCausalLM, exist_ok=True)
RambleyV2Model.register_for_auto_class("AutoModel")
RambleyV2ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
