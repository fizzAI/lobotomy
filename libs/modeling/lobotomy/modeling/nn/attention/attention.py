"""Sequence mixers built by :class:`~lobotomy.modeling.nn.attention.AttentionConfig`."""

import logging
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.accelerator import resolve

from ..buffer_cache import BufferCache
from ..feed_forward import npu_bf16_linear
from ..layer_norm import LayerNorm, LayerNormConfig
from ..param import mark_hyperball_exempt
from ..rope import (
    ComplexRotaryEmbedding,
    FusedRotaryEmbedding,
    RoPEConfig,
    RotaryEmbedding,
)
from . import flash_attn_api
from .backend import AttentionBackendName, NPUFusionAttentionBackend, NPUPackedDocuments
from .base import SequenceMixer
from .config import AttentionConfig, AttentionType, GateActivation, GateConfig, GateGranularity
from .dynamic_conv import DynamicConvConfig, DynamicShortConv
from .kv_cache import KVCacheManager

if TYPE_CHECKING:
    from lobotomy.modeling.nn.transformer.init import InitMethod

__all__ = ["Attention", "FusedAttention", "VirtualHeadAttention"]

log = logging.getLogger(__name__)

# FIXME: why is this in attention???
_ZERO_CENTRED_SILU_OFFSET = 1.15
"""Offset added to the gate preactivation before SiLU; see :class:`GateActivation`."""


def _gate_values(g: torch.Tensor, activation: GateActivation) -> torch.Tensor:
    """Map gate preactivations ``g`` to multiplicative gate values."""
    if activation == GateActivation.sigmoid:
        return torch.sigmoid(g)
    if activation == GateActivation.silu:
        return F.silu(g + _ZERO_CENTRED_SILU_OFFSET)
    raise NotImplementedError(f"unknown gate activation '{activation}'")


class Attention(SequenceMixer):
    """
    An implementation of multi-head self-attention with support for multi-query (MQA)
    and grouped-query (GQA) attention.

    Intra-document masking is also supported by passing in the
    ``max_doc_len`` and ``cu_doc_lens`` parameters to :meth:`forward()`. This requires
    a backend that supports it, like the flash backend.

    .. seealso::
        :class:`FusedAttention` if you have flash-attn installed and you're not using MQA or GQA.

    :param d_model: The model hidden size.
    :param n_heads: The number of attention heads.
    :param n_kv_heads: The number of key and value heads, if different.
    :param bias: Include biases with linear layers.
    :param gate: Configuration for attention gating. If None, no gating is applied.
    :param use_attention_sink: Learn a zero-initialized softmax sink bias per query head.
        Requires the torch or flash_4 backend. FlashAttention 4 requires version 4.0.0b26
        or newer for sink gradients.
    :param rope: The config for RoPE, if RoPE should be used.
    :param clip_qkv: Clip QKV to this value, if set.
    :param qk_norm: Configuration a layer norm for queries and keys.
    :param dropout: Dropout probability.
    :param backend: The attention backend to use. If not set, it will be chosen automatically.
    :param dtype: The default data type to use for parameters.
    :param init_device: The device to initialize weights on.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        head_dim: int | None = None,
        bias: bool = True,
        gate: GateConfig | None = None,
        rope: RoPEConfig | None = None,
        clip_qkv: float | None = None,
        qk_norm: LayerNormConfig | None = None,
        dropout: float = 0.0,
        softmax_scale: float | None = None,
        backend: AttentionBackendName | None = None,
        window_size: int | None = None,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
        cache: BufferCache | None = None,
        use_head_qk_norm: bool = False,
        use_attention_sink: bool = False,
        dynamic_conv: DynamicConvConfig | None = None,
        _physical_heads: int | None = None,
    ):
        super().__init__()

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.d_model = d_model
        # Some models (e.g. Qwen3) use explicit head_dim that differs from d_model // n_heads.
        if head_dim is not None:
            self.head_dim = head_dim
        else:
            self.head_dim = d_model // n_heads
        self.w_q = nn.Linear(
            d_model,
            (_physical_heads or n_heads) * self.head_dim,
            bias=bias,
            dtype=dtype,
            device=init_device,
        )
        self.w_k = nn.Linear(
            d_model, self.n_kv_heads * self.head_dim, bias=bias, dtype=dtype, device=init_device
        )
        self.w_v = nn.Linear(
            d_model, self.n_kv_heads * self.head_dim, bias=bias, dtype=dtype, device=init_device
        )
        self.w_out = nn.Linear(
            n_heads * self.head_dim, d_model, bias=bias, dtype=dtype, device=init_device
        )

        self.dynamic_conv_q: DynamicShortConv | None = None
        self.dynamic_conv_k: DynamicShortConv | None = None
        self.dynamic_conv_v: DynamicShortConv | None = None
        if dynamic_conv is not None:
            self.dynamic_conv_q = DynamicShortConv(
                d_model, self.w_q.out_features, dynamic_conv, dtype=dtype, init_device=init_device
            )
            self.dynamic_conv_k = DynamicShortConv(
                d_model, self.w_k.out_features, dynamic_conv, dtype=dtype, init_device=init_device
            )
            self.dynamic_conv_v = DynamicShortConv(
                d_model, self.w_v.out_features, dynamic_conv, dtype=dtype, init_device=init_device
            )

        self.gate = gate
        self.w_g: nn.Linear | None = None
        if gate is not None:
            if gate.granularity == GateGranularity.headwise:
                self.w_g = nn.Linear(
                    d_model, self.n_heads, bias=bias, dtype=dtype, device=init_device
                )
            elif gate.granularity == GateGranularity.elementwise:
                self.w_g = nn.Linear(
                    d_model,
                    self.n_heads * self.head_dim,
                    bias=bias,
                    dtype=dtype,
                    device=init_device,
                )

        self.clip_qkv = clip_qkv
        self.use_head_qk_norm = use_head_qk_norm

        self.q_norm: LayerNorm | None = None
        self.k_norm: LayerNorm | None = None
        if qk_norm is not None:
            if use_head_qk_norm:
                self.q_norm = qk_norm.build(size=self.head_dim, init_device=init_device)
                self.k_norm = qk_norm.build(size=self.head_dim, init_device=init_device)
            else:
                self.q_norm = qk_norm.build(size=n_heads * self.head_dim, init_device=init_device)
                self.k_norm = qk_norm.build(
                    size=self.n_kv_heads * self.head_dim, init_device=init_device
                )

        self.rope: RotaryEmbedding | ComplexRotaryEmbedding | None = None
        if rope is not None:
            if rope.name == "fused":
                raise OLMoConfigurationError(
                    f"fused RoPE is not compatible with {self.__class__.__name__}"
                )
            rope_class = rope.build(self.head_dim, cache=cache)
            assert isinstance(rope_class, (RotaryEmbedding, ComplexRotaryEmbedding))
            self.rope = rope_class

        if backend is not None:
            backend = AttentionBackendName(backend)

        # Translate window size so that we only look left, not right.
        self.window_size = window_size
        window_size_tuple: tuple[int, int] = (-1, -1)
        if window_size is not None:
            if window_size <= 0:
                raise OLMoConfigurationError(f"'window_size' must be positive (got {window_size})")

            if backend is None and not use_attention_sink and flash_attn_api.has_flash_attn_2():
                # note: flash_3, flash_4, and te backends are faster than flash_2 and also
                # support SWA
                backend = AttentionBackendName.flash_2

            # Window size is [i - window_size[0], i + window_size[1]] inclusive
            window_size_tuple = (window_size - 1, 0)

        if backend is None:
            backend = AttentionBackendName.preferred()

        # Kill with a nice error if configured backend is unavailable
        if backend != AttentionBackendName.torch:
            try:
                backend.assert_device_supported(use_attention_sink=use_attention_sink)
            except RuntimeError as err:
                raise RuntimeError(f"Backend is set to {backend}, but it cannot run here.") from err

        if use_attention_sink:
            backend.assert_supports_attention_sink()
        self.register_parameter(
            "sink_bias",
            (
                nn.Parameter(torch.zeros(n_heads, dtype=dtype, device=init_device))
                if use_attention_sink
                else None
            ),
        )
        log.info("Using attention backend '%s'", backend)
        self.backend = backend.build(
            head_dim=self.head_dim,
            n_heads=n_heads,
            n_kv_heads=self.n_kv_heads,
            scale=softmax_scale,
            dropout_p=dropout,
            window_size=window_size_tuple,
            cache=cache,
        )
        self.kv_cache_manager: KVCacheManager | None = None

    def reset_parameters(self):
        """Reset the attention sink biases to zero, if enabled."""
        if self.sink_bias is not None:
            nn.init.zeros_(self.sink_bias)

    def sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        cache_leftpad: torch.Tensor | None = None,
        packed_documents: NPUPackedDocuments | None = None,
    ) -> torch.Tensor:
        if self.kv_cache_manager is not None:
            self.kv_cache_manager.record_leftpad(cache_leftpad)
        # Only the Ascend kernel consumes host-side document endpoints.
        # FIXME: why is this true? can we unify this behavior?
        backend_kwargs = (
            {"packed_documents": packed_documents}
            if packed_documents is not None and isinstance(self.backend, NPUFusionAttentionBackend)
            else {}
        )
        # att comes back with shape (batch_size, seq_len, n_heads, head_dim).
        att = self.backend(
            (q, k, v),
            cu_doc_lens=cu_doc_lens,
            cu_doc_lens_q=cu_doc_lens_q,
            cu_doc_lens_k=cu_doc_lens_k,
            max_doc_len=max_doc_len,
            max_doc_len_q=max_doc_len_q,
            max_doc_len_k=max_doc_len_k,
            local_k_slice=local_k_slice,
            kv_cache_manager=self.kv_cache_manager,
            sink_bias=(
                self.sink_bias.to_local() if isinstance(self.sink_bias, DTensor) else self.sink_bias
            ),
            **backend_kwargs,
        )
        if self.kv_cache_manager is not None:
            self.kv_cache_manager.update_seqlen(q.shape[1])
        return att

    def _apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        start_pos: int | None,
        pos_sin: torch.Tensor | None,
        pos_cos: torch.Tensor | None,
        freqs_cis: torch.Tensor | None,
        cu_doc_lens: torch.Tensor | None,
        packed_rope: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.rope is not None
        rope_kwargs = {}
        if cu_doc_lens is not None:
            if not isinstance(self.rope, RotaryEmbedding):
                raise NotImplementedError(
                    "Intra-document RoPE (cu_doc_lens) is only supported by RotaryEmbedding; "
                    f"got {type(self.rope).__name__}"
                )
            rope_kwargs.update(cu_doc_lens=cu_doc_lens, packed_rope=packed_rope)
        return self.rope(
            q,
            k,
            head_first=False,
            start_pos=start_pos,
            pos_sin=pos_sin,
            pos_cos=pos_cos,
            freqs_cis=freqs_cis,
            **rope_kwargs,
        )

    def _project_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k_proj, v_proj = self.w_k, self.w_v
        if (
            type(k_proj) is nn.Linear
            and type(v_proj) is nn.Linear
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and not torch.is_autocast_enabled(x.device.type)
            and not isinstance(k_proj.weight, DTensor)
            and k_proj.weight.dtype == v_proj.weight.dtype == torch.bfloat16
            and k_proj.weight.device == v_proj.weight.device == x.device
            and k_proj.weight.is_contiguous()
            and v_proj.weight.is_contiguous()
            and (k_proj.bias is None) == (v_proj.bias is None)
            and (k_proj.bias is None or (k_proj.bias.dtype == v_proj.bias.dtype == torch.bfloat16))
            and not any(
                getattr(module, attr)
                for module in (k_proj, v_proj)
                for attr in ("_forward_hooks", "_forward_pre_hooks")
            )
        ):
            # K and V share their input; one wider BF16 projection uses the cube cores
            # much better than two narrow N=128 projections.
            weight = torch.cat((k_proj.weight, v_proj.weight), dim=0)
            bias = torch.cat((k_proj.bias, v_proj.bias), dim=0) if k_proj.bias is not None else None
            kv = F.linear(x, weight, bias)
            return kv.split((k_proj.out_features, v_proj.out_features), dim=-1)
        return k_proj(x), v_proj(x)

    def forward(
        self,
        x: torch.Tensor,
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        pos_sin: torch.Tensor | None = None,
        pos_cos: torch.Tensor | None = None,
        freqs_cis: torch.Tensor | None = None,
        cache_leftpad: torch.Tensor | None = None,
        packed_documents: NPUPackedDocuments | None = None,
        packed_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Apply attention to the input.

        :param x: The input of shape ``(batch_size, seq_len, d_model)``.
        :param cu_doc_lens: Cumulative document lengths in the input ``x``, a 1D
            :class:`torch.int32` tensor that should always have one more element than there
            are documents (the first element in the tensor should always be ``0``).
            Required together with ``max_doc_len`` when using intra-document masking.
        :param max_doc_len: The maximum document length in the input ``x``.
            Required together with ``cu_doc_lens`` when using intra-document masking.
        :param packed_documents: Optional host endpoints for Ascend packed attention.
        :param packed_rope: Optional rotary sine and cosine already selected for this packed batch.

        :returns: The output of attention with shape ``(batch_size, seq_len, d_model)``.
        """
        B, T, _ = x.shape

        # q has shape (batch_size, seq_len, n_heads * head_dim); k and v have
        # (batch_size, seq_len, n_kv_heads * head_dim).
        q = self._premix_fused_queries(x, B, T)
        k, v = self._project_kv(x)
        if q is None:
            q = npu_bf16_linear(self.w_q, x)
            if self.clip_qkv is not None:
                q.clamp_(min=-self.clip_qkv, max=self.clip_qkv)
                k.clamp_(min=-self.clip_qkv, max=self.clip_qkv)
                v.clamp_(min=-self.clip_qkv, max=self.clip_qkv)

            if self.dynamic_conv_q is not None:
                if any(arg is not None for arg in (cu_doc_lens_q, cu_doc_lens_k, local_k_slice)):
                    raise RuntimeError("dynamic convolution does not support document masking")
                q, k, v = self._convolve_qkv(x, q, k, v, cu_doc_lens, cache_leftpad)

            q = self._expand_queries(q, B, T)

        if not self.use_head_qk_norm:
            if self.q_norm is not None:
                q = self.q_norm(q)
            if self.k_norm is not None:
                k = self.k_norm(k)

        # Infer the head counts from the tensor shape: q has (batch_size, seq_len, n_heads
        # (local), head_dim), and k and v have (batch_size, seq_len, n_kv_heads (local), head_dim).
        q = q.view(B, T, -1, self.head_dim)
        k = k.view(B, T, -1, self.head_dim)
        v = v.view(B, T, -1, self.head_dim)

        if self.use_head_qk_norm:
            if self.q_norm is not None:
                q = self.q_norm(q)
            if self.k_norm is not None:
                k = self.k_norm(k)

        if self.rope is not None:
            start_pos = self.kv_cache_manager.current_position() if self.kv_cache_manager else None
            q, k = self._apply_rope(
                q, k, start_pos, pos_sin, pos_cos, freqs_cis, cu_doc_lens, packed_rope
            )

        # att has shape (batch_size, seq_len, n_heads, head_dim).
        att = self.sdpa(
            q,
            k,
            v,
            cu_doc_lens=cu_doc_lens,
            cu_doc_lens_q=cu_doc_lens_q,
            cu_doc_lens_k=cu_doc_lens_k,
            max_doc_len=max_doc_len,
            max_doc_len_q=max_doc_len_q,
            max_doc_len_k=max_doc_len_k,
            local_k_slice=local_k_slice,
            cache_leftpad=cache_leftpad,
            packed_documents=packed_documents,
        )

        return self._attention_output(att, x, B, T)

    def _premix_fused_queries(
        self, x: torch.Tensor, batch_size: int, seq_len: int
    ) -> torch.Tensor | None:
        """Optionally project and expand queries in one matmul (VHA on NPU)."""
        del x, batch_size, seq_len
        return None

    def _attention_output(
        self, att: torch.Tensor, x: torch.Tensor, batch_size: int, seq_len: int
    ) -> torch.Tensor:
        att = self._mix_attention(att)

        if self.gate is not None:
            assert self.w_g is not None
            g = self.w_g(x)
            if self.gate.full_precision:
                g = g.float()
            gate_values = _gate_values(g, self.gate.activation).to(att.dtype)
            if self.gate.granularity == GateGranularity.headwise:
                # head-wise gating is broadcast across head_dim, so att keeps its
                # (batch_size, seq_len, n_heads, head_dim) shape.
                att = att * gate_values.unsqueeze(-1)
            elif self.gate.granularity == GateGranularity.elementwise:
                att = att.view(batch_size, seq_len, -1) * gate_values
                # the following att.view op is redundant (a no-op)

        # Fold the heads back into the model width, giving (batch_size, seq_len, d_model).
        att = att.view(batch_size, seq_len, -1)
        return npu_bf16_linear(self.w_out, att)

    def _expand_queries(self, q: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        del batch_size, seq_len
        return q

    def _convolve_qkv(self, x, q, k, v, cu_doc_lens, cache_leftpad):
        assert self.dynamic_conv_q is not None
        assert self.dynamic_conv_k is not None
        assert self.dynamic_conv_v is not None
        modules = (self.dynamic_conv_q, self.dynamic_conv_k, self.dynamic_conv_v)
        projections = (q, k, v)
        manager = self.kv_cache_manager
        if manager is None:
            return tuple(
                module(value, x, cu_doc_lens)
                for module, value in zip(modules, projections, strict=False)
            )
        if cu_doc_lens is not None:
            raise ValueError("dynamic convolution cannot combine document packing and KV caching")
        history_len = self.dynamic_conv_q.width - 1
        position = manager.current_position()
        leftpad = cache_leftpad if cache_leftpad is not None else manager.cache_leftpad
        valid = (
            torch.arange(x.shape[1], device=x.device) + position >= leftpad.to(x.device)[:, None]
        )
        values = tuple(value * valid.unsqueeze(-1) for value in projections)
        history = getattr(manager, "dynamic_conv_history", None) if position else None
        if history is None:
            history = tuple(
                value.new_zeros(value.shape[0], history_len, value.shape[-1]) for value in values
            )
        extended = tuple(
            torch.cat((old, value), dim=1) for old, value in zip(history, values, strict=False)
        )
        context = torch.cat((x.new_zeros(x.shape[0], history_len, x.shape[-1]), x), dim=1)
        result = tuple(
            module(value, context)[:, history_len:]
            for module, value in zip(modules, extended, strict=False)
        )
        manager.dynamic_conv_history = tuple(
            value[:, -history_len:].detach() if history_len else value[:, :0].detach()
            for value in extended
        )
        return result

    def _mix_attention(self, att: torch.Tensor) -> torch.Tensor:
        return att

    def init_weights(
        self,
        *,
        init_method: "InitMethod",
        d_model: int,
        block_idx: int,
        num_blocks: int,
        std: float = 0.02,
        generator: torch.Generator | None = None,
    ) -> None:
        from lobotomy.modeling.nn.transformer.init import InitMethod, init_linear

        del d_model  # Only the per-branch initializers need the model width.

        self.reset_parameters()

        for conv in (self.dynamic_conv_q, self.dynamic_conv_k, self.dynamic_conv_v):
            if conv is not None:
                conv.reset_parameters(generator=generator)

        # Compute std for Q/K/V initialization
        if init_method == InitMethod.fan_in:
            # For fan_in, use 1/√d_in based on actual weight shape (ignores base std parameter).
            # Each projection may have different output dims (n_heads * head_dim vs
            # n_kv_heads * head_dim) but they all have the same input dim.
            for w in (self.w_q, self.w_k, self.w_v):
                w_std = w.in_features**-0.5
                init_linear(w, std=w_std, generator=generator)
        else:
            for w in (self.w_q, self.w_k, self.w_v):
                init_linear(w, std=std, generator=generator)

        # Initialize attention gate projection if present
        if self.w_g is not None:
            g_std = self.w_g.in_features ** (-0.5) if init_method == InitMethod.fan_in else std
            init_linear(self.w_g, std=g_std, generator=generator)

        # Compute std for w_out initialization
        if init_method == InitMethod.fan_in:
            std = self.w_out.in_features**-0.5
        elif init_method == InitMethod.llama:
            std = std / (2 * num_blocks) ** 0.5
        elif init_method == InitMethod.llama_depth:
            std = std / (2 * (block_idx + 1)) ** 0.5

        init_linear(self.w_out, std=std, generator=generator)

    def init_kv_cache_manager(self, batch_size: int, max_seq_len: int):
        """
        Initialize the kv cache manager for attention. When the kv cache manager exists,
        kv caching will be used during the forward pass. This should only be called during
        inference.

        :param batch_size: The batch size for the cache.
        :param max_seq_len: The maximum sequence length for the cache.
        """
        self.backend.assert_supports_kv_cache()

        self.kv_cache_manager = KVCacheManager(
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            num_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            device=self.w_k.weight.device,
            dtype=(
                torch.get_autocast_dtype(self.w_k.weight.device.type)
                if torch.is_autocast_enabled(self.w_k.weight.device.type)
                else self.w_k.weight.dtype
            ),
        )

    def num_flops_per_token(self, seq_len: int) -> int:
        """
        This accounts for:
        - Linear projections (Q, K, V, output, and gating if enabled)
        - Attention computation (QK^T and softmax(QK^T) @ V)
        - Sliding window attention (reduced effective sequence length)
        """
        # 6 FLOPs per parameter (2 ops * 3 for forward+backward)
        param_flops = 6 * sum(p.numel() for p in self.parameters())

        # Attention computation (QK^T and Attn*V)
        # 12x multiplier: 2 matmuls * 2 ops each * 3 for forward+backward
        # For sliding window attention, effective sequence length is limited by window size
        # Note that flash attention technically uses more flops (14x multiplier) due to
        # recomputation, however, we just compute the idealized flops for SDPA.
        effective_seq_len = min(self.window_size, seq_len) if self.window_size else seq_len
        attn_flops = 12 * self.n_heads * self.head_dim * effective_seq_len

        conv_flops = sum(
            6 * conv.width * conv.channels
            for conv in (self.dynamic_conv_q, self.dynamic_conv_k, self.dynamic_conv_v)
            if conv is not None
        )
        return param_flops + attn_flops + conv_flops


# FIXME: do these need to be top-level in the attention.attention module?
class _ExpandHeadMix(torch.autograd.Function):
    """Repeat a head mix along the channel diagonal, which is fixed."""

    @staticmethod
    def forward(ctx, mix, identity, groups):
        rows, cols = mix.shape
        ctx.width = width = identity.shape[0]
        blocks = identity[None, :, None, :] * mix[:, None, :, None]
        operator = blocks.reshape(rows * width, cols * width)
        if groups == 1:
            return operator
        return operator.expand(groups, -1, -1).contiguous()

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad):
        width = ctx.width
        blocks = grad.unflatten(-2, (-1, width)).unflatten(-1, (-1, width))
        # Only the diagonal of each channel block depends on the mix weight.
        diagonal = blocks.diagonal(dim1=-3, dim2=-1)
        if grad.ndim == 3:
            # Restore channel order before the single BF16 reduction. Expanding
            # outside this function would sum groups first and round twice.
            diagonal = diagonal.permute(1, 2, 0, 3).flatten(2)
        return diagonal.sum(-1), None, None


def _head_mix_operators(
    mix_to_rank: torch.Tensor, mix_to_heads: torch.Tensor, width: int, groups: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the two head-mix operators for each group of ``width`` channels.

    Each mix contracts over heads separately for every channel, so it is the same head mix
    repeated on the diagonal of the channel dimension. Written that way the contraction
    becomes one matmul over tokens, where the token dimension is the matmul's row position.
    Written as ``einsum("bthd,hr->btrd")`` instead, the contraction is a ``(heads, rank) x
    (rank, head_dim)`` product per token, which runs as one matvec per token and head; on an
    Ascend NPU that form measured 61x slower than this one, and it was over two thirds of a
    training step.
    """
    # An explicit int32 range, because ``torch.eye`` lowers to an equality between two
    # ranges and the compiler picks the narrowest one that fits, which is uint8 for a
    # head_dim under 256. The device's range kernel has no uint8 output, so the identity is
    # built from a dtype it does have instead of relying on that choice.
    index = torch.arange(width, dtype=torch.int32, device=mix_to_rank.device)
    eye = (index[:, None] == index[None, :]).to(mix_to_rank.dtype)
    return _ExpandHeadMix.apply(mix_to_rank, eye, groups), _ExpandHeadMix.apply(
        mix_to_heads.T, eye, groups
    )


def _dense_postmix(att, a, b, width):
    heads, head_dim = att.shape[-2:]
    groups = head_dim // width
    down, up = _head_mix_operators(a, b, width, groups)
    if groups == 1:
        mixed = att.reshape(-1, heads * head_dim) @ down
        return att + (mixed @ up).reshape_as(att)

    # Channels mix independently. Batching groups avoids multiplying by the
    # zeros between them, while keeping the token reduction intact in backward.
    split = att.reshape(-1, heads, groups, width)
    grouped = split.permute(2, 0, 1, 3).contiguous().flatten(2)
    mixed = torch.bmm(torch.bmm(grouped, down), up)
    restored = mixed.unflatten(-1, (heads, width)).permute(1, 2, 0, 3)
    return att + restored.reshape_as(att)


class VirtualHeadAttention(Attention):
    """VHA with factorized query expansion and low-rank residual head mixing.

    ``n_heads`` counts virtual heads. Each physical head is transformed by every
    expansion matrix, with the resulting heads ordered by expansion matrix. The
    default expansion equals the KV head count, matching the paper's grouping.
    For example, 16 virtual heads, 2 KV heads, and expansion 2 use 8 physical
    query heads. Both the KV head count and expansion must divide ``n_heads``.
    With other expansion factors, contiguous virtual heads are assigned to KV
    heads in the same order as standard grouped-query attention.
    """

    def __init__(
        self,
        *,
        virtual_expansion: int | None = None,
        postmix_rank: int | None = None,
        virtual_kernel_backend: Literal["auto", "torch"] = "auto",
        **kwargs,
    ):
        if virtual_kernel_backend not in ("auto", "torch"):
            raise OLMoConfigurationError("Invalid virtual attention kernel backend")
        n_heads = kwargs["n_heads"]
        kv_heads = kwargs.get("n_kv_heads")
        config = AttentionConfig(
            name=AttentionType.virtual,
            n_heads=n_heads,
            n_kv_heads=kv_heads,
            virtual_expansion=virtual_expansion,
            postmix_rank=postmix_rank,
        )
        expansion, physical_heads, rank = config.virtual_dimensions()
        super().__init__(**kwargs, _physical_heads=physical_heads)
        self.virtual_expansion = expansion
        self.n_physical_heads = physical_heads
        self.postmix_rank = rank
        self.virtual_kernel_backend = virtual_kernel_backend
        self.premix = nn.Parameter(
            torch.empty(
                expansion,
                self.head_dim,
                self.head_dim,
                dtype=self.w_q.weight.dtype,
                device=self.w_q.weight.device,
            )
        )
        self.postmix_a = nn.Parameter(
            torch.empty(
                n_heads,
                rank,
                dtype=self.w_q.weight.dtype,
                device=self.w_q.weight.device,
            )
        )
        self.postmix_b = nn.Parameter(torch.empty_like(self.postmix_a))
        mark_hyperball_exempt(self, "postmix_b")
        self._init_mix_weights()

    def _init_mix_weights(self, generator: torch.Generator | None = None) -> None:
        with torch.no_grad():
            nn.init.normal_(self.premix, std=0.002, generator=generator)
            self.premix.add_(
                torch.eye(self.head_dim, device=self.premix.device, dtype=self.premix.dtype)
            )
            nn.init.normal_(self.postmix_a, std=0.02, generator=generator)
            nn.init.zeros_(self.postmix_b)

    def init_weights(
        self,
        *,
        init_method: "InitMethod",
        d_model: int,
        block_idx: int,
        num_blocks: int,
        std: float = 0.02,
        generator: torch.Generator | None = None,
    ) -> None:
        super().init_weights(
            init_method=init_method,
            d_model=d_model,
            block_idx=block_idx,
            num_blocks=num_blocks,
            std=std,
            generator=generator,
        )
        self._init_mix_weights(generator)

    # FIXME: this function is really weird and has a lot of obscure gating
    # that should possibly be explained and/or configured better
    def _expand_queries(self, q: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        q = q.reshape(batch_size, seq_len, self.n_physical_heads, self.head_dim)
        device_type = q.device.type
        if (
            self.virtual_kernel_backend == "auto"
            and resolve(q.device).supports_triton_kernels
            and q.is_contiguous()
            and q.dtype in (torch.bfloat16, torch.float16)
            and self.premix.is_contiguous()
            and 16 <= self.head_dim <= 128
            and (
                (not torch.is_autocast_enabled(device_type) and q.dtype == self.premix.dtype)
                or (
                    torch.is_autocast_enabled(device_type)
                    and q.dtype == torch.get_autocast_dtype(device_type)
                )
            )
        ):
            try:
                from ...kernels.cuda.hyper_mix import expand_queries
            except ImportError:
                expand_queries = None
            if expand_queries is not None:
                return expand_queries(q, self.premix).reshape(batch_size, seq_len, -1)
        if (
            self.virtual_kernel_backend == "auto"
            and device_type == "npu"
            and q.dtype == self.premix.dtype == torch.bfloat16
            and not torch.is_autocast_enabled(device_type)
        ):
            # Build the GQA head groups in their final order. The Ascend einsum path
            # instead transposes the expanded query tensor and its gradient.
            flat = q.flatten(0, 2)
            parts = [(flat @ self.premix[g]).reshape_as(q) for g in range(self.virtual_expansion)]
            if len(parts) == 1:
                return parts[0].reshape(batch_size, seq_len, -1)
            return torch.stack(parts, dim=2).reshape(batch_size, seq_len, -1)
        return torch.einsum("btid,gde->btgie", q, self.premix).reshape(batch_size, seq_len, -1)

    def _mix_attention(self, att: torch.Tensor) -> torch.Tensor:
        device_type = att.device.type
        if (
            self.virtual_kernel_backend == "auto"
            and resolve(att.device).supports_triton_kernels
            and att.ndim == 4
            and att.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and att.shape[-2] * att.shape[-1] <= 4096
            and self.postmix_a.is_contiguous()
            and self.postmix_b.is_contiguous()
            and self.postmix_a.dtype == self.postmix_b.dtype
            and (
                (not torch.is_autocast_enabled(device_type) and att.dtype == self.postmix_a.dtype)
                or (
                    torch.is_autocast_enabled(device_type)
                    and att.dtype == torch.get_autocast_dtype(device_type)
                )
            )
            and self.postmix_rank <= 8
        ):
            try:
                from ...kernels.cuda.hyper_mix import postmix
            except ImportError:
                postmix = None
            if postmix is not None:
                return postmix(att, self.postmix_a, self.postmix_b)
        width = self._dense_postmix_width(device_type)
        if width is not None:
            return _dense_postmix(att, self.postmix_a, self.postmix_b, width)
        mixed = torch.einsum("bthd,hr->btrd", att, self.postmix_a)
        return att + torch.einsum("btrd,hr->bthd", mixed, self.postmix_b)

    def _dense_postmix_width(self, device_type: str) -> int | None:
        if self.virtual_kernel_backend != "auto" or device_type != "npu":
            return None
        if (
            # FIXME: where did this come from?
            (self.n_heads, self.postmix_rank, self.head_dim) == (16, 4, 128)
            and self.postmix_a.dtype == self.postmix_b.dtype == torch.bfloat16
            and not torch.is_autocast_enabled(device_type)
        ):
            return 16
        return self.head_dim

    def _premix_fused_queries(
        self, x: torch.Tensor, batch_size: int, seq_len: int
    ) -> torch.Tensor | None:
        if (
            self.virtual_kernel_backend == "auto"
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and self.w_q.weight.dtype == torch.bfloat16
            and self.premix.dtype == torch.bfloat16
            and self.w_q.weight.is_contiguous()
            and self.premix.is_contiguous()
            and self.clip_qkv is None
            and self.dynamic_conv_q is None
            and not torch.is_autocast_enabled(x.device.type)
        ):
            # premix[g] maps a physical head [D] to expansion g [D]. Fold it into
            # the query projection weight so one matmul replaces w_q + two expansions.
            w = self.w_q.weight.view(self.n_physical_heads, self.head_dim, -1)
            weff = torch.matmul(self.premix.transpose(1, 2).unsqueeze(1), w.unsqueeze(0)).reshape(
                -1, w.shape[-1]
            )
            beff = None
            if self.w_q.bias is not None and self.w_q.bias.dtype == torch.bfloat16:
                bias = self.w_q.bias.view(self.n_physical_heads, self.head_dim)
                beff = torch.matmul(bias.unsqueeze(0), self.premix).reshape(-1)
            return F.linear(x, weff, beff).reshape(batch_size, seq_len, -1)
        return None

    def _attention_output(
        self, att: torch.Tensor, x: torch.Tensor, batch_size: int, seq_len: int
    ) -> torch.Tensor:
        if (
            self.gate is None
            and att.device.type == "npu"
            and att.dtype == torch.bfloat16
            and att.is_contiguous()
            and self.w_out.weight.dtype == torch.bfloat16
            and self.postmix_a.dtype == torch.bfloat16
            and self.postmix_b.dtype == torch.bfloat16
            and self.w_out.weight.is_contiguous()
            and self.postmix_a.is_contiguous()
            and self.postmix_b.is_contiguous()
            and self.postmix_a.shape[0] == att.shape[-2]
            and self.w_out.in_features == self.n_heads * self.head_dim
            and not torch.is_autocast_enabled(att.device.type)
        ):
            # postmix is linear in the head dimension and w_out is linear over all
            # heads, so compose them into one [d_model, n_heads * head_dim] weight.
            # The head mix is M = postmix_a @ postmix_b.T applied to the head axis of
            # the output projection, so no transposes or intermediate rank tensors are
            # needed to fold it in.
            w = self.w_out.weight.view(self.w_out.out_features, self.n_heads, self.head_dim)
            mix = torch.matmul(self.postmix_a, self.postmix_b.T)
            eff = w + torch.matmul(mix, w)
            out = att.reshape(batch_size, seq_len, self.n_heads * self.head_dim)
            return F.linear(out, eff.reshape(self.w_out.weight.shape), self.w_out.bias)
        return super()._attention_output(att, x, batch_size, seq_len)

    def num_flops_per_token(self, seq_len: int) -> int:
        mix_params = self.premix.numel() + self.postmix_a.numel() + self.postmix_b.numel()
        premix_flops = 6 * self.n_heads * self.head_dim * self.head_dim
        postmix_flops = 12 * self.n_heads * self.postmix_rank * self.head_dim
        postmix_flops *= self._dense_postmix_width(self.postmix_a.device.type) or 1
        return super().num_flops_per_token(seq_len) - 6 * mix_params + premix_flops + postmix_flops

    def virtual_folding_param_delta(self) -> int:
        added_query = (
            (self.n_heads - self.n_physical_heads)
            * self.head_dim
            * (self.d_model + int(self.w_q.bias is not None))
        )
        return added_query - self.premix.numel() - self.postmix_a.numel() - self.postmix_b.numel()


class FusedAttention(SequenceMixer):
    """
    An "fused" implementation of multi-head self-attention.

    Intra-document masking is supported by passing in the ``max_doc_len`` and ``cu_doc_lens``
    parameters to :meth:`forward()`.

    .. warning::
        Currently this is only supported with the "flash_2" backend.

    .. warning::
        If using RoPE, this requires that you use the "fused" RoPE implementation
        (:class:`~lobotomy.modeling.nn.rope.FusedRotaryEmbedding`).

    :param d_model: The model hidden size.
    :param n_heads: The number of attention heads.
    :param bias: Include biases with linear layers.
    :param rope: The config for RoPE, if RoPE should be used.
    :param clip_qkv: Clip QKV to this value, if set.
    :param dropout: Dropout probability.
    :param dtype: The default data type to use for parameters.
    :param init_device: The device to initialize weights on.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        bias: bool = True,
        rope: RoPEConfig | None = None,
        clip_qkv: float | None = None,
        dropout: float = 0.0,
        dtype: torch.dtype = torch.float32,
        backend: AttentionBackendName | None = None,
        init_device: str = "cpu",
        cache: BufferCache | None = None,
    ):
        super().__init__()

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=bias, dtype=dtype, device=init_device)
        self.w_out = nn.Linear(d_model, d_model, bias=bias, dtype=dtype, device=init_device)
        self.clip_qkv = clip_qkv
        self.rope: FusedRotaryEmbedding | None = None
        if rope is not None:
            if rope.name != "fused":
                raise OLMoConfigurationError(f"{self.__class__.__name__} requires fused RoPE")
            rope_class = rope.build(self.head_dim, cache=cache)
            assert isinstance(rope_class, FusedRotaryEmbedding)
            self.rope = rope_class

        if backend is not None:
            backend = AttentionBackendName(backend)
        elif backend is None:
            backend = AttentionBackendName.flash_2

        backend.assert_supported()
        backend.assert_supports_packed_qkv()
        log.info("Using attention backend '%s'", backend)
        self.backend = backend.build(
            head_dim=self.head_dim, n_heads=self.n_heads, dropout_p=dropout, cache=cache
        )

    def forward(
        self,
        x: torch.Tensor,
        max_doc_len: int | None = None,
        cu_doc_lens: torch.Tensor | None = None,
        pos_sin: torch.Tensor | None = None,
        pos_cos: torch.Tensor | None = None,
        freqs_cis: torch.Tensor | None = None,
        cache_leftpad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Apply attention to the input.

        :param x: The input of shape ``(batch_size, seq_len, d_model)``.
        :param max_doc_len: The maximum document length in the input ``x``.
            Required together with ``cu_doc_lens`` when using intra-document masking.
        :param cu_doc_lens: Cumulative document lengths in the input ``x``, a 1D
            :class:`torch.int32` tensor that should always have one more element than there
            are documents (the first element in the tensor should always be ``0``).
            Required together with ``max_doc_len`` when using intra-document masking.

        :returns: The output of attention with shape ``(batch_size, seq_len, d_model)``.
        """
        if cache_leftpad:
            raise NotImplementedError(
                "cache_leftpad is not supported for the fused attention variant"
            )
        if cu_doc_lens is not None and self.rope is not None:
            raise NotImplementedError(
                "Intra-document RoPE (cu_doc_lens) is not yet supported by FusedAttention"
            )

        B, T, _ = x.shape

        # qkv has shape (batch_size, seq_len, 3, n_heads, head_dim).
        qkv = self.w_qkv(x).view(B, T, 3, self.n_heads, self.head_dim)

        if self.clip_qkv is not None:
            qkv.clamp_(min=-self.clip_qkv, max=self.clip_qkv)

        if self.rope is not None:
            qkv = self.rope(qkv, pos_sin=pos_sin, pos_cos=pos_cos, freqs_cis=freqs_cis)

        att = self.backend(
            qkv,
            cu_doc_lens=cu_doc_lens,
            max_doc_len=max_doc_len,
        )

        att = att.view(B, T, -1)  # type: ignore[attr-defined]

        # att now has shape (batch_size, seq_len, d_model).
        return self.w_out(att)

    def init_weights(
        self,
        *,
        init_method: "InitMethod",
        d_model: int,
        block_idx: int,
        num_blocks: int,
        std: float = 0.02,
        generator: torch.Generator | None = None,
    ) -> None:
        from lobotomy.modeling.nn.transformer.init import InitMethod, init_linear

        del d_model  # Only the per-branch initializers need the model width.

        # Compute std for fused QKV initialization
        if init_method == InitMethod.fan_in:
            std = self.w_qkv.in_features**-0.5

        init_linear(self.w_qkv, std=std, generator=generator)

        # Compute std for w_out initialization
        if init_method == InitMethod.fan_in:
            std = self.w_out.in_features**-0.5
        elif init_method == InitMethod.llama:
            std = std / (2 * num_blocks) ** 0.5
        elif init_method == InitMethod.llama_depth:
            std = std / (2 * (block_idx + 1)) ** 0.5

        init_linear(self.w_out, std=std, generator=generator)

    def num_flops_per_token(self, seq_len: int) -> int:
        # 6 FLOPs per parameter (2 ops * 3 for forward+backward)
        param_flops = 6 * sum(p.numel() for p in self.parameters())

        # Attention computation (QK^T and Attn*V)
        # 12x multiplier: 2 matmuls * 2 ops each * 3 for forward+backward
        attn_flops = 12 * self.n_heads * self.head_dim * seq_len

        return param_flops + attn_flops
