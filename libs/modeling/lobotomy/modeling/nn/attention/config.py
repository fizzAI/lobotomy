"""Configuration for the attention sequence mixer."""

from dataclasses import dataclass
from typing import List, Literal, Optional

from lobotomy.config import Config, StrEnum
from lobotomy.runtime.dtypes import DType
from lobotomy.config.exceptions import OLMoConfigurationError

from ..buffer_cache import BufferCache
from ..layer_norm import LayerNormConfig
from ..rope import RoPEConfig
from .backend import AttentionBackendName
from .base import SequenceMixer, SequenceMixerConfig
from .dynamic_conv import DynamicConvConfig

__all__ = [
    "AttentionConfig",
    "AttentionType",
    "GateActivation",
    "GateConfig",
    "GateGranularity",
    "SlidingWindowAttentionConfig",
]


class GateGranularity(StrEnum):
    headwise = "headwise"
    """Head-wise gating: one gate value per attention head, broadcast across head dimension."""
    elementwise = "elementwise"
    """Element-wise gating: one gate value per output element."""


class GateActivation(StrEnum):
    sigmoid = "sigmoid"
    """``sigmoid(W_g @ x)``, bounded to (0, 1) with a value of 0.5 at zero preactivation."""
    silu = "silu"
    """
    Zero-centred SiLU: ``SiLU(W_g @ x + 1.15)``.

    With fan-in initialisation and unit-variance inputs the preactivation has roughly zero
    mean and unit variance, so the 1.15 offset puts the gate near 1 (identity) rather than
    the 0.5 of a sigmoid.
    """


@dataclass
class GateConfig(Config):
    granularity: GateGranularity = GateGranularity.headwise
    """The granularity of gating to use."""
    activation: GateActivation = GateActivation.sigmoid
    """The activation applied to the gate projection."""
    full_precision: bool = True
    """Whether to always apply gating in full precision regardless of the input data type."""


@dataclass
class SlidingWindowAttentionConfig(Config):
    pattern: List[int]
    """
    The pattern of window sizes to use for attention, repeated to cover all layers.
    A value of -1 indicates full attention. For example, a pattern of ``[4096, 4096, 4096, -1]``
    means that for each set of 4 layers, the first 3 will use a window size of 4096,
    and the last layer will use full attention.
    """

    force_full_attention_on_first_layer: bool = True
    """
    If `True`, the first transformer layer will always use full attention, regardless of the pattern.
    """

    force_full_attention_on_last_layer: bool = True
    """
    If `True`, the last transformer layer will always use full attention, regardless of the pattern.
    """

    def _get_window_size(self, layer_idx: int, n_layers: int) -> int:
        """
        Get the window size for a given layer, returning -1 for full attention.
        """
        if self.force_full_attention_on_first_layer and layer_idx == 0:
            return -1
        if self.force_full_attention_on_last_layer and layer_idx == (n_layers - 1):
            return -1

        # Adjust the layer index if the first layer is special-cased to full attention
        # (in which case the pattern is applied starting from the second layer)
        effective_layer_idx = layer_idx
        if self.force_full_attention_on_first_layer:
            effective_layer_idx -= 1

        window_size = self.pattern[effective_layer_idx % len(self.pattern)]
        if window_size <= 0 and window_size != -1:
            raise OLMoConfigurationError(
                f"Sliding window size must be positive or -1 (got {window_size})"
            )
        return window_size

    def should_use_swa(self, layer_idx: int, n_layers: int) -> bool:
        """
        Returns `True` if the given layer uses sliding window attention.
        """
        return self._get_window_size(layer_idx, n_layers) != -1

    def get_window_size(self, layer_idx: int, n_layers: int) -> int:
        """
        Get the sliding window size for a given layer.
        """
        window_size = self._get_window_size(layer_idx, n_layers)
        if window_size == -1:
            raise ValueError(f"Layer {layer_idx} is not configured for sliding window attention.")
        return window_size


class AttentionType(StrEnum):
    """
    An enumeration of the different attention implementations.
    """

    default = "default"
    """
    ➡️ :class:`Attention`
    """
    fused = "fused"
    """
    ➡️ :class:`FusedAttention`
    """
    normalized = "normalized"
    """
    ➡️ :class:`NormalizedAttention`
    """
    virtual = "virtual"


@SequenceMixerConfig.register("attention")
@dataclass
class AttentionConfig(SequenceMixerConfig["SequenceMixer"]):
    """
    A configuration class for easily building any of the different attention modules.

    See the individual :class:`Attention` subclasses for a description of the configuration options.
    """

    name: AttentionType = AttentionType.default
    """
    The name of the implementation.
    """
    n_heads: int = 16
    n_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    bias: Optional[bool] = None
    gate: Optional[GateConfig] = None
    rope: Optional[RoPEConfig] = None
    clip_qkv: Optional[float] = None
    qk_norm: Optional[LayerNormConfig] = None
    dropout: Optional[float] = None
    backend: Optional[AttentionBackendName] = None
    dtype: DType = DType.float32
    sliding_window: Optional[SlidingWindowAttentionConfig] = None
    use_head_qk_norm: Optional[bool] = None
    use_attention_sink: bool = False
    """
    Include a learned, zero-initialized softmax sink bias for each query head. The sink
    contributes only to the softmax denominator, allowing attention weights to sum to
    less than one. Supported by the torch and flash_4 backends with unfused attention.
    """
    virtual_expansion: Optional[int] = None
    """Number of virtual heads produced per physical query head; defaults to the KV head count."""
    postmix_rank: Optional[int] = None
    """Postmix bottleneck rank; defaults to half the physical query head count, at least one."""
    virtual_kernel_backend: Literal["auto", "torch"] = "auto"
    """Select automatic Triton dispatch or PyTorch for virtual-head mixing."""
    dynamic_conv: Optional[DynamicConvConfig] = None

    def _virtual_dimensions(self) -> tuple[int, int, int]:
        kv_heads = self.n_kv_heads if self.n_kv_heads is not None else self.n_heads
        expansion = self.virtual_expansion if self.virtual_expansion is not None else kv_heads
        if self.n_heads <= 0 or kv_heads <= 0 or expansion <= 0:
            raise OLMoConfigurationError("head counts and virtual_expansion must be positive")
        if self.n_heads % kv_heads or self.n_heads % expansion:
            raise OLMoConfigurationError(
                "n_heads must be divisible by n_kv_heads and virtual_expansion"
            )
        physical_heads = self.n_heads // expansion
        rank = self.postmix_rank if self.postmix_rank is not None else max(1, physical_heads // 2)
        if rank <= 0:
            raise OLMoConfigurationError("postmix_rank must be positive")
        return expansion, physical_heads, rank

    def virtual_folding_param_delta(self, d_model: int) -> int:
        """Change in parameter count if VHA is folded into standard GQA projections."""
        if self.name != AttentionType.virtual:
            return 0
        expansion, physical_heads, rank = self._virtual_dimensions()
        head_dim = self.head_dim or d_model // self.n_heads
        bias = self.bias if self.bias is not None else True
        added_query = (self.n_heads - physical_heads) * head_dim * (d_model + int(bias))
        removed_mixing = expansion * head_dim**2 + 2 * self.n_heads * rank
        return added_query - removed_mixing

    def num_params(self, d_model: int) -> int:
        """
        The number of params that the attention implementation will have once built.

        :param d_model: The model dimensionality.
        """
        n_heads = self.n_heads
        n_kv_heads = self.n_kv_heads or n_heads
        head_dim = self.head_dim or d_model // n_heads
        bias = self.bias if self.bias is not None else self.name != AttentionType.normalized

        params = 0
        if self.use_attention_sink:
            params += n_heads

        # Block attention Q projection.
        physical_heads = (
            self._virtual_dimensions()[1] if self.name == AttentionType.virtual else n_heads
        )
        params += d_model * physical_heads * head_dim
        if bias:
            params += physical_heads * head_dim

        if self.name == AttentionType.virtual:
            expansion, _, rank = self._virtual_dimensions()
            params += expansion * head_dim * head_dim + 2 * n_heads * rank

        if self.dynamic_conv is not None:
            if self.name not in (AttentionType.default, AttentionType.virtual):
                raise OLMoConfigurationError(
                    "dynamic convolution requires default or virtual attention"
                )
            params += self.dynamic_conv.num_params(d_model, physical_heads * head_dim)
            params += 2 * self.dynamic_conv.num_params(d_model, n_kv_heads * head_dim)

        # Block attention KV projections.
        params += 2 * d_model * n_kv_heads * head_dim
        if bias:
            params += 2 * n_kv_heads * head_dim

        # Block attention QK norm.
        if self.qk_norm is not None:
            if self.use_head_qk_norm:
                params += 2 * self.qk_norm.num_params(head_dim)
            else:
                params += self.qk_norm.num_params(n_heads * head_dim)  # q_norm
                params += self.qk_norm.num_params(n_kv_heads * head_dim)  # k_norm

        # Block attention out.
        params += n_heads * head_dim * d_model
        if bias:
            params += d_model

        # Block attention gate projection.
        if self.gate is not None:
            if self.gate.granularity == GateGranularity.headwise:
                params += d_model * n_heads
                if bias:
                    params += n_heads
            elif self.gate.granularity == GateGranularity.elementwise:
                params += d_model * (n_heads * head_dim)
                if bias:
                    params += n_heads * head_dim

        # Block QK scaling factors.
        if self.name == AttentionType.normalized:
            params += n_heads * head_dim
            params += n_kv_heads * head_dim

        return params

    def build(
        self,
        d_model: int,
        *,
        layer_idx: int,
        n_layers: int,
        init_device: str = "cpu",
        cache: Optional[BufferCache] = None,
    ) -> "SequenceMixer":
        """
        Build the corresponding attention module.

        :param d_model: The model dimensionality.
        :param init_device: The device to initialize the parameters on, e.g. "cpu", "meta".
        """
        kwargs = self.as_dict(exclude_none=True, recurse=False)
        kwargs.pop("name")

        if self.virtual_kernel_backend not in ("auto", "torch"):
            raise OLMoConfigurationError("Invalid virtual attention kernel backend")
        if self.name != AttentionType.virtual:
            kwargs.pop("virtual_kernel_backend", None)
            if self.virtual_expansion is not None or self.postmix_rank is not None:
                raise OLMoConfigurationError("virtual attention options require name='virtual'")
            kwargs.pop("virtual_expansion", None)
            kwargs.pop("postmix_rank", None)
        else:
            self._virtual_dimensions()

        sliding_window_config: Optional[SlidingWindowAttentionConfig] = kwargs.pop(
            "sliding_window", None
        )
        if sliding_window_config is not None and sliding_window_config.should_use_swa(
            layer_idx, n_layers
        ):
            kwargs["window_size"] = sliding_window_config.get_window_size(layer_idx, n_layers)
        else:  # global (non-SWA) layer
            rope_config: Optional[RoPEConfig] = kwargs.get("rope")
            if rope_config is not None and rope_config.no_global_rope:
                kwargs["rope"] = None

        kwargs.update(
            dtype=kwargs.pop("dtype").as_pt(),
            d_model=d_model,
            init_device=init_device,
            cache=cache,
        )

        # Imported here so that configuration can be imported without the implementations.
        from .attention import Attention, FusedAttention, NormalizedAttention, VirtualHeadAttention

        try:
            if self.name == "default":
                return Attention(**kwargs)
            elif self.name == "virtual":
                return VirtualHeadAttention(**kwargs)
            elif self.name == "fused":
                if kwargs.pop("use_attention_sink"):
                    raise OLMoConfigurationError(
                        "'use_attention_sink' is not supported with fused attention"
                    )
                if "window_size" in kwargs:
                    raise OLMoConfigurationError(
                        "'window_size' is not supported with fused attention"
                    )
                return FusedAttention(**kwargs)
            elif self.name == "normalized":
                if "window_size" in kwargs:
                    raise OLMoConfigurationError(
                        "'window_size' is not supported with normalized attention"
                    )
                return NormalizedAttention(**kwargs)
            else:
                raise NotImplementedError(self.name)
        except TypeError as e:
            raise OLMoConfigurationError(
                f"invalid options for '{self.name}' {self.__class__.__name__}, {e}"
            ) from e
