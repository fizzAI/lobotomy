from abc import abstractmethod
from dataclasses import dataclass
from functools import lru_cache, partial
from inspect import signature
from itertools import pairwise
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING, ClassVar

import torch
import torch.nn.functional as F
from packaging.version import Version
from torch import nn

from lobotomy.config import StrEnum
from lobotomy.modeling.nn.attention.kv_cache import KVCacheManager
from lobotomy.modeling.nn.buffer_cache import BufferCache
from lobotomy.runtime.accelerator import resolve

from .flash_attn_api import (
    dispatch_flash_attn,
    dispatch_flash_attn_3,
    dispatch_flash_attn_3_qkvpacked,
    dispatch_flash_attn_3_with_kvcache,
    dispatch_flash_attn_4,
    dispatch_flash_attn_qkvpacked,
    dispatch_flash_attn_with_kvcache,
    has_flash_attn_2,
    has_flash_attn_3,
    has_flash_attn_4,
)
from .te_attn_api import TEDotProductAttention, has_te_attn

if TYPE_CHECKING:
    from collections.abc import Callable

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:
    create_block_mask = flex_attention = None

try:
    from torch.nn.attention.flex_attention import AuxRequest
except ImportError:
    AuxRequest = None

try:
    from torch.nn.attention.flex_attention import FlexKernelOptions
except ImportError:
    FlexKernelOptions = None


class AttentionBackendName(StrEnum):
    """
    An enumeration of the different attention backends.
    """

    torch = "torch"
    """
    PyTorch's built-in SDPA. Works on all devices. ➡️ :class:`TorchAttentionBackend`
    """
    flex = "flex"
    """
    Compiled PyTorch FlexAttention with causal/document/sliding masks and learned sinks.
    ➡️ :class:`FlexAttentionBackend`
    """
    flex_flash = "flex_flash"
    """
    FlexAttention with the FlashAttention 4 kernel backend, on supported GPUs.
    ➡️ :class:`FlexFlashAttentionBackend`
    """
    flash_2 = "flash_2"
    """
    Flash attention 2 from the `flash-attn <https://github.com/Dao-AILab/flash-attention>`_ library.
    Supports Ampere (SM 8.0+) and newer NVIDIA GPUs.
    ➡️ :class:`FlashAttention2Backend`
    """
    flash_3 = "flash_3"
    """
    Flash attention 3 (beta) from the `flash-attn <https://github.com/Dao-AILab/flash-attention>`_
    library ``hopper/`` subdirectory. Supports Hopper (SM 9.0) GPUs only (H100/H800).
    ➡️ :class:`FlashAttention3Backend`
    """
    flash_4 = "flash_4"
    """
    Flash attention 4, the CUTE implementation from `flash-attn <https://github.com/Dao-AILab/flash-attention>`_
    in the ``flash_attn/cute`` subdirectory. GPU and feature support depend on the kernel;
    native sink gradients require SM90 or SM100/SM110, and are unavailable on SM120.
    ➡️ :class:`FlashAttention4Backend`
    """
    te = "te"
    """
    Transformer Engine attention. Supports Hopper (SM 9.0+) and newer NVIDIA GPUs.
    ➡️ :class:`TEAttentionBackend`.
    """
    flash_npu = "flash_npu"
    """
    FlashAttention v2 from `flash-attn-npu <https://github.com/MinghuasLab/flash-attention-npu>`_
    for Ascend 910B/C. ➡️ :class:`FlashAttentionNPUBackend`
    """
    flash_npu_3 = "flash_npu_3"
    """
    FlashAttention v3 from ``flash-attn-npu``. Requires zero attention dropout.
    ➡️ :class:`FlashAttentionNPU3Backend`
    """
    npu_fusion = "npu_fusion"
    """
    Ascend's default fused attention (``torch_npu.npu_fusion_attention``).
    ➡️ :class:`NPUFusionAttentionBackend`
    """

    @classmethod
    def preferred(cls) -> "AttentionBackendName":
        """The backend to use when the configuration does not name one.

        A device that ships a fused attention kernel wants it by default, because it is
        the implementation there that can also attend within a packed batch of documents;
        the portable implementation refuses those batches. Everywhere else the portable
        implementation is the right starting point.
        """
        # FIXME: that docstring is incomprehensible
        if resolve().supports_fused_attention:
            return cls.npu_fusion
        if resolve().supports_flex_attention:
            return cls.flex
        return cls.torch

    def get_class(self) -> type["AttentionBackend"]:
        try:
            return _BACKENDS[str(self)]
        except KeyError:
            raise NotImplementedError(
                f"no attention backend is registered as {str(self)!r}; "
                f"registered: {sorted(_BACKENDS)}"
            ) from None

    def build(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        scale: float | None = None,
        dropout_p: float = 0.0,
        window_size: tuple[int, int] = (-1, -1),
        cache: BufferCache | None = None,
    ) -> "AttentionBackend":
        return self.get_class()(
            head_dim=head_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            scale=scale,
            dropout_p=dropout_p,
            window_size=window_size,
            cache=cache.with_namespace(f"attn_backend={self}") if cache is not None else None,
        )

    def assert_supported(self):
        self.get_class().assert_supported()

    def assert_device_supported(self, *, use_attention_sink: bool = False):
        self.get_class().assert_device_supported(use_attention_sink=use_attention_sink)

    def assert_supports_packed_qkv(self):
        self.get_class().assert_supports_packed_qkv()

    def assert_supports_kv_cache(self):
        self.get_class().assert_supports_kv_cache()

    def assert_supports_attention_sink(self):
        """Validate support for learned attention sink biases."""
        self.get_class().assert_supports_attention_sink()


_BACKENDS: dict[str, type["AttentionBackend"]] = {}


def register_backend(
    name: AttentionBackendName,
) -> "Callable[[type[AttentionBackend]], type[AttentionBackend]]":
    """Record a class as the implementation of ``name``.

    Registration sits next to the class it names, so adding a backend means adding the
    class rather than threading another branch through the enum. The enum itself stays a
    closed set: it is the configuration schema, and a typo there should fail loudly.
    """

    def register(cls: type["AttentionBackend"]) -> type["AttentionBackend"]:
        _BACKENDS[str(name)] = cls
        return cls

    return register


class AttentionBackend(nn.Module):
    """
    Encapsulates a backend for the scaled dot-product attention (SDPA) operation.
    """

    # Static capability flags. The assert_supports_* classmethods turn these into
    # errors at the point of use, so every backend answers each capability question
    # in one place. Features whose support depends on the environment (package
    # availability, device) are checked by assert_supported and by the
    # assert_supports_attention_sink overrides instead.
    supports_swa: bool = False
    supports_packed_qkv: bool = False
    supports_kv_cache: bool = False
    supports_attention_sink: bool = False

    CAPABILITY_DESCRIPTIONS: ClassVar[dict[str, str]] = {
        "swa": "sliding window attention",
        "packed_qkv": "packed QKV",
        "kv_cache": "KV caching",
        "attention_sink": "learned attention sink biases",
    }
    """Wording for each capability in the error :meth:`assert_capability` raises."""

    def __init__(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        scale: float | None = None,
        dropout_p: float = 0.0,
        window_size: tuple[int, int] = (-1, -1),
        cache: BufferCache | None = None,
    ):
        self.assert_supported()
        if window_size != (-1, -1):
            self.assert_supports_swa()
        super().__init__()
        self.head_dim = head_dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.scale = scale
        self.dropout_p = dropout_p
        self.window_size = window_size
        self.cache = cache

    @classmethod
    @abstractmethod
    def assert_supported(cls):
        """
        Validates that this backend is supported on the current system.
        Raises an error if not supported.
        """
        raise NotImplementedError

    @classmethod
    def assert_device_supported(cls, *, use_attention_sink: bool = False) -> None:
        """Validate that this device can run this backend in this configuration.

        A failure here means the local device cannot serve the requested backend, which is
        worth falling back from with a warning. A backend that does not implement a feature
        at all is a configuration error instead, and is checked by the
        ``assert_supports_*`` methods.
        """
        del use_attention_sink
        cls.assert_supported()

    @classmethod
    def assert_capability(cls, capability: str) -> None:
        """
        Validate that this backend supports ``capability``, naming what it would enable.

        :param capability: One of the keys of :data:`CAPABILITY_DESCRIPTIONS`.
        :raises RuntimeError: If the matching ``supports_<capability>`` flag is false.
        """
        if not getattr(cls, f"supports_{capability}"):
            raise RuntimeError(
                f"'{cls.__name__}' doesn't support {cls.CAPABILITY_DESCRIPTIONS[capability]}"
            )

    @classmethod
    def assert_supports_swa(cls):
        """
        Validates that this backend supports sliding window attention (SWA).
        Raises an error if not supported.
        """
        cls.assert_capability("swa")

    @classmethod
    def assert_supports_packed_qkv(cls):
        """
        Validates that this backend supports taking QKV as a single packed tensor.
        Raises an error if not supported.
        """
        cls.assert_capability("packed_qkv")

    @classmethod
    def assert_supports_kv_cache(cls):
        """
        Validates that this backend supports KV caching.
        Raises an error if not supported.
        """
        cls.assert_capability("kv_cache")

    @classmethod
    def assert_supports_attention_sink(cls):
        """Validate support for learned attention sink biases."""
        cls.assert_capability("attention_sink")

    def warmup_cache(self, max_seq_len: int, device: torch.device):
        """
        Warmup the buffer cache.
        """
        del max_seq_len, device

    def _get_local_sink_bias(self, sink_bias: torch.Tensor | None) -> torch.Tensor | None:
        return sink_bias

    @abstractmethod
    def forward(
        self,
        qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        kv_cache_manager: KVCacheManager | None = None,
        sink_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run the attention operation.

        :param sink_bias: An optional learned softmax sink logit for each query head.
            The sink contributes to the denominator but has an implicit zero value.
        """
        raise NotImplementedError


@lru_cache(maxsize=16)
def _use_small_flex_mask_blocks(device: torch.device) -> bool:
    capability = resolve(device).compute_capability(device)
    return (
        capability is not None
        and capability[0] == 12
        and Version(torch.__version__.split("+")[0]) >= Version("2.14")
    )


@torch.compiler.disable()
@lru_cache(maxsize=32)
def get_flex_block_mask(
    seq_len: int,
    window_size: tuple[int, int],
    device: torch.device,
    block_size: tuple[int, int] = (128, 128),
):
    """Share static sparse masks across layers with the same length and window."""
    assert create_block_mask is not None

    def mask(_b, _h, q, k):
        causal = q >= k
        if window_size[0] >= 0:
            causal = causal & (q - k <= window_size[0])
        return causal

    return create_block_mask(
        mask,
        B=None,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=device,
        BLOCK_SIZE=block_size,
        _compile=device.type == "cuda",
    )


@torch.compiler.disable()
def _get_flex_document_block_mask(
    batch_size: int,
    seq_len: int,
    window_size: tuple[int, int],
    cu_doc_lens: torch.Tensor,
    device: torch.device,
    block_size: tuple[int, int],
    batch_groups: int = 1,
):
    """Build a causal/window mask for this batch's document boundaries.

    Document layouts can change between batches, so these masks must not use the
    static length/window cache.
    """
    assert create_block_mask is not None
    positions = torch.arange(batch_size * seq_len, device=device)
    document_ids = torch.bucketize(positions, cu_doc_lens.to(device=device)[1:], right=True).view(
        batch_size, seq_len
    )

    def mask(b, _h, q, k):
        causal = (q >= k) & (q < seq_len) & (k < seq_len)
        if window_size[0] >= 0:
            causal = causal & (q - k <= window_size[0])
        # Sparse kernels may evaluate the mask on the padded edge of a block.
        same_document = (
            document_ids[b // batch_groups, q.clamp(max=seq_len - 1)]
            == document_ids[b // batch_groups, k.clamp(max=seq_len - 1)]
        )
        return causal & same_document

    return create_block_mask(
        mask,
        B=batch_size * batch_groups,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=device,
        BLOCK_SIZE=block_size,
        _compile=device.type == "cuda",
    )


def _flex_attention_forward(
    q, k, v, block_mask, scale, sink_bias, kernel_backend="TRITON", score_mod=None
):
    assert flex_attention is not None
    kwargs = {"block_mask": block_mask, "scale": scale, "enable_gqa": True}
    if score_mod is not None:
        kwargs["score_mod"] = score_mod
    if FlexKernelOptions is not None and "BACKEND" in FlexKernelOptions.__annotations__:
        kwargs["kernel_options"] = {"BACKEND": kernel_backend}
    if sink_bias is None:
        return flex_attention(q, k, v, **kwargs)
    if AuxRequest is not None:
        output, aux = flex_attention(q, k, v, return_aux=AuxRequest(lse=True), **kwargs)
        lse = aux.lse
    else:
        output, lse = flex_attention(q, k, v, return_lse=True, **kwargs)
    # Add the zero-value sink to the denominator without materializing the score matrix.
    # LSE must stay attached: its gradient supplies the sink's correction to Q/K gradients.
    with torch.autocast(q.device.type, enabled=False):
        # Folded GQA supplies per-batch sinks; ordinary attention shares sinks across batches.
        sinks = sink_bias.float()
        if sinks.ndim == 1:
            sinks = sinks.unsqueeze(0)
        factor = (lse.float() - sinks.unsqueeze(-1)).sigmoid()
        return (output.float() * factor.unsqueeze(-1)).to(output.dtype)


_FLEX_NATIVE_ISOLATION = "isolate_recompiles" in signature(torch.compile).parameters


def _compile_flex_kernel(fn, *, compiler_backend=None):
    # Each static program/execution context needs its own eight-entry budget.
    # https://docs.pytorch.org/devlogs/dynamo/2026-05-04-dynamo-isolate-recompiles/
    options = {"fullgraph": True, "dynamic": True}
    if compiler_backend is not None:
        options["backend"] = compiler_backend
    if _FLEX_NATIVE_ISOLATION:
        options["isolate_recompiles"] = True
    else:
        # Dynamo caches belong to code objects, not function instances. Older
        # PyTorch versions need a distinct code object to isolate each program.
        fn = FunctionType(
            fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
        )
    return torch.compile(fn, **options)


@lru_cache(maxsize=128)
def _get_flex_program(cached: bool, program_signature: tuple):
    del program_signature  # The key separates static kernels and execution contexts.
    return _compile_flex_kernel(
        _flex_cached_attention_forward if cached else _flex_attention_forward
    )


def _dispatch_flex_attention(*args, cached: bool, program_signature: tuple):
    if torch.compiler.is_compiling():
        # The enclosing region is already compiled. Trace flex inline so Inductor fuses the
        # attention output gate/sink epilogue into the flex backward template instead of
        # leaving it in a separate graph. Eager callers keep the isolated compiled program
        # below, which owns its own recompile budget.
        fn = _flex_cached_attention_forward if cached else _flex_attention_forward
        return fn(*args)
    q, k, v = args[:3]
    sink = args[7] if cached else args[5]
    mask = None if cached else args[3]
    autocast = torch.is_autocast_enabled(q.device.type)
    context = (
        q.dtype,
        k.dtype,
        v.dtype,
        q.device,
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        q.requires_grad,
        k.requires_grad,
        v.requires_grad,
        None if sink is None else (sink.ndim, sink.requires_grad),
        q.shape[0] == 1,
        q.shape[2] == 1,
        torch.get_autocast_dtype(q.device.type) if autocast else None,
        None if mask is None else getattr(mask.mask_mod, "__code__", None),
    )
    return _get_flex_program(cached, (program_signature, context))(*args)


@lru_cache(maxsize=128)
def _get_compiled_flex_attention(program_signature: tuple = ()):
    return partial(_dispatch_flex_attention, cached=False, program_signature=program_signature)


def _update_kv_cache(k, v, manager: KVCacheManager, *, trim: bool = True):
    start = manager.current_position()
    end = start + k.shape[1]
    if end > manager.k_cache.shape[1]:
        raise ValueError("KV cache capacity exceeded")
    manager.k_cache[:, start:end].copy_(k)
    manager.v_cache[:, start:end].copy_(v)
    return (
        (manager.k_cache[:, :end], manager.v_cache[:, :end])
        if trim
        else (manager.k_cache, manager.v_cache)
    )


def _flex_cached_attention_forward(
    q, k, v, offset, leftpad, window_size, scale, sink_bias, kernel_backend
):
    # Keep KV storage shapes fixed and capture the offset as a tensor, so each
    # new token reuses the decoding graph instead of specializing on its index.
    # https://pytorch.org/blog/flexattention-for-inference/
    def mask_score(score, b, _h, query, key):
        position = query + offset
        valid = (key <= position) & (key >= leftpad[b])
        if window_size[0] >= 0:
            valid = valid & (key >= position - window_size[0])
        # Give padding queries a finite row. Their outputs are discarded, but
        # NaNs there could otherwise pollute padded V entries in the next layer.
        valid = valid | ((position < leftpad[b]) & (key == position))
        return torch.where(valid, score, -float("inf"))

    return _flex_attention_forward(
        q, k, v, None, scale, sink_bias, kernel_backend, score_mod=mask_score
    )


@lru_cache(maxsize=128)
def _get_compiled_flex_cached_attention(program_signature: tuple = ()):
    return partial(_dispatch_flex_attention, cached=True, program_signature=program_signature)


@register_backend(AttentionBackendName.flex)
class FlexAttentionBackend(AttentionBackend):
    """Compiled FlexAttention with causal/document masks, optional windows, and sinks.

    Uses block-sparse masks and differentiable log-sum-exp normalization for sinks.
    The compiled kernel is used even when the enclosing model is not compiled.
    Packed documents use shared cumulative Q/K boundaries. Cached decoding uses a
    tensor-offset mask over fixed KV storage. Attention dropout is not supported.

    Static attention layouts and grad/inference contexts use isolated compile
    caches, while sequence lengths stay dynamic within each compiled program.
    """

    kernel_backend = "TRITON"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.dropout_p:
            raise RuntimeError("FlexAttentionBackend does not support attention dropout")
        # Resolve the cached factory outside Dynamo tracing of the attention forward.
        program_signature = (
            self.head_dim,
            self.n_heads,
            self.n_kv_heads,
            self.window_size,
            self.scale,
            self.kernel_backend,
        )
        self._compiled_attention = _get_compiled_flex_attention(program_signature)
        self._compiled_cached_attention = _get_compiled_flex_cached_attention(program_signature)

    supports_swa = True
    supports_kv_cache = True
    supports_attention_sink = True

    @classmethod
    def assert_supported(cls):
        """Require FlexAttention with differentiable log-sum-exp support."""
        if flex_attention is None or Version(torch.__version__.split("+")[0]) < Version("2.7"):
            raise RuntimeError("FlexAttentionBackend requires PyTorch >= 2.7")

    @classmethod
    def assert_device_supported(cls, *, use_attention_sink: bool = False) -> None:
        super().assert_device_supported(use_attention_sink=use_attention_sink)
        # Compiling transformer blocks does not imply the compiler can lower FlexAttention.
        accelerator = resolve()
        if not accelerator.supports_flex_attention:
            raise RuntimeError(
                f"FlexAttentionBackend is not supported on {accelerator.device_type}"
            )
        # Sinks are implemented by asking the compiled kernel for its log-sum-exp. A
        # compiler that lowers flex attention without that output runs attention fine and
        # cannot train sinks, which is why this is a device check rather than a capability
        # flag.
        if use_attention_sink and not accelerator.supports_compiled_attention_lse:
            raise RuntimeError(
                "FlexAttentionBackend needs a device whose compiler returns attention "
                "log-sum-exp to train with attention sinks"
            )

    def warmup_cache(self, max_seq_len: int, device: torch.device):
        """Build and cache the static causal/window mask before training."""
        get_flex_block_mask(max_seq_len, self.window_size, device, self._mask_block_size(device))

    def _mask_block_size(self, device: torch.device) -> tuple[int, int]:
        if (
            63 <= self.window_size[0] < 128
            and self.head_dim <= 64
            and _use_small_flex_mask_blocks(device)
        ):
            return (64, 64)
        return (128, 128)

    def forward(
        self,
        qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        kv_cache_manager: KVCacheManager | None = None,
        sink_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run compiled attention with native Q/K/V and sink gradients."""
        del local_k_slice

        if not isinstance(qkv, tuple):
            raise TypeError("FlexAttentionBackend requires unpacked QKV")
        if any(
            value is not None
            for value in (
                cu_doc_lens_q,
                cu_doc_lens_k,
                max_doc_len_q,
                max_doc_len_k,
            )
        ):
            raise RuntimeError("FlexAttentionBackend requires shared Q/K document boundaries")
        if max_doc_len is not None and cu_doc_lens is None:
            raise ValueError("max_doc_len requires cu_doc_lens")
        if cu_doc_lens is not None and (cu_doc_lens.ndim != 1 or cu_doc_lens.numel() < 2):
            raise ValueError("cu_doc_lens must be a 1D tensor of cumulative document boundaries")
        q, k, v = qkv
        if kv_cache_manager is not None:
            if cu_doc_lens is not None:
                raise ValueError("Packed documents and KV caching cannot be combined")
            k, v = _update_kv_cache(k, v, kv_cache_manager, trim=False)
        if self.kernel_backend == "FLASH":
            if q.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("flex_flash requires FP16 or BF16 Q/K/V; use flex for FP32")
            _assert_flex_flash_device(q.device)
        if kv_cache_manager is None and q.shape[1] != k.shape[1]:
            raise ValueError("FlexAttentionBackend requires equal query and key sequence lengths")
        if sink_bias is not None and sink_bias.shape != (q.shape[2],):
            raise ValueError("sink_bias must have one scalar per query head")
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        batch_size, heads, seq_len, head_dim = q.shape
        kv_heads = k.shape[1]
        kv_len = k.shape[2]
        repeats = heads // kv_heads
        batch_groups = 1
        if heads & (heads - 1) and repeats > 1:
            if not repeats & (repeats - 1):
                # Triton GQA requires a power-of-two query head count. Treat each KV
                # group as a batch row instead of materializing repeated K/V heads.
                batch_groups = kv_heads
                q = q.reshape(batch_size * kv_heads, repeats, seq_len, head_dim)
                k = k.reshape(batch_size * kv_heads, 1, kv_len, head_dim)
                v = v.reshape(batch_size * kv_heads, 1, kv_len, head_dim)
                if sink_bias is not None:
                    sink_bias = (
                        sink_bias.view(1, kv_heads, repeats)
                        .expand(batch_size, -1, -1)
                        .reshape(batch_size * kv_heads, repeats)
                    )
            else:
                # Non-power-of-two GQA ratios still require the MHA fallback.
                k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
        if kv_cache_manager is not None:
            leftpad = kv_cache_manager.cache_leftpad.repeat_interleave(batch_groups)
            output = self._compiled_cached_attention(
                q,
                k,
                v,
                kv_cache_manager.cache_seqlens,
                leftpad,
                self.window_size,
                self.scale,
                sink_bias,
                self.kernel_backend,
            )
        elif cu_doc_lens is None:
            mask = get_flex_block_mask(
                q.shape[2], self.window_size, q.device, self._mask_block_size(q.device)
            )
        else:
            mask = _get_flex_document_block_mask(
                batch_size,
                q.shape[2],
                self.window_size,
                cu_doc_lens,
                q.device,
                self._mask_block_size(q.device),
                batch_groups=batch_groups,
            )
        if kv_cache_manager is None:
            output = self._compiled_attention(
                q, k, v, mask, self.scale, sink_bias, self.kernel_backend
            )
        if batch_groups != 1:
            output = output.reshape(batch_size, heads, seq_len, head_dim)
        return output.transpose(1, 2).contiguous()


def _assert_flex_flash_device(device: torch.device | None = None):
    accelerator = resolve(device or "cuda")
    capability = accelerator.compute_capability(device) if accelerator.is_available() else None
    if capability is None:
        return
    major, minor = capability
    if major not in (9, 10, 11):
        raise RuntimeError(
            f"flex_flash requires FA4 custom-mask/backward support on SM90 or SM100/SM110; "
            f"SM{major}{minor} is unsupported. Use backend=flex for the Triton kernels."
        )


@register_backend(AttentionBackendName.flex_flash)
class FlexFlashAttentionBackend(FlexAttentionBackend):
    """FlexAttention using PyTorch's experimental FlashAttention 4 integration.

    Requires a PyTorch build exposing ``BACKEND='FLASH'`` and compatible FA4/CuTe DSL
    packages. Supports FP16/BF16 on Hopper and datacenter Blackwell. SM120 is excluded
    because its FA4 kernels do not support the custom mask/block-sparse backward path.
    """

    kernel_backend = "FLASH"

    @classmethod
    def assert_supported(cls):
        """Check the PyTorch API, FA4 installation, and selected GPU."""
        FlexAttentionBackend.assert_supported()
        if FlexKernelOptions is None or "BACKEND" not in FlexKernelOptions.__annotations__:
            raise RuntimeError("flex_flash requires PyTorch with FlexAttention BACKEND='FLASH'")
        if not has_flash_attn_4():
            raise RuntimeError("flex_flash requires a compatible flash-attn-4 installation")
        _assert_flex_flash_device()

    def _mask_block_size(self, device: torch.device) -> tuple[int, int]:
        capability = resolve(device).compute_capability(device)
        if capability is not None and capability[0] in (10, 11):
            return (256, 128)
        return (128, 128)


@register_backend(AttentionBackendName.torch)
class TorchAttentionBackend(AttentionBackend):
    """
    PyTorch's built-in scaled dot-product attention (SDPA) backend.
    """

    supports_swa = True
    supports_kv_cache = True
    supports_attention_sink = True

    @classmethod
    def assert_supported(cls):
        pass

    def warmup_cache(self, max_seq_len: int, device: torch.device):
        self._get_sliding_window_mask(
            seq_len_q=max_seq_len,
            seq_len_kv=max_seq_len,
            device=device,
            window_size=self.window_size,
        )

    def forward(
        self,
        qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        kv_cache_manager: KVCacheManager | None = None,
        sink_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del local_k_slice

        if isinstance(qkv, torch.Tensor):
            raise TypeError(f"'{self.__class__.__name__}' doesn't support packed QKV")

        q, k, v = qkv

        attn_mask: torch.Tensor | None = None
        if any(
            opt is not None
            for opt in (
                cu_doc_lens,
                cu_doc_lens_q,
                cu_doc_lens_k,
                max_doc_len,
                max_doc_len_q,
                max_doc_len_k,
            )
        ):
            raise RuntimeError(
                f"'{self.__class__.__name__}' doesn't support intra-document masking"
            )

        if kv_cache_manager is not None:
            start = kv_cache_manager.current_position()
            end = start + q.shape[1]
            k, v = _update_kv_cache(k, v, kv_cache_manager)
            query_pos = torch.arange(start, end, device=q.device).unsqueeze(-1)
            key_pos = torch.arange(end, device=q.device)
            # SDPA's is_causal=True uses an upper-left mask for non-square inputs;
            # cached decoding requires the absolute query offset instead.
            attn_mask = (key_pos <= query_pos)[None, None, :, :] & (
                key_pos[None, None, None, :] >= kv_cache_manager.cache_leftpad[:, None, None, None]
            )
            if self.window_size[0] >= 0:
                attn_mask &= key_pos >= query_pos - self.window_size[0]
            if self.window_size[1] >= 0:
                attn_mask &= key_pos <= query_pos + self.window_size[1]
        elif self.window_size != (-1, -1):
            attn_mask = self._get_sliding_window_mask(
                seq_len_q=q.shape[1],
                seq_len_kv=k.shape[1],
                device=q.device,
                window_size=self.window_size,
            )

        # NOTE: PyTorch's SDPA doesn't support GQA, so we have to do this.
        n_rep = self.n_heads // self.n_kv_heads
        # Here k and v have shape (batch_size, seq_len, n_heads, head_dim).
        k = _repeat_kv(k, n_rep)
        v = _repeat_kv(v, n_rep)

        # PyTorch's SDPA expects the head dimension to come before the sequence dimension, so q
        # ends up with shape (batch_size, n_heads, seq_len, head_dim) and k and v with
        # (batch_size, n_kv_heads, seq_len, head_dim).
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if sink_bias is None:
            att = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p,
                is_causal=attn_mask is None,
                scale=self.scale,
            )
        else:
            sink_bias = self._get_local_sink_bias(sink_bias)
            assert sink_bias is not None
            if sink_bias.shape != (q.shape[1],):
                raise ValueError("sink_bias must have one scalar per query head")
            # Compute logits and normalization in at least fp32, even under autocast.
            compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            with torch.autocast(q.device.type, enabled=False):
                logits = q.to(compute_dtype) @ k.to(compute_dtype).transpose(-1, -2)
                logits = logits * (self.scale if self.scale is not None else self.head_dim**-0.5)
                if attn_mask is None:
                    attn_mask = torch.ones(
                        q.shape[-2], k.shape[-2], dtype=torch.bool, device=q.device
                    ).tril()
                logits = logits.masked_fill(~attn_mask, float("-inf"))
                # The extra logit has an implicit zero value, so discard its weight.
                sink_logits = sink_bias.to(compute_dtype).view(1, -1, 1, 1)
                sink_logits = sink_logits.expand(*logits.shape[:-1], 1)
                weights = torch.cat((logits, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
                weights = F.dropout(weights, p=self.dropout_p, training=True)
                att = (weights @ v.to(compute_dtype)).to(q.dtype)

        # att goes back to (batch_size, seq_len, n_heads, head_dim).
        att = att.transpose(1, 2)

        return att.contiguous()

    def _get_sliding_window_mask(
        self,
        seq_len_q: int,
        seq_len_kv: int,
        device: torch.device,
        window_size: tuple[int, int],
    ) -> torch.Tensor:
        key = f"seq_len_q={seq_len_q},seq_len_kv={seq_len_kv},window_size={window_size}"
        if self.cache is not None:
            if (mask := self.cache.get_for_device(key, device)) is not None:
                return mask

            attn_mask = self._build_sliding_window_mask(
                seq_len_q=seq_len_q,
                seq_len_kv=seq_len_kv,
                device=device,
                window_size=window_size,
            )
            self.cache[key] = attn_mask

            return attn_mask

        return self._build_sliding_window_mask(
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            device=device,
            window_size=window_size,
        )

    @classmethod
    def _build_sliding_window_mask(
        cls,
        seq_len_q: int,
        seq_len_kv: int,
        device: torch.device,
        window_size: tuple[int, int],
    ) -> torch.Tensor:
        causal_mask = torch.tril(torch.ones(seq_len_q, seq_len_kv, device=device, dtype=torch.bool))

        if window_size != (-1, -1):
            sliding_window_left_mask = torch.ones_like(
                causal_mask, dtype=torch.bool, device=device
            ).triu(diagonal=-window_size[0])
            sliding_window_right_mask = torch.ones_like(
                causal_mask, dtype=torch.bool, device=device
            ).tril(diagonal=window_size[1])
            sliding_window_mask = torch.logical_and(
                sliding_window_left_mask,
                sliding_window_right_mask,
            )

            attn_mask = torch.logical_and(
                causal_mask,
                sliding_window_mask,
            )
        else:
            attn_mask = causal_mask

        return attn_mask


@register_backend(AttentionBackendName.flash_2)
class FlashAttention2Backend(AttentionBackend):
    """
    SDPA from the flash-attn package.
    """

    supports_swa = True
    supports_packed_qkv = True
    supports_kv_cache = True

    @classmethod
    def assert_supported(cls):
        if not has_flash_attn_2():
            raise RuntimeError(
                f"'{cls.__name__}' is missing the flash-attn package or is not supported on "
                "this platform."
            )

    def forward(
        self,
        qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        kv_cache_manager: KVCacheManager | None = None,
        sink_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sink_bias is not None:
            self.assert_supports_attention_sink()

        del local_k_slice

        if isinstance(qkv, torch.Tensor):
            if kv_cache_manager is not None:
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support packed QKV with KV caching"
                )

            if self.window_size != (-1, -1):
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support packed QKV with sliding "
                    "window attention"
                )

            return dispatch_flash_attn_qkvpacked(
                qkv,
                cu_seqlens=cu_doc_lens,
                max_seqlen=max_doc_len,
                dropout_p=self.dropout_p,
                softmax_scale=self.scale,
                causal=True,
                window_size=self.window_size,
            )

        q, k, v = qkv

        if kv_cache_manager:
            return dispatch_flash_attn_with_kvcache(
                q,
                k=k,
                v=v,
                softmax_scale=self.scale,
                causal=True,
                window_size=self.window_size,
                k_cache=kv_cache_manager.k_cache,  # updated in-place
                v_cache=kv_cache_manager.v_cache,  # updated in-place
                cache_leftpad=kv_cache_manager.cache_leftpad,
                cache_seqlens=kv_cache_manager.cache_seqlens.expand(
                    kv_cache_manager.cache_leftpad.shape[0]
                ).contiguous(),
            )

        return dispatch_flash_attn(
            q,
            k,
            v,
            cu_seqlens=cu_doc_lens,
            cu_seqlens_q=cu_doc_lens_q,
            cu_seqlens_k=cu_doc_lens_k,
            max_seqlen=max_doc_len,
            max_seqlen_q=max_doc_len_q,
            max_seqlen_k=max_doc_len_k,
            dropout_p=self.dropout_p,
            softmax_scale=self.scale,
            causal=True,
            window_size=self.window_size,
        )


@register_backend(AttentionBackendName.flash_3)
class FlashAttention3Backend(AttentionBackend):
    """
    SDPA from the flash-attn 3 package.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        scale: float | None = None,
        dropout_p: float = 0.0,
        window_size: tuple[int, int] = (-1, -1),
        cache: BufferCache | None = None,
    ):
        if dropout_p > 0.0:
            raise RuntimeError("dropout_p > 0.0 is not supported for flash-attn 3")
        super().__init__(
            head_dim=head_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            scale=scale,
            dropout_p=dropout_p,
            window_size=window_size,
            cache=cache,
        )

    supports_swa = True
    supports_packed_qkv = True
    supports_kv_cache = True

    @classmethod
    def assert_supported(cls):
        if not has_flash_attn_3():
            raise RuntimeError(
                f"'{cls.__name__}' is missing the flash-attn 3 package or is not supported on "
                "this platform."
            )

    def forward(
        self,
        qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        kv_cache_manager: KVCacheManager | None = None,
        sink_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sink_bias is not None:
            self.assert_supports_attention_sink()

        del local_k_slice

        if isinstance(qkv, torch.Tensor):
            if kv_cache_manager is not None:
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support packed QKV with KV caching"
                )

            if self.window_size != (-1, -1):
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support packed QKV with sliding "
                    "window attention"
                )

            return dispatch_flash_attn_3_qkvpacked(
                qkv,
                cu_seqlens=cu_doc_lens,
                max_seqlen=max_doc_len,
                softmax_scale=self.scale,
                causal=True,
                window_size=self.window_size,
            )

        q, k, v = qkv

        if kv_cache_manager:
            return dispatch_flash_attn_3_with_kvcache(
                q,
                k=k,
                v=v,
                softmax_scale=self.scale,
                causal=True,
                window_size=self.window_size,
                k_cache=kv_cache_manager.k_cache,  # updated in-place
                v_cache=kv_cache_manager.v_cache,  # updated in-place
                cache_leftpad=kv_cache_manager.cache_leftpad,
                cache_seqlens=kv_cache_manager.cache_seqlens.expand(
                    kv_cache_manager.cache_leftpad.shape[0]
                ).contiguous(),
            )

        return dispatch_flash_attn_3(
            q,
            k,
            v,
            cu_seqlens=cu_doc_lens,
            cu_seqlens_q=cu_doc_lens_q,
            cu_seqlens_k=cu_doc_lens_k,
            max_seqlen=max_doc_len,
            max_seqlen_q=max_doc_len_q,
            max_seqlen_k=max_doc_len_k,
            softmax_scale=self.scale,
            causal=True,
            window_size=self.window_size,
        )


@register_backend(AttentionBackendName.flash_4)
class FlashAttention4Backend(AttentionBackend):
    """
    SDPA from flash-attn 4 (CUTE implementation).
    """

    def __init__(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        scale: float | None = None,
        dropout_p: float = 0.0,
        window_size: tuple[int, int] = (-1, -1),
        cache: BufferCache | None = None,
    ):
        if dropout_p > 0.0:
            raise RuntimeError("dropout_p > 0.0 is not supported for flash-attn 4")
        super().__init__(
            head_dim=head_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            scale=scale,
            dropout_p=dropout_p,
            window_size=window_size,
            cache=cache,
        )

    supports_swa = True
    supports_kv_cache = True

    @classmethod
    def assert_supported(cls):
        if not has_flash_attn_4():
            raise RuntimeError(
                f"'{cls.__name__}' is missing the flash-attn CUTE implementation or is not "
                "supported on this platform."
            )

    @classmethod
    def assert_supports_attention_sink(cls):
        # Sink support depends on the installed flash-attn-4 version, so this is a
        # probe, not a flag.
        from .flash_attn_api import assert_flash_attn_4_supports_attention_sink

        assert_flash_attn_4_supports_attention_sink()

    def forward(
        self,
        qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        kv_cache_manager: KVCacheManager | None = None,
        sink_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert isinstance(qkv, tuple), f"'{self.__class__.__name__}' requires unpacked QKV"
        assert local_k_slice is None, f"'{self.__class__.__name__}' doesn't support local_k_slice"

        q, k, v = qkv
        if sink_bias is not None:
            self.assert_supports_attention_sink()
        sink_bias = self._get_local_sink_bias(sink_bias)

        if kv_cache_manager is not None:
            pos = int(kv_cache_manager.cache_seqlens.item())
            T_new = k.shape[1]
            kv_cache_manager.k_cache[:, pos : pos + T_new] = k
            kv_cache_manager.v_cache[:, pos : pos + T_new] = v
            seqused_k = torch.full((q.shape[0],), pos + T_new, dtype=torch.int32, device=q.device)
            return dispatch_flash_attn_4(
                q,
                kv_cache_manager.k_cache,
                kv_cache_manager.v_cache,
                seqused_k=seqused_k,
                softmax_scale=self.scale,
                causal=True,
                window_size=self.window_size,
                sink_bias=sink_bias,
            )

        return dispatch_flash_attn_4(
            q,
            k,
            v,
            cu_seqlens=cu_doc_lens,
            cu_seqlens_q=cu_doc_lens_q,
            cu_seqlens_k=cu_doc_lens_k,
            max_seqlen=max_doc_len,
            max_seqlen_q=max_doc_len_q,
            max_seqlen_k=max_doc_len_k,
            softmax_scale=self.scale,
            causal=True,
            window_size=self.window_size,
            sink_bias=sink_bias,
        )


@register_backend(AttentionBackendName.te)
class TEAttentionBackend(AttentionBackend):
    def __init__(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        scale: float | None = None,
        dropout_p: float = 0.0,
        window_size: tuple[int, int] = (-1, -1),
        cache: BufferCache | None = None,
    ):
        super().__init__(
            head_dim=head_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            scale=scale,
            dropout_p=dropout_p,
            window_size=window_size,
            cache=cache,
        )
        if not has_te_attn():
            raise RuntimeError("TransformerEngine attention is not available")
        assert TEDotProductAttention is not None
        self.te_attn = TEDotProductAttention(
            self.n_heads,
            self.head_dim,
            num_gqa_groups=self.n_kv_heads,
            attention_dropout=self.dropout_p,
            attn_mask_type="causal",
            window_size=(self.window_size[0], 0),  # be explicit about causal mask
            qkv_format="bshd",
            softmax_scale=self.scale,
        )

    supports_swa = True

    @classmethod
    def assert_supported(cls):
        if not has_te_attn():
            raise RuntimeError(
                f"'{cls.__name__}' is missing the TransformerEngine package or is not supported "
                "on this platform."
            )

    @torch.compiler.disable(
        reason="Transformer Engine attention uses Python/pybind setup that Dynamo should not trace"
    )
    def forward(
        self,
        qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        kv_cache_manager: KVCacheManager | None = None,
        sink_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sink_bias is not None:
            self.assert_supports_attention_sink()

        del local_k_slice

        if kv_cache_manager is not None:
            raise RuntimeError(f"'{self.__class__.__name__}' doesn't support KV caching")

        if isinstance(qkv, torch.Tensor):
            raise TypeError(f"'{self.__class__.__name__}' doesn't support packed QKV")

        if any(
            opt is not None
            for opt in (
                cu_doc_lens,
                cu_doc_lens_q,
                cu_doc_lens_k,
                max_doc_len,
                max_doc_len_q,
                max_doc_len_k,
            )
        ):
            raise RuntimeError(
                f"'{self.__class__.__name__}' doesn't currently support intra-document masking"
            )

        q, k, v = qkv
        return self.te_attn(
            q,
            k,
            v,
            cu_seqlens_q=cu_doc_lens if cu_doc_lens is not None else cu_doc_lens_q,
            cu_seqlens_kv=cu_doc_lens if cu_doc_lens is not None else cu_doc_lens_k,
            max_seqlen_q=max_doc_len if max_doc_len is not None else max_doc_len_q,
            max_seqlen_kv=max_doc_len if max_doc_len is not None else max_doc_len_k,
        )


@register_backend(AttentionBackendName.flash_npu)
class FlashAttentionNPUBackend(AttentionBackend):
    """Ascend FlashAttention v2 with device-side document boundaries and native windows."""

    supports_swa = True

    @staticmethod
    def _api() -> ModuleType:
        # Import only after the training rank has selected its device. Each
        # extension queries the current NPU on import and can be built separately.
        import flash_attn_npu

        return flash_attn_npu

    @classmethod
    def assert_supported(cls):
        if not resolve("npu").is_available():
            raise RuntimeError(f"{cls.__name__} requires an Ascend NPU")
        try:
            cls._api()
        except (ImportError, OSError) as err:
            raise RuntimeError(
                f"{cls.__name__} needs a compatible flash-attn-npu build: {err}"
            ) from err

    def forward(
        self,
        qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        kv_cache_manager: KVCacheManager | None = None,
        sink_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(qkv, torch.Tensor):
            raise TypeError("flash_npu requires separate Q, K and V tensors")
        if kv_cache_manager is not None:
            self.assert_supports_kv_cache()
        if sink_bias is not None:
            self.assert_supports_attention_sink()
        if any(
            arg is not None
            for arg in (cu_doc_lens_q, cu_doc_lens_k, max_doc_len_q, max_doc_len_k, local_k_slice)
        ):
            raise RuntimeError("flash_npu requires shared Q/K document boundaries")
        if (cu_doc_lens is None) != (max_doc_len is None):
            raise ValueError("flash_npu requires cu_doc_lens and max_doc_len together")

        q, k, v = qkv
        fa = self._api()
        options = {"causal": True, "window_size": self.window_size, "softmax_scale": self.scale}
        if self.dropout_p:
            options["dropout_p"] = self.dropout_p
        if cu_doc_lens is None:
            return fa.flash_attn_func(q, k, v, **options)
        return fa.flash_attn_varlen_func(
            q.flatten(0, 1),
            k.flatten(0, 1),
            v.flatten(0, 1),
            cu_doc_lens,
            # Dynamo rejects duplicate inputs to autograd.Function.apply. A view
            # gives K a distinct tensor without copying the shared boundaries.
            cu_doc_lens.view_as(cu_doc_lens),
            max_doc_len,
            max_doc_len,
            **options,
        ).reshape_as(q)


@register_backend(AttentionBackendName.flash_npu_3)
class FlashAttentionNPU3Backend(FlashAttentionNPUBackend):
    """Ascend FlashAttention v3 uses the v2 training API without a dropout argument."""

    def __init__(self, *, dropout_p: float = 0.0, **kwargs):
        if dropout_p != 0.0:
            raise ValueError("flash_npu_3 requires zero attention dropout")
        super().__init__(**kwargs)

    @staticmethod
    def _api() -> ModuleType:
        import flash_attn_npu_3

        return flash_attn_npu_3


def _torch_npu():
    """The ``torch_npu`` package, which is where the fused attention operator lives.

    ``torch.npu`` carries the device management API but not the operators, and the
    package has to be imported for either to exist.
    """
    import torch_npu

    return torch_npu


def causal_attention_mask(
    seq_len_q: int,
    seq_len_kv: int,
    device: torch.device,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    """The mask Ascend fused attention takes: ``True`` where a key is excluded.

    This is the inverse of the PyTorch SDPA convention, which is why it is built here
    rather than reusing a mask from the portable backend.

    :param seq_len_q: Query positions.
    :param seq_len_kv: Key positions.
    :param device: Where to build the mask.
    :param window_size: ``(left, right)`` reach of a sliding window, inclusive, or
        ``(-1, -1)`` for plain causal attention.
    """
    query = torch.arange(seq_len_q, device=device)[:, None]
    key = torch.arange(seq_len_kv, device=device)[None, :]
    excluded = key > query
    if window_size[0] >= 0:
        excluded = excluded | (query - key > window_size[0])
    if window_size[1] >= 0:
        excluded = excluded | (key - query > window_size[1])
    return excluded


# FIXME: should this really be hardcoded or dynamic?
_NPU_WINDOW_BLOCK = 128


@torch.compiler.assume_constant_result
def _prefers_blocked_window(device: torch.device) -> bool:
    # Dynamo guards the input device but cannot trace the runtime device query.
    return resolve(device).device_name(device) in ("Ascend910B3", "Ascend910_9382")


@torch.compiler.assume_constant_result
def _has_fused_sink() -> bool:
    # Older torch-npu versions expose the same operator without sink gradients.
    for name in ("npu_fusion_attention", "npu_fusion_attention_grad"):
        op = getattr(torch.ops.npu, name, None)
        if op is None:
            return False
        schema = op.default._schema  # noqa: SLF001 (dispatcher argument names)
        if not any(arg.name == "sink" for arg in schema.arguments):
            return False
    return True


def _window_block_mask(batch_size: int, blocks: int, device: torch.device) -> torch.Tensor:
    """Keep a 128-token causal window inside each overlapped key block."""
    width = _NPU_WINDOW_BLOCK
    query = width + torch.arange(width, device=device)[:, None]
    key = torch.arange(2 * width, device=device)[None, :]
    excluded = (key > query) | (query - key >= width)
    excluded = excluded.expand(batch_size, blocks, width, 2 * width).contiguous()
    # Each sequence starts with a padding block instead of an earlier key block.
    excluded[:, 0, :, :width] = True
    return excluded.reshape(-1, 1, width, 2 * width)


def _overlap_window_blocks(tensor: torch.Tensor) -> torch.Tensor:
    blocks = tensor.unflatten(1, (-1, _NPU_WINDOW_BLOCK))
    previous = torch.cat((torch.zeros_like(blocks[:, :1]), blocks[:, :-1]), dim=1)
    # Autograd accumulates gradients from a block's use as current and previous keys.
    return torch.cat((previous, blocks), dim=2).flatten(0, 1)


@dataclass(frozen=True, eq=False)
class NPUPackedDocuments:
    """Host endpoints without a leading zero, read only by the uncompiled Ascend call.

    Keep the variable-length Python list inside an object so Dynamo does not specialize the
    enclosing transformer block on the number of documents in each batch.
    """

    ends: list[int]


@register_backend(AttentionBackendName.npu_fusion)
class NPUFusionAttentionBackend(AttentionBackend):
    """Ascend fused attention, through ``torch_npu.npu_fusion_attention``.

    The mask is what makes this attention causal. It is the mask the portable backend
    builds, inverted: Ascend marks the keys to exclude, PyTorch marks the ones to keep.
    It is built once per shape and window and then cached.

    Fixed-length sliding-window attention uses ``sparse_mode=4`` with a compressed
    2048x2048 causal mask and the window as token bounds. At the measured BF16 shape
    (2048 tokens, head width 128), BSND avoids layout copies and the same compressed
    mask also speeds up full causal attention when the left bound covers the sequence.
    On the 910B3 and 910C, the tested 128-token causal window trains faster when
    each 128-query block attends over just its current and preceding key blocks.
    The other sparse modes (2/3, and 4 on the variable-length kernel) returned unmasked
    attention or errored on torch_npu 2.14 / CANN 9.2. Packed attention and other
    full-attention shapes use an explicit mask with mode 0.

    Document packing uses the kernel's variable-length layout, which takes the cumulative
    document lengths as Python lists. The kernel applies the mask inside each document, so
    one mask of the longest document serves the whole packed batch, and the backward pass
    requires exactly that shape rather than one of the packed length. Packing documents is
    the common case in this workspace, and the portable backend refuses it, which is why
    this backend exists rather than being a throughput tweak.

    Fixed-length BF16 training can pass one FP32 sink logit per query head to recent
    torch-npu builds. KV caching, other sink shapes and older builds use the portable
    implementation. With packed documents and learned sinks it runs once per document.
    """

    supports_swa = True
    supports_kv_cache = True
    supports_attention_sink = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._portable = TorchAttentionBackend(**kwargs)
        # During graph capture, attention's auxiliary stream must rejoin the capture stream.
        self.sync_streams = False

    @classmethod
    def assert_supported(cls):
        if not resolve("npu").is_available():
            raise RuntimeError("NPUFusionAttentionBackend requires an Ascend NPU")
        if getattr(_torch_npu(), "npu_fusion_attention", None) is None:
            raise RuntimeError(
                "NPUFusionAttentionBackend requires a torch_npu build with npu_fusion_attention"
            )

    # Build masks on demand: the configured sequence length doesn't tell us the longest
    # document in a batch or whether the kernel will use a compressed window mask.
    def _mask(self, seq_len_q: int, seq_len_kv: int, device: torch.device) -> torch.Tensor:
        key = f"q={seq_len_q},kv={seq_len_kv},window={self.window_size}"
        if self.cache is not None:
            cached = self.cache.get_for_device(key, device)
            if cached is not None:
                return cached
        mask = causal_attention_mask(seq_len_q, seq_len_kv, device, self.window_size)
        if self.cache is not None:
            self.cache[key] = mask
        return mask

    def _compressed_causal_mask(self, device: torch.device) -> torch.Tensor:
        """The fixed 2048x2048 upper-triangular mask ``sparse_mode=4`` expects.

        Mode 4 reads this compressed causal mask and derives the sliding window from the
        token bounds, so the mask itself carries no window. It is the same for every shape
        and window, so it is cached once per device.
        """
        key = "compressed_causal_2048"
        if self.cache is not None:
            cached = self.cache.get_for_device(key, device)
            if cached is not None:
                return cached
        mask = torch.ones(2048, 2048, dtype=torch.bool, device=device).triu_(1)
        if self.cache is not None:
            self.cache[key] = mask
        return mask

    def _blocked_window_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        sink_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, seq_len, heads, head_dim = q.shape
        width = _NPU_WINDOW_BLOCK
        key = f"ascend_window_blocks_128:n={batch}:s={seq_len}"
        mask = self.cache.get_for_device(key, q.device) if self.cache is not None else None
        if mask is None:
            mask = _window_block_mask(batch, seq_len // width, q.device)
            if self.cache is not None:
                self.cache[key] = mask
        output = _torch_npu().npu_fusion_attention(
            q.reshape(-1, width, heads, head_dim),
            _overlap_window_blocks(k),
            _overlap_window_blocks(v),
            heads,
            "BSND",
            sync=self.sync_streams,
            scale=scale,
            atten_mask=mask,
            sparse_mode=0,
            **({"sink": sink_bias.float()} if sink_bias is not None else {}),
        )[0]
        return output.reshape_as(q).contiguous()

    @staticmethod
    def _document_ends(
        cu_doc_lens: torch.Tensor, packed_documents: NPUPackedDocuments | None
    ) -> list[int]:
        if packed_documents is not None:
            return packed_documents.ends
        ends = cu_doc_lens.tolist()
        # torch_npu takes cumulative lengths without the leading zero.
        return ends[1:] if ends and ends[0] == 0 else ends

    def _packed_sink_attention(
        self,
        qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        lengths: list[int],
        sink_bias: torch.Tensor,
    ) -> torch.Tensor:
        q, _, _ = qkv
        q_docs, k_docs, v_docs = (
            tensor.reshape(1, -1, *tensor.shape[-2:]).split(lengths, dim=1) for tensor in qkv
        )
        return torch.cat(
            [
                self._portable(doc, sink_bias=sink_bias)
                for doc in zip(q_docs, k_docs, v_docs, strict=True)
            ],
            dim=1,
        ).reshape(q.shape)

    @torch.compiler.disable(reason="Document endpoints vary across batches and are Python lists")
    def _packed_attention(
        self,
        qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor,
        packed_documents: NPUPackedDocuments | None,
        max_doc_len: int | None,
        sink_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        ends = self._document_ends(cu_doc_lens, packed_documents)
        if sink_bias is not None:
            lengths = [end - start for start, end in pairwise([0, *ends])]
            return self._packed_sink_attention(qkv, lengths, sink_bias)

        # The backward pass expects a mask for the longest document, not the packed batch.
        if max_doc_len is None:
            max_doc_len = max(end - start for start, end in pairwise([0, *ends]))
        q, k, v = qkv
        output = _torch_npu().npu_fusion_attention(
            q.flatten(0, -3),
            k.flatten(0, -3),
            v.flatten(0, -3),
            self.n_heads,
            "TND",
            scale=self.scale if self.scale is not None else self.head_dim**-0.5,
            keep_prob=1.0 - self.dropout_p,
            atten_mask=self._mask(max_doc_len, max_doc_len, q.device),
            sparse_mode=0,
            actual_seq_qlen=ends,
            actual_seq_kvlen=ends,
        )[0]
        return output.reshape(q.shape)

    def forward(
        self,
        qkv: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cu_doc_lens: torch.Tensor | None = None,
        cu_doc_lens_q: torch.Tensor | None = None,
        cu_doc_lens_k: torch.Tensor | None = None,
        max_doc_len: int | None = None,
        max_doc_len_q: int | None = None,
        max_doc_len_k: int | None = None,
        local_k_slice: slice | None = None,
        kv_cache_manager: KVCacheManager | None = None,
        sink_bias: torch.Tensor | None = None,
        packed_documents: NPUPackedDocuments | None = None,
    ) -> torch.Tensor:
        if cu_doc_lens_q is not None or cu_doc_lens_k is not None:
            raise RuntimeError(
                f"'{self.__class__.__name__}' requires shared Q/K document boundaries"
            )
        if cu_doc_lens is not None and kv_cache_manager is not None:
            raise RuntimeError("Document packing is not supported with KV caching")
        if (
            cu_doc_lens is not None
            and isinstance(qkv, tuple)
            and (sink_bias is not None or qkv[0].device.type == "npu")
        ):
            return self._packed_attention(
                qkv, cu_doc_lens, packed_documents, max_doc_len, sink_bias
            )

        # The preferred backend can be selected before moving the model to the NPU.
        if (
            isinstance(qkv, torch.Tensor)
            or qkv[0].device.type != "npu"
            or kv_cache_manager is not None
        ):
            return self._portable(
                qkv,
                cu_doc_lens=cu_doc_lens,
                cu_doc_lens_q=cu_doc_lens_q,
                cu_doc_lens_k=cu_doc_lens_k,
                max_doc_len=max_doc_len,
                max_doc_len_q=max_doc_len_q,
                max_doc_len_k=max_doc_len_k,
                local_k_slice=local_k_slice,
                kv_cache_manager=kv_cache_manager,
                sink_bias=sink_bias,
            )

        q, k, v = qkv
        if sink_bias is not None and sink_bias.shape != (self.n_heads,):
            raise ValueError("sink_bias must have one scalar per query head")
        fused = _torch_npu().npu_fusion_attention
        scale = self.scale if self.scale is not None else self.head_dim**-0.5
        keep_prob = 1.0 - self.dropout_p

        seq_q, seq_kv = q.shape[1], k.shape[1]
        left, right = self.window_size
        # BSND skips the BNSD layout copies at the fixed 2048 length. Measured byte-identical
        # to BNSD and ~22% faster at head width 64 and 128. The native-sink and blocked-window
        # fast paths additionally require the documented head width 128.
        bsnd = (
            seq_q == seq_kv == 2048
            and self.head_dim in (64, 128)
            and q.dtype == torch.bfloat16
            and right <= 0
        )
        use_bsnd = bsnd and self.head_dim == 128
        if sink_bias is not None and not (
            use_bsnd
            and self.dropout_p == 0
            and self.window_size in ((-1, -1), (_NPU_WINDOW_BLOCK - 1, 0))
            and _has_fused_sink()
        ):
            return self._portable(qkv, sink_bias=sink_bias, local_k_slice=local_k_slice)
        if (
            use_bsnd
            and self.window_size == (_NPU_WINDOW_BLOCK - 1, 0)
            and self.dropout_p == 0.0
            and self.n_heads == 16
            and k.shape[2] == 2
            and _prefers_blocked_window(q.device)
        ):
            return self._blocked_window_attention(q, k, v, scale, sink_bias)
        if (left >= 0 or bsnd) and right <= 0 and max(seq_q, seq_kv) <= 2048:
            # The compressed mask describes causality only. For full attention the
            # left bound must include every earlier key; for a window it stays as set.
            mask = self._compressed_causal_mask(q.device)
            sparse_args = {
                "sparse_mode": 4,
                "pre_tockens": left if left >= 0 else seq_kv - 1,
                "next_tockens": 0,
            }
        else:
            mask = self._mask(seq_q, seq_kv, q.device)
            sparse_args = {"sparse_mode": 0}

        layout = "BSND" if bsnd else "BNSD"
        if not bsnd:
            q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        output = fused(
            q,
            k,
            v,
            self.n_heads,
            layout,
            scale=scale,
            keep_prob=keep_prob,
            atten_mask=mask,
            sync=self.sync_streams,
            **sparse_args,
            **({"sink": sink_bias.float()} if sink_bias is not None else {}),
        )[0]
        if not bsnd:
            output = output.transpose(1, 2)
        return output.contiguous()


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        torch.unsqueeze(x, dim=3)
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )
