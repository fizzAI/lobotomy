from abc import abstractmethod
from functools import lru_cache, partial
from inspect import signature
from types import FunctionType
from typing import Optional, Tuple, Type, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from packaging.version import Version
from torch.distributed import DeviceMesh

from lobotomy.config import StrEnum
from lobotomy.modeling.distributed.parallel.context_parallel import (
    all_to_all_cp2hp,
    all_to_all_single_cp2hp,
    all_to_all_single_cp2hp_qkvpacked,
    all_to_all_single_hp2cp,
)
from lobotomy.modeling.nn.attention.kv_cache import KVCacheManager
from lobotomy.modeling.nn.buffer_cache import BufferCache

from .flash_attn_api import (
    dispatch_flash_attn,
    dispatch_flash_attn_3,
    dispatch_flash_attn_3_qkvpacked,
    dispatch_flash_attn_3_with_kvcache,
    dispatch_flash_attn_4,
    dispatch_flash_attn_qkvpacked,
    dispatch_flash_attn_with_kvcache,
    dispatch_ring_flash_attn,
    dispatch_ring_flash_attn_qkvpacked,
    has_flash_attn_2,
    has_flash_attn_3,
    has_flash_attn_4,
    has_ring_flash_attn,
)
from .ring import (
    RingAttentionLoadBalancerType,
    RingContextParallelStyle,
    UlyssesContextParallelStyle,
)
from .te_attn_api import TEDotProductAttention, has_te_attn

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
    To use this with context-parallelism, `ring-flash-attn <https://github.com/zhuzilin/ring-flash-attention>`_
    is also required. ➡️ :class:`FlashAttention2Backend`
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

    def get_class(self) -> Type["AttentionBackend"]:
        if self == self.torch:
            return TorchAttentionBackend
        elif self == self.flex:
            return FlexAttentionBackend
        elif self == self.flex_flash:
            return FlexFlashAttentionBackend
        elif self in self.flash_2:
            return FlashAttention2Backend
        elif self == self.flash_3:
            return FlashAttention3Backend
        elif self == self.flash_4:
            return FlashAttention4Backend
        elif self == self.te:
            return TEAttentionBackend
        else:
            raise NotImplementedError(self)

    def build(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        scale: Optional[float] = None,
        dropout_p: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        cache: Optional[BufferCache] = None,
    ) -> "AttentionBackend":
        return self.get_class()(
            head_dim=head_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            scale=scale,
            dropout_p=dropout_p,
            window_size=window_size,
            cache=(cache.with_namespace(f"attn_backend={self}") if cache else None),
        )

    def assert_supported(self):
        self.get_class().assert_supported()

    def assert_supports_swa(self):
        self.get_class().assert_supports_swa()

    def assert_supports_ring_cp(self):
        self.get_class().assert_supports_ring_cp()

    def assert_supports_ulysses_cp(self):
        self.get_class().assert_supports_ulysses_cp()

    def assert_supports_packed_qkv(self):
        self.get_class().assert_supports_packed_qkv()

    def assert_supports_kv_cache(self):
        self.get_class().assert_supports_kv_cache()

    def assert_supports_attention_sink(self):
        """Validate support for learned attention sink biases."""
        self.get_class().assert_supports_attention_sink()


class AttentionBackend(nn.Module):
    """
    Encapsulates a backend for the scaled dot-product attention (SDPA) operation.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        scale: Optional[float] = None,
        dropout_p: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        cache: Optional[BufferCache] = None,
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
        self.cp_pg: Optional[dist.ProcessGroup] = None
        self.cp_enabled = False
        self.head_stride: int = 1

    @classmethod
    @abstractmethod
    def assert_supported(cls):
        """
        Validates that this backend is supported on the current system.
        Raises an error if not supported.
        """
        pass

    @classmethod
    @abstractmethod
    def assert_supports_swa(cls):
        """
        Validates that this backend supports sliding window attention (SWA).
        Raises an error if not supported.
        """
        pass

    @classmethod
    @abstractmethod
    def assert_supports_ring_cp(cls):
        """
        Validates that this backend supports ring context parallelism.
        Raises an error if not supported.
        """
        pass

    @classmethod
    @abstractmethod
    def assert_supports_ulysses_cp(cls):
        """
        Validates that this backend supports ulysses context parallelism.
        Raises an error if not supported.
        """
        pass

    @classmethod
    @abstractmethod
    def assert_supports_packed_qkv(cls):
        """
        Validates that this backend supports taking QKV as a single packed tensor.
        Raises an error if not supported.
        """
        pass

    @classmethod
    @abstractmethod
    def assert_supports_kv_cache(cls):
        """
        Validates that this backend supports KV caching.
        Raises an error if not supported.
        """
        pass

    def warmup_cache(self, max_seq_len: int, device: torch.device):
        """
        Warmup the buffer cache.
        """
        del max_seq_len, device

    @classmethod
    def assert_supports_attention_sink(cls):
        """Validate support for learned attention sink biases."""
        raise RuntimeError(f"'{cls.__name__}' doesn't support learned attention sink biases")

    def _get_local_sink_bias(self, sink_bias: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if sink_bias is not None and self.cp_enabled and self.uly is not None:
            assert self.cp_pg is not None
            # Ulysses scatters heads in rank order; select the corresponding sink biases.
            sink_bias = sink_bias.chunk(dist.get_world_size(self.cp_pg))[
                dist.get_rank(self.cp_pg)
            ].contiguous()
        return sink_bias

    @abstractmethod
    def forward(
        self,
        qkv: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        cu_doc_lens: Optional[torch.Tensor] = None,
        cu_doc_lens_q: Optional[torch.Tensor] = None,
        cu_doc_lens_k: Optional[torch.Tensor] = None,
        max_doc_len: Optional[int] = None,
        max_doc_len_q: Optional[int] = None,
        max_doc_len_k: Optional[int] = None,
        local_k_slice: Optional[slice] = None,
        kv_cache_manager: Optional[KVCacheManager] = None,
        sink_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run the attention operation.

        :param sink_bias: An optional learned softmax sink logit for each query head.
            The sink contributes to the denominator but has an implicit zero value.
        """
        raise NotImplementedError

    def apply_cp(
        self,
        cp_mesh: DeviceMesh,
        ring: Optional[RingContextParallelStyle] = None,
        uly: Optional[UlyssesContextParallelStyle] = None,
    ):
        """
        Apply context parallelism if supported by the backend.
        """
        if ring is not None:
            self.assert_supports_ring_cp()
        elif uly is not None:
            self.assert_supports_ulysses_cp()
        else:
            raise ValueError("One of ring or uly must be specified")

        self.cp_pg = cp_mesh.get_group()
        self.ring = ring
        self.uly = uly
        self.cp_enabled = True


@lru_cache(maxsize=16)
def _use_small_flex_mask_blocks(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and Version(torch.__version__.split("+")[0]) >= Version("2.14")
        and torch.cuda.get_device_capability(device)[0] == 12
    )


@torch.compiler.disable()
@lru_cache(maxsize=32)
def _get_flex_block_mask(
    seq_len: int,
    window_size: tuple[int, int],
    device: torch.device,
    block_size: tuple[int, int] = (128, 128),
):
    """Share static sparse masks across layers with the same length and window."""
    assert create_block_mask is not None

    def mask(b, h, q, k):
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

    def mask(b, h, q, k):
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


@torch.compiler.disable()
def _dispatch_flex_attention(*args, cached: bool, program_signature: tuple):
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
    def mask_score(score, b, h, query, key):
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


class FlexAttentionBackend(AttentionBackend):
    """Compiled FlexAttention with causal/document masks, optional windows, and sinks.

    Uses block-sparse masks and differentiable log-sum-exp normalization for sinks.
    The compiled kernel is used even when the enclosing model is not compiled.
    Packed documents use shared cumulative Q/K boundaries. Cached decoding uses a
    tensor-offset mask over fixed KV storage. Attention dropout
    and context parallelism are not supported.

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

    @classmethod
    def assert_supported(cls):
        """Require FlexAttention with differentiable log-sum-exp support."""
        if flex_attention is None or Version(torch.__version__.split("+")[0]) < Version("2.7"):
            raise RuntimeError("FlexAttentionBackend requires PyTorch >= 2.7")

    @classmethod
    def assert_supports_swa(cls):
        """Sliding-window attention is represented by a sparse block mask."""

    @classmethod
    def assert_supports_attention_sink(cls):
        """Sinks use the kernel's differentiable log-sum-exp output."""

    @classmethod
    def assert_supports_ring_cp(cls):
        """Ring context parallelism is not implemented."""
        raise RuntimeError("FlexAttentionBackend does not support ring context parallelism")

    @classmethod
    def assert_supports_ulysses_cp(cls):
        """Ulysses context parallelism is not implemented."""
        raise RuntimeError("FlexAttentionBackend does not support Ulysses context parallelism")

    @classmethod
    def assert_supports_packed_qkv(cls):
        """Only separate Q/K/V inputs are accepted."""
        raise RuntimeError("FlexAttentionBackend does not support packed QKV")

    @classmethod
    def assert_supports_kv_cache(cls):
        """Cached decoding uses the native FlexAttention inference kernel."""

    def warmup_cache(self, max_seq_len: int, device: torch.device):
        """Build and cache the static causal/window mask before training."""
        _get_flex_block_mask(max_seq_len, self.window_size, device, self._mask_block_size(device))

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
        if not isinstance(qkv, tuple):
            raise TypeError("FlexAttentionBackend requires unpacked QKV")
        if local_k_slice is not None or self.cp_enabled:
            raise RuntimeError("FlexAttentionBackend does not support context parallelism")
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
            mask = _get_flex_block_mask(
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
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(device)
        if major not in (9, 10, 11):
            raise RuntimeError(
                f"flex_flash requires FA4 custom-mask/backward support on SM90 or SM100/SM110; "
                f"SM{major}{minor} is unsupported. Use backend=flex for the Triton kernels."
            )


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
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] in (10, 11):
            return (256, 128)
        return (128, 128)


class TorchAttentionBackend(AttentionBackend):
    """
    PyTorch's built-in scaled dot-product attention (SDPA) backend.
    """

    @classmethod
    def assert_supported(cls):
        pass

    @classmethod
    def assert_supports_swa(cls):
        pass

    @classmethod
    def assert_supports_attention_sink(cls):
        """Validate support for learned attention sink biases."""
        pass

    @classmethod
    def assert_supports_ring_cp(cls):
        raise RuntimeError(f"'{cls.__name__}' doesn't support ring context parallelism")

    @classmethod
    def assert_supports_ulysses_cp(cls):
        pass

    @classmethod
    def assert_supports_packed_qkv(cls):
        raise RuntimeError(f"'{cls.__name__}' doesn't support packed QKV")

    @classmethod
    def assert_supports_kv_cache(cls):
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
        qkv: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        cu_doc_lens: Optional[torch.Tensor] = None,
        cu_doc_lens_q: Optional[torch.Tensor] = None,
        cu_doc_lens_k: Optional[torch.Tensor] = None,
        max_doc_len: Optional[int] = None,
        max_doc_len_q: Optional[int] = None,
        max_doc_len_k: Optional[int] = None,
        local_k_slice: Optional[slice] = None,
        kv_cache_manager: Optional[KVCacheManager] = None,
        sink_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del local_k_slice

        if isinstance(qkv, torch.Tensor):
            raise RuntimeError(f"'{self.__class__.__name__}' doesn't support packed QKV")

        q, k, v = qkv

        attn_mask: Optional[torch.Tensor] = None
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

        if self.cp_enabled and self.uly is not None:
            assert self.cp_pg is not None
            # Transform from context-parallel to head-parallel partitioning
            # [B, T/CP, H, D] -> [B, T, H/CP, D]
            q = all_to_all_single_cp2hp(q, self.cp_pg)
            k, v = all_to_all_cp2hp([k, v], self.cp_pg)

        if kv_cache_manager is not None:
            if self.cp_enabled:
                raise RuntimeError("Torch KV caching does not support context parallelism")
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
        # shape: (batch_size, seq_len, n_heads, head_dim)
        k = _repeat_kv(k, n_rep)
        v = _repeat_kv(v, n_rep)

        # PyTorch's SDPA expects the head dimension to come before the sequence dimension.
        # shape: (batch_size, n_heads, seq_len, head_dim),
        #        (batch_size, n_kv_heads, seq_len, head_dim),
        #        (batch_size, n_kv_heads, seq_len, head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # shape: (batch_size, n_heads, seq_len, head_dim)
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

        # shape: (batch_size, seq_len, n_heads, head_dim)
        att = att.transpose(1, 2)

        if self.cp_enabled and self.uly is not None:
            assert self.cp_pg is not None
            # Transform back from head-parallel to context-parallel partitioning
            # [B, T, H/CP, D] -> [B, T/CP, H, D]
            att = all_to_all_single_hp2cp(att, self.cp_pg)

        return att.contiguous()

    def _get_sliding_window_mask(
        self,
        seq_len_q: int,
        seq_len_kv: int,
        device: torch.device,
        window_size: Tuple[int, int],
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
        window_size: Tuple[int, int],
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


class FlashAttention2Backend(AttentionBackend):
    """
    SDPA from the flash-attn package. Additionally, ring-flash-attn is required for context parallelism.
    """

    @classmethod
    def assert_supported(cls):
        if not has_flash_attn_2():
            raise RuntimeError(
                f"'{cls.__name__}' is missing the flash-attn package or is not supported on this platform."
            )

    @classmethod
    def assert_supports_swa(cls):
        pass

    @classmethod
    def assert_supports_ring_cp(cls):
        if not has_ring_flash_attn():
            raise RuntimeError(
                f"'{cls.__name__}' requires the ring-flash-attn package for context parallelism."
            )

    @classmethod
    def assert_supports_ulysses_cp(cls):
        pass

    @classmethod
    def assert_supports_packed_qkv(cls):
        pass

    @classmethod
    def assert_supports_kv_cache(cls):
        pass

    def forward(
        self,
        qkv: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        cu_doc_lens: Optional[torch.Tensor] = None,
        cu_doc_lens_q: Optional[torch.Tensor] = None,
        cu_doc_lens_k: Optional[torch.Tensor] = None,
        max_doc_len: Optional[int] = None,
        max_doc_len_q: Optional[int] = None,
        max_doc_len_k: Optional[int] = None,
        local_k_slice: Optional[slice] = None,
        kv_cache_manager: Optional[KVCacheManager] = None,
        sink_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if sink_bias is not None:
            self.assert_supports_attention_sink()

        if isinstance(qkv, torch.Tensor):
            if kv_cache_manager is not None:
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support packed QKV with KV caching"
                )

            if self.window_size != (-1, -1):
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support packed QKV with sliding window attention"
                )

            if self.cp_enabled:
                assert self.cp_pg is not None
                if self.ring is not None:
                    return dispatch_ring_flash_attn_qkvpacked(
                        qkv,
                        group=self.cp_pg,
                        strategy=self.ring.load_balancer,
                        cu_seqlens=cu_doc_lens,
                        max_seqlen=max_doc_len,
                        dropout_p=self.dropout_p,
                        softmax_scale=self.scale,
                        causal=True,
                        window_size=self.window_size,
                    )
                elif self.uly is not None:
                    # Transform packed qkv from context-parallel to head-parallel partitioning
                    # [B, T/CP, 3, H, D] -> [B, T, 3, H/CP, D]
                    qkv = all_to_all_single_cp2hp_qkvpacked(qkv, self.cp_pg)
                    B, T, _, H_local, D = qkv.shape

                    # NOTE: cu_doc_lens and max_doc_len are assumed to describe the FULL sequence
                    # (same on all CP ranks), so we use them directly after gathering the full sequence.

                    # Run attention with full sequence, partitioned heads
                    out = dispatch_flash_attn_qkvpacked(
                        qkv,
                        cu_seqlens=cu_doc_lens,
                        max_seqlen=max_doc_len,
                        dropout_p=self.dropout_p,
                        softmax_scale=self.scale,
                        causal=True,
                        window_size=self.window_size,
                    )

                    # Transform back from head-parallel to context-parallel partitioning
                    # [B, T, H/CP, D] -> [B, T/CP, H, D]
                    return all_to_all_single_hp2cp(out.view(B, T, H_local, D), self.cp_pg)
                else:
                    raise RuntimeError("One of ring or uly must be specified")
            else:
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
            if self.cp_enabled:
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support KV caching with context parallelism"
                )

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

        if self.cp_enabled:
            assert self.cp_pg is not None
            if self.ring is not None:
                return dispatch_ring_flash_attn(
                    q,
                    k,
                    v,
                    group=self.cp_pg,
                    strategy=self.ring.load_balancer,
                    cu_seqlens=cu_doc_lens,
                    cu_seqlens_q=cu_doc_lens_q,
                    cu_seqlens_k=cu_doc_lens_k,
                    max_seqlen=max_doc_len,
                    max_seqlen_q=max_doc_len_q,
                    max_seqlen_k=max_doc_len_k,
                    heads_k_stride=self.ring.head_stride,
                    local_k_slice=local_k_slice,
                    dropout_p=self.dropout_p,
                    causal=True,
                    softmax_scale=self.scale,
                    window_size=self.window_size,
                )
            elif self.uly is not None:
                # Transform from context-parallel to head-parallel partitioning
                # [B, T/CP, H, D] -> [B, T, H/CP, D]
                q = all_to_all_single_cp2hp(q, self.cp_pg)
                k, v = all_to_all_cp2hp([k, v], self.cp_pg)
                B, T, H_local, D = q.shape

                # NOTE: cu_doc_lens and max_doc_len are assumed to describe the FULL sequence
                # (same on all CP ranks), so we use them directly after gathering the full sequence.
                # This is the default state of cu_doc_lens and max_doc_len before a load balancer is applied.

                # Run attention with full sequence, partitioned heads
                out = dispatch_flash_attn(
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
                    causal=True,
                    softmax_scale=self.scale,
                    window_size=self.window_size,
                )

                # Transform back from head-parallel to context-parallel partitioning
                # [B, T, H/CP, D] -> [B, T/CP, H, D]
                return all_to_all_single_hp2cp(out.view(B, T, H_local, D), self.cp_pg)
            else:
                raise RuntimeError("One of ring or uly must be specified")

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


class FlashAttention3Backend(AttentionBackend):
    """
    SDPA from the flash-attn 3 package. Does not currently support context parallelism.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        scale: Optional[float] = None,
        dropout_p: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        cache: Optional[BufferCache] = None,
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

    @classmethod
    def assert_supported(cls):
        if not has_flash_attn_3():
            raise RuntimeError(
                f"'{cls.__name__}' is missing the flash-attn 3 package or is not supported on this platform."
            )

    @classmethod
    def assert_supports_swa(cls):
        pass

    @classmethod
    def assert_supports_ring_cp(cls):
        raise RuntimeError(f"'{cls.__name__}' doesn't support ring context parallelism")

    @classmethod
    def assert_supports_ulysses_cp(cls):
        pass

    @classmethod
    def assert_supports_packed_qkv(cls):
        pass

    @classmethod
    def assert_supports_kv_cache(cls):
        pass

    def forward(
        self,
        qkv: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        cu_doc_lens: Optional[torch.Tensor] = None,
        cu_doc_lens_q: Optional[torch.Tensor] = None,
        cu_doc_lens_k: Optional[torch.Tensor] = None,
        max_doc_len: Optional[int] = None,
        max_doc_len_q: Optional[int] = None,
        max_doc_len_k: Optional[int] = None,
        local_k_slice: Optional[slice] = None,
        kv_cache_manager: Optional[KVCacheManager] = None,
        sink_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if sink_bias is not None:
            self.assert_supports_attention_sink()

        if isinstance(qkv, torch.Tensor):
            if kv_cache_manager is not None:
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support packed QKV with KV caching"
                )

            if self.window_size != (-1, -1):
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support packed QKV with sliding window attention"
                )

            if self.cp_enabled:
                assert self.cp_pg is not None
                if self.ring is not None:
                    raise RuntimeError(
                        f"'{self.__class__.__name__}' doesn't support ring context parallelism"
                    )
                elif self.uly is not None:
                    # Transform packed qkv from context-parallel to head-parallel partitioning
                    # [B, T/CP, 3, H, D] -> [B, T, 3, H/CP, D]
                    qkv = all_to_all_single_cp2hp_qkvpacked(qkv, self.cp_pg)
                    B, T, _, H_local, D = qkv.shape

                    # NOTE: cu_doc_lens and max_doc_len are assumed to describe the FULL sequence
                    # (same on all CP ranks), so we use them directly after gathering the full sequence.

                    # Run attention with full sequence, partitioned heads
                    out = dispatch_flash_attn_3_qkvpacked(
                        qkv,
                        cu_seqlens=cu_doc_lens,
                        max_seqlen=max_doc_len,
                        softmax_scale=self.scale,
                        causal=True,
                        window_size=self.window_size,
                    )

                    # Transform back from head-parallel to context-parallel partitioning
                    # [B, T, H/CP, D] -> [B, T/CP, H, D]
                    return all_to_all_single_hp2cp(out.view(B, T, H_local, D), self.cp_pg)
                else:
                    raise RuntimeError("One of ring or uly must be specified")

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
            if self.cp_enabled:
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support KV caching with context parallelism"
                )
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

        if self.cp_enabled:
            if self.ring is not None:
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support ring context parallelism"
                )
            elif self.uly is not None:
                assert self.cp_pg is not None

                # Transform from context-parallel to head-parallel partitioning
                # [B, T/CP, H, D] -> [B, T, H/CP, D]
                q = all_to_all_single_cp2hp(q, self.cp_pg)
                k, v = all_to_all_cp2hp([k, v], self.cp_pg)
                B, T, H_local, D = q.shape

                # NOTE: cu_doc_lens and max_doc_len are assumed to describe the FULL sequence
                # (same on all CP ranks), so we use them directly after gathering the full sequence.
                # This is the default state of cu_doc_lens and max_doc_len before a load balancer is applied.

                # Run attention with full sequence, partitioned heads
                out = dispatch_flash_attn_3(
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

                # Transform back from head-parallel to context-parallel partitioning
                # [B, T, H/CP, D] -> [B, T/CP, H, D]
                return all_to_all_single_hp2cp(out.view(B, T, H_local, D), self.cp_pg)
            else:
                raise RuntimeError("One of ring or uly must be specified")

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


class FlashAttention4Backend(AttentionBackend):
    """
    SDPA from flash-attn 4 (CUTE implementation).
    """

    def __init__(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        scale: Optional[float] = None,
        dropout_p: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        cache: Optional[BufferCache] = None,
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

    @classmethod
    def assert_supported(cls):
        if not has_flash_attn_4():
            raise RuntimeError(
                f"'{cls.__name__}' is missing the flash-attn CUTE implementation or is not supported on this platform."
            )

    @classmethod
    def assert_supports_swa(cls):
        pass

    @classmethod
    def assert_supports_attention_sink(cls):
        """Require FlashAttention 4 with native attention sink gradients."""
        from .flash_attn_api import assert_flash_attn_4_supports_attention_sink

        assert_flash_attn_4_supports_attention_sink()

    @classmethod
    def assert_supports_ring_cp(cls):
        raise RuntimeError(f"'{cls.__name__}' doesn't support ring context parallelism")

    @classmethod
    def assert_supports_ulysses_cp(cls):
        pass

    @classmethod
    def assert_supports_packed_qkv(cls):
        raise RuntimeError(f"'{cls.__name__}' doesn't support packed QKV")

    @classmethod
    def assert_supports_kv_cache(cls):
        pass

    def forward(
        self,
        qkv: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        cu_doc_lens: Optional[torch.Tensor] = None,
        cu_doc_lens_q: Optional[torch.Tensor] = None,
        cu_doc_lens_k: Optional[torch.Tensor] = None,
        max_doc_len: Optional[int] = None,
        max_doc_len_q: Optional[int] = None,
        max_doc_len_k: Optional[int] = None,
        local_k_slice: Optional[slice] = None,
        kv_cache_manager: Optional[KVCacheManager] = None,
        sink_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert isinstance(qkv, tuple), f"'{self.__class__.__name__}' requires unpacked QKV"
        assert local_k_slice is None, f"'{self.__class__.__name__}' doesn't support local_k_slice"

        q, k, v = qkv
        if sink_bias is not None:
            self.assert_supports_attention_sink()
        sink_bias = self._get_local_sink_bias(sink_bias)

        if kv_cache_manager is not None:
            if self.cp_enabled:
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support KV caching with context parallelism"
                )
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

        if self.cp_enabled:
            if self.ring is not None:
                raise RuntimeError(
                    f"'{self.__class__.__name__}' doesn't support ring context parallelism"
                )
            elif self.uly is not None:
                assert self.cp_pg is not None

                # Transform from context-parallel to head-parallel partitioning
                # [B, T/CP, H, D] -> [B, T, H/CP, D]
                q = all_to_all_single_cp2hp(q, self.cp_pg)
                k, v = all_to_all_cp2hp([k, v], self.cp_pg)
                B, T, H_local, D = q.shape

                # NOTE: cu_doc_lens and max_doc_len are assumed to describe the FULL sequence
                # (same on all CP ranks), so we use them directly after gathering the full sequence.
                # This is the default state of cu_doc_lens and max_doc_len before a load balancer is applied.

                # Run attention with full sequence, partitioned heads
                out = dispatch_flash_attn_4(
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

                # Transform back from head-parallel to context-parallel partitioning
                # [B, T, H/CP, D] -> [B, T/CP, H, D]
                return all_to_all_single_hp2cp(out.view(B, T, H_local, D), self.cp_pg)
            else:
                raise RuntimeError("One of ring or uly must be specified")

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


class TEAttentionBackend(AttentionBackend):
    def __init__(
        self,
        *,
        head_dim: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        scale: Optional[float] = None,
        dropout_p: float = 0.0,
        window_size: Tuple[int, int] = (-1, -1),
        cache: Optional[BufferCache] = None,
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

    @classmethod
    def assert_supported(cls):
        if not has_te_attn():
            raise RuntimeError(
                f"'{cls.__name__}' is missing the TransformerEngine package or is not supported on this platform."
            )

    @classmethod
    def assert_supports_swa(cls):
        pass

    @classmethod
    def assert_supports_cp(cls):
        pass

    @classmethod
    def assert_supports_packed_qkv(cls):
        raise RuntimeError(f"'{cls.__name__}' doesn't support packed QKV")

    @classmethod
    def assert_supports_kv_cache(cls):
        raise RuntimeError(f"'{cls.__name__}' doesn't support KV caching")

    def apply_cp(
        self,
        cp_mesh: DeviceMesh,
        ring: Optional[RingContextParallelStyle] = None,
        uly: Optional[UlyssesContextParallelStyle] = None,
    ):
        super().apply_cp(cp_mesh, ring=ring, uly=uly)
        if self.ring is not None:
            if self.ring.load_balancer == RingAttentionLoadBalancerType.zig_zag:
                cp_comm_type = "p2p"  # Note: zig-zag/p2p is preferred bc it overlaps with the attention computation
            elif self.ring.load_balancer == RingAttentionLoadBalancerType.llama3:
                cp_comm_type = "all_gather"
            else:
                raise ValueError(self.ring.load_balancer)

            self.te_attn.set_context_parallel_group(
                cp_group=cp_mesh.get_group(),
                cp_global_ranks=dist.get_process_group_ranks(cp_mesh.get_group()),
                cp_stream=torch.cuda.default_stream(),
                #  cp_stream=get_or_init_stream("cp"),  # this doesn't seem to help
                cp_comm_type=cp_comm_type,
            )
        elif self.uly is not None:
            self.te_attn.set_context_parallel_group(
                cp_group=cp_mesh.get_group(),
                cp_global_ranks=dist.get_process_group_ranks(cp_mesh.get_group()),
                cp_stream=torch.cuda.default_stream(),
                #  cp_stream=get_or_init_stream("cp"),  # this doesn't seem to help
                cp_comm_type="a2a",
            )
        else:
            raise ValueError("One of ring or uly must be specified")

    @torch.compiler.disable(
        reason="Transformer Engine attention uses Python/pybind setup that Dynamo should not trace"
    )
    def forward(
        self,
        qkv: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        cu_doc_lens: Optional[torch.Tensor] = None,
        cu_doc_lens_q: Optional[torch.Tensor] = None,
        cu_doc_lens_k: Optional[torch.Tensor] = None,
        max_doc_len: Optional[int] = None,
        max_doc_len_q: Optional[int] = None,
        max_doc_len_k: Optional[int] = None,
        local_k_slice: Optional[slice] = None,
        kv_cache_manager: Optional[KVCacheManager] = None,
        sink_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if sink_bias is not None:
            self.assert_supports_attention_sink()

        del local_k_slice

        if kv_cache_manager is not None:
            raise RuntimeError(f"'{self.__class__.__name__}' doesn't support KV caching")

        if isinstance(qkv, torch.Tensor):
            raise RuntimeError(f"'{self.__class__.__name__}' doesn't support packed QKV")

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
