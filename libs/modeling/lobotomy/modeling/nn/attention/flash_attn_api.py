import logging
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version

from lobotomy.runtime.accelerator import resolve

try:
    import flash_attn as flash_attn_2
except ImportError:
    flash_attn_2 = None

try:
    # NOTE: The flash-attn 3 API might be available under the name
    # 'flash_attn_3.flash_attn_interface' or just 'flash_attn_interface', depending on how it was
    # built.
    import flash_attn_3.flash_attn_interface as flash_attn_3
except ImportError:
    try:
        import flash_attn_interface as flash_attn_3
    except ImportError:
        flash_attn_3 = None

try:
    import flash_attn.cute as flash_attn_4
except ImportError:
    flash_attn_4 = None

log = logging.getLogger(__name__)


def has_flash_attn_2() -> bool:
    return flash_attn_2 is not None


def has_flash_attn_3() -> bool:
    """FlashAttention 3 supports Hopper (SM 9.0) GPUs and nothing else."""
    if flash_attn_3 is None:
        return False
    accelerator = resolve("cuda")
    capability = accelerator.compute_capability() if accelerator.is_available() else None
    return capability is not None and (9, 0) <= capability < (10, 0)  # H100 / H800


def has_flash_attn_4() -> bool:
    return flash_attn_4 is not None


@lru_cache
def _assert_flash_attn_4_sink_version():
    try:
        supported = flash_attn_4 is not None and Version(version("flash-attn-4")) >= Version(
            "4.0.0b26"
        )
    except PackageNotFoundError:
        supported = False
    if not supported:
        raise RuntimeError("Learned attention sinks require flash-attn-4>=4.0.0b26")


def assert_flash_attn_4_supports_attention_sink(device: torch.device | None = None):
    """Require native sink gradients for the installed version and selected GPU."""
    _assert_flash_attn_4_sink_version()
    # Do not cache this check: ranks can select their GPU after model configuration.
    accelerator = resolve(device or "cuda")
    capability = accelerator.compute_capability(device) if accelerator.is_available() else None
    if capability is not None:
        major, minor = capability
        if major not in (9, 10, 11):
            raise RuntimeError(
                f"FlashAttention 4 native sinks require SM90 or SM100/SM110; got SM{major}{minor}. "
                "Use backend=flex for compiled attention with sink gradients, or backend=torch."
            )


def _flatten_batch_dim(x: torch.Tensor) -> torch.Tensor:
    B, T, *other = x.shape
    return x.view(B * T, *other)


def dispatch_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_2 is None:
        raise RuntimeError("flash-attn 2 is required!")

    if cu_seqlens is not None:
        cu_seqlens_q = cu_seqlens if cu_seqlens_q is None else cu_seqlens_q
        cu_seqlens_k = cu_seqlens if cu_seqlens_k is None else cu_seqlens_k
    if max_seqlen is not None:
        max_seqlen_q = max_seqlen if max_seqlen_q is None else max_seqlen_q
        max_seqlen_k = max_seqlen if max_seqlen_k is None else max_seqlen_k

    varlen = all(x is not None for x in (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k))

    if varlen:
        return flash_attn_2.flash_attn_varlen_func(
            _flatten_batch_dim(q),
            _flatten_batch_dim(k),
            _flatten_batch_dim(v),
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
    return flash_attn_2.flash_attn_func(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
    )


def dispatch_flash_attn_3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_3 is None:
        raise RuntimeError("flash-attn 3 is required!")

    if cu_seqlens is not None:
        cu_seqlens_q = cu_seqlens if cu_seqlens_q is None else cu_seqlens_q
        cu_seqlens_k = cu_seqlens if cu_seqlens_k is None else cu_seqlens_k
    if max_seqlen is not None:
        max_seqlen_q = max_seqlen if max_seqlen_q is None else max_seqlen_q
        max_seqlen_k = max_seqlen if max_seqlen_k is None else max_seqlen_k

    varlen = all(x is not None for x in (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k))

    if varlen:
        return flash_attn_3.flash_attn_varlen_func(
            _flatten_batch_dim(q),
            _flatten_batch_dim(k),
            _flatten_batch_dim(v),
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
    return flash_attn_3.flash_attn_func(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
    )


def dispatch_flash_attn_qkvpacked(
    qkv: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_2 is None:
        raise RuntimeError("flash-attn 2 is required!")

    if cu_seqlens is not None and max_seqlen is not None:
        return flash_attn_2.flash_attn_varlen_qkvpacked_func(
            _flatten_batch_dim(qkv),
            cu_seqlens,
            max_seqlen,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
    return flash_attn_2.flash_attn_qkvpacked_func(
        qkv,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
    )


def dispatch_flash_attn_3_qkvpacked(
    qkv: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_3 is None:
        raise RuntimeError("flash-attn 3 is required!")

    if cu_seqlens is not None and max_seqlen is not None:
        return flash_attn_3.flash_attn_varlen_qkvpacked_func(
            _flatten_batch_dim(qkv),
            cu_seqlens,
            max_seqlen,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
        )
    return flash_attn_3.flash_attn_qkvpacked_func(
        qkv,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
    )


@torch.compiler.disable
def dispatch_flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_2 is None:
        raise RuntimeError("flash-attn 2 is required!")

    return flash_attn_2.flash_attn_with_kvcache(
        q,
        k_cache,  # updated in-place if k/v are provided
        v_cache,  # updated in-place if k/v are provided
        k=k,
        v=v,
        cache_seqlens=cache_seqlens,
        cache_leftpad=cache_leftpad,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
    )


@torch.compiler.disable
def dispatch_flash_attn_3_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    if flash_attn_3 is None:
        raise RuntimeError("flash-attn 3 is required!")

    return flash_attn_3.flash_attn_with_kvcache(
        q,
        k_cache,  # updated in-place if k/v are provided
        v_cache,  # updated in-place if k/v are provided
        k=k,
        v=v,
        cache_seqlens=cache_seqlens,
        cache_leftpad=cache_leftpad,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
    )


@torch.compiler.disable
def dispatch_flash_attn_4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    seqused_k: torch.Tensor | None = None,
    sink_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if flash_attn_4 is None:
        raise RuntimeError("flash-attn 4 (CUTE implementation) is required!")

    sink_kwargs = {}
    if sink_bias is not None:
        assert_flash_attn_4_supports_attention_sink(q.device)
        sink_kwargs["learnable_sink"] = sink_bias.contiguous()

    # flash-attn 4 spells "no window" as None on both sides, not -1.
    window: tuple[int | None, int | None]
    if window_size == (-1, -1) or (window_size == (-1, 0) and causal):
        window = (None, None)
    else:
        window = window_size

    # KV cache path: use varlen API with seqused_k to limit the valid cache length.
    if seqused_k is not None:
        B = q.shape[0]
        T = q.shape[1]
        cu_seqlens_q_cache = torch.arange(0, (B + 1) * T, T, dtype=torch.int32, device=q.device)
        return flash_attn_4.flash_attn_varlen_func(
            _flatten_batch_dim(q),
            k,
            v,
            cu_seqlens_q=cu_seqlens_q_cache,
            cu_seqlens_k=None,
            seqused_k=seqused_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window,
            **sink_kwargs,
        )[0]

    if cu_seqlens is not None:
        cu_seqlens_q = cu_seqlens if cu_seqlens_q is None else cu_seqlens_q
        cu_seqlens_k = cu_seqlens if cu_seqlens_k is None else cu_seqlens_k
    if max_seqlen is not None:
        max_seqlen_q = max_seqlen if max_seqlen_q is None else max_seqlen_q
        max_seqlen_k = max_seqlen if max_seqlen_k is None else max_seqlen_k

    varlen = all(x is not None for x in (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k))

    if varlen:
        return flash_attn_4.flash_attn_varlen_func(
            _flatten_batch_dim(q),
            _flatten_batch_dim(k),
            _flatten_batch_dim(v),
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window,
            **sink_kwargs,
        )[0]
    return flash_attn_4.flash_attn_func(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window,
        **sink_kwargs,
    )[0]
