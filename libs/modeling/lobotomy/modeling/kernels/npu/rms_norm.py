"""A blocked Triton RMS norm for devices whose native reduction is slow.

On an Ascend NPU the native RMS-norm backward over a row runs at a small fraction
of the device's memory bandwidth: a ``(65536, 768)`` bf16 row costs about 1.06 ms
forward and 3.8 ms backward through the native op chain, against 0.18 ms and
0.45 ms for the kernels here. The hyperconnection gate normalisation and every
:class:`nn.RMSNorm` run that reduction once per branch, so it dominates a training
step on that device. The native chain also fuses poorly under ``torch.compile`` on
this device, so the kernel is registered as a custom op that Dynamo can trace and
the compiled path uses it too.

The kernels keep one program per *block of tokens* rather than per token. A
per-token launch is overhead-bound on Ascend (tens of thousands of tiny programs),
while a block of a dozen or more tokens reaches near-peak bandwidth. The block size
is chosen from the row width so the fp32 working tiles fit the device's unified
buffer, which is much smaller than a CUDA SM's register file.

Accumulation is fp32 regardless of the input dtype, and the output is rounded back
to the input dtype. For bf16 this matches ``rms_norm(x.float()).to(bfloat16)`` to
within the reduction order (about one bf16 ULP), so it replaces the fp32 round trip
without a meaningful numerical change.

The optional affine weight is multiplied in fp32 before the output is rounded, the
same order :class:`nn.RMSNorm` uses. Its gradient is a sum over all rows, so each
program writes a per-block partial and the host reduces them; that keeps the weight
gradient deterministic, which an atomic accumulation would not. The backward
recomputes the reciprocal RMS from the input it already loads, so the forward saves
nothing extra for it.
"""

import torch
import triton
import triton.language as tl

from . import ascendc
from ._dispatch import npu_op

__all__ = ["fused_rms_norm"]


@triton.jit
def _rms_norm_forward(
    X,
    W,
    Y,
    INV,
    ROWS,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    B: tl.constexpr,
    EPS: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    SAVE_INV: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    col = tl.arange(0, B)
    mask = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
    x = tl.load(X + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / WIDTH + EPS)
    if SAVE_INV:
        tl.store(INV + row, inv, row < ROWS)
    normalized = x * inv[:, None]
    if HAS_WEIGHT:
        weight = tl.load(W + col, col < WIDTH, 0).to(tl.float32)
        normalized = normalized * weight[None, :]
    tl.store(Y + row[:, None] * WIDTH + col[None, :], normalized.to(Y.dtype.element_ty), mask)


@triton.jit
def _rms_norm_backward(
    X,
    W,
    DY,
    DX,
    PART,
    INV,
    ROWS,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    B: tl.constexpr,
    EPS: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    USE_INV: tl.constexpr,
):
    block = tl.program_id(0)
    row = block * BT + tl.arange(0, BT)
    col = tl.arange(0, B)
    mask = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
    x = tl.load(X + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
    dy = tl.load(DY + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
    if USE_INV:
        inv = tl.load(INV + row, row < ROWS, 0).to(tl.float32)
    else:
        inv = tl.rsqrt(tl.sum(x * x, 1) / WIDTH + EPS)
    n = x * inv[:, None]
    if HAS_WEIGHT:
        weight = tl.load(W + col, col < WIDTH, 0).to(tl.float32)
        # The weight scales the normalized value, so it scales the incoming gradient
        # before the RMS-norm derivative. Its own gradient contracts the normalized
        # input; this program's rows are one partial of that sum over all rows.
        dnorm = dy * weight[None, :]
        dw = tl.sum(dy * n, 0)
        tl.store(PART + block * WIDTH + col, dw, col < WIDTH)
    else:
        dnorm = dy
    scale = inv * inv * tl.sum(dnorm * n, 1) / WIDTH
    dx = inv[:, None] * dnorm - scale[:, None] * x
    tl.store(DX + row[:, None] * WIDTH + col[None, :], dx.to(X.dtype.element_ty), mask)


def _block_sizes(width: int) -> tuple[int, int]:
    """Forward and backward token-block sizes that fit the unified buffer.

    The working set is a few fp32 tiles of ``BT * next_power_of_2(width)``. Ascend's
    unified buffer is about 192 KB and the compiler multi-buffers, so the budget per
    tile is conservative; these values were measured not to overflow it.
    """
    b = triton.next_power_of_2(width)
    forward = max(1, min(64, 16384 // b))
    backward = max(1, min(32, 8192 // b))
    return forward, backward


def _ascendc_rms_norm_ready(x: torch.Tensor, weight: torch.Tensor | None, width: int) -> bool:
    if (
        x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not ascendc.has_ascendc_kernels()
    ):
        return False
    if width <= 0 or width > 2048 or width % 16:
        return False
    rows = x.numel() // width
    if rows < 16 or rows % 16:
        return False
    return weight is None or (
        weight.device == x.device and weight.dtype == torch.bfloat16 and weight.is_contiguous()
    )


def _rms_norm_forward_impl(x, weight, eps, width):
    rows = x.numel() // width
    if _ascendc_rms_norm_ready(x, weight, width):
        if weight is not None:
            op = getattr(getattr(torch.ops, "npu", None), "npu_rms_norm", None)
            if op is not None:
                try:
                    y, rstd = op(x, weight, eps)
                    return y, rstd.reshape(rows)
                except (NotImplementedError, RuntimeError):
                    pass
        return ascendc.ascendc_rms_norm_forward(x, width, eps, weight)
    y = torch.empty_like(x)
    inv = torch.empty((rows,), device=x.device, dtype=torch.float32)
    save_inv = width >= 1024
    bt, _ = _block_sizes(width)
    # The kernel takes a weight pointer even when there is no affine. Give it a
    # dedicated, correctly sized buffer rather than None or an alias of another
    # argument: Triton-Ascend does not always eliminate the constexpr-guarded access,
    # and a stray load or store must not touch live data.
    weight_arg = (
        weight if weight is not None else torch.empty(width, device=x.device, dtype=x.dtype)
    )
    _rms_norm_forward[(triton.cdiv(rows, bt),)](
        x,
        weight_arg,
        y,
        inv,
        rows,
        width,
        bt,
        triton.next_power_of_2(width),
        eps,
        weight is not None,
        save_inv,
    )
    return y, inv


def _rms_norm_backward_impl(x, weight, dy, eps, width, inv, use_inv):
    if use_inv and _ascendc_rms_norm_ready(x, weight, width):
        return ascendc.ascendc_rms_norm_backward(
            x, weight, dy.contiguous(), inv.contiguous(), width
        )
    rows = x.numel() // width
    _, bt = _block_sizes(width)
    # The backward block size differs from the forward one, so it needs its own grid
    # and partial-buffer height; reusing the forward block count would leave the last
    # rows of the gradient unwritten.
    blocks = triton.cdiv(rows, bt)
    dx = torch.empty_like(x)
    partial = torch.empty((blocks, width), device=x.device, dtype=torch.float32)
    weight_arg = (
        weight if weight is not None else torch.empty(width, device=x.device, dtype=x.dtype)
    )
    _rms_norm_backward[(blocks,)](
        x,
        weight_arg,
        dy.contiguous(),
        dx,
        partial,
        inv,
        rows,
        width,
        bt,
        triton.next_power_of_2(width),
        eps,
        weight is not None,
        use_inv,
    )
    dw = partial.sum(0).to(weight.dtype) if weight is not None else None
    return dx, dw


@npu_op("fused_rms_norm")
def _fused_rms_norm_op(
    x: torch.Tensor, width: int, eps: float, weight: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    return _rms_norm_forward_impl(x, weight, eps, width)


@torch.library.register_fake(_fused_rms_norm_op)
def _(x, width, eps, weight):
    rows = x.numel() // width
    return torch.empty_like(x), torch.empty((rows,), device=x.device, dtype=torch.float32)


# The backward is its own opaque custom op: AOTAutograd traces the registered autograd
# formula, and a plain function that launches a Triton kernel would be traced into with
# fake tensors ("cannot access data pointer"). Wrapping the launch keeps it opaque.
@npu_op("fused_rms_norm_backward")
def _fused_rms_norm_backward_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    inv: torch.Tensor,
    eps: float,
    width: int,
    has_weight: bool,
    use_inv: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx, dw = _rms_norm_backward_impl(
        x, weight if has_weight else None, dy, eps, width, inv, use_inv
    )
    if dw is None:
        dw = torch.empty(0, device=x.device, dtype=x.dtype)
    return dx, dw


@torch.library.register_fake(_fused_rms_norm_backward_op)
def _(x, weight, dy, inv, eps, width, has_weight, use_inv):
    dw = (
        torch.empty(width, device=x.device, dtype=x.dtype)
        if has_weight
        else torch.empty(0, device=x.device, dtype=x.dtype)
    )
    return torch.empty_like(x), dw


def _setup_context(ctx, inputs, output):
    x, width, eps, weight = inputs
    ctx.save_for_backward(x, weight, output[1])
    ctx.width = width
    ctx.eps = eps
    ctx.use_inv = width >= 1024 or _ascendc_rms_norm_ready(x, weight, width)


def _backward(ctx, grad, grad_inv):
    del grad_inv
    x, weight, inv = ctx.saved_tensors
    has_weight = weight is not None
    weight_arg = weight if has_weight else torch.empty(0, device=x.device, dtype=x.dtype)
    dx, dw = _fused_rms_norm_backward_op(
        x, weight_arg, grad, inv, ctx.eps, ctx.width, has_weight, ctx.use_inv
    )
    return dx, None, None, dw if has_weight else None


torch.library.register_autograd("lobotomy::fused_rms_norm", _backward, setup_context=_setup_context)


def _native_rms_norm(
    x: torch.Tensor,
    width: int,
    eps: float,
    weight: torch.Tensor | None,
) -> torch.Tensor | None:
    """Use torch-npu's fused BF16 RMS norm for narrow rows when it is faster.

    The native fused operator beats the blocked Triton kernel for widths up to
    512 on Ascend 910C once backward is included, while wider rows are much
    slower than the Triton reduction. It also requires a BF16 affine weight.
    """
    if (
        x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or weight is None
        or weight.dtype != torch.bfloat16
        or width > 512
    ):
        return None
    op = getattr(getattr(torch.ops, "npu", None), "npu_rms_norm", None)
    if op is None:
        return None
    try:
        output, _ = op(x, weight, eps)
    except (NotImplementedError, RuntimeError):
        return None
    return output


def fused_rms_norm(
    x: torch.Tensor,
    normalized_shape: tuple[int, ...],
    eps: float,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMS norm over the last dim, fused and token-blocked, with fp32 accumulation.

    ``x`` is flattened to one row per normalisation group and returned in its own
    dtype. ``weight`` is an optional affine scale of size ``normalized_shape``,
    multiplied in fp32 before the output is rounded. Only a single trailing
    dimension is supported, which is what the hyperconnection gate norm and
    :class:`nn.RMSNorm` use. Traceable under ``torch.compile`` via the registered
    custom op, so the compiled path uses the same fast kernel.
    """
    if len(normalized_shape) != 1:
        raise ValueError("fused_rms_norm supports a single trailing normalized dimension")
    width = normalized_shape[0]
    if x.shape[-1] != width:
        raise ValueError(f"last dim {x.shape[-1]} does not match normalized shape {width}")
    flat = x.reshape(-1, width).contiguous()
    if weight is not None:
        weight = weight.reshape(width)
    native = _native_rms_norm(flat, width, eps, weight)
    if native is not None:
        return native.reshape(x.shape)
    y, _ = _fused_rms_norm_op(flat, width, eps, weight)
    return y.reshape(x.shape)
