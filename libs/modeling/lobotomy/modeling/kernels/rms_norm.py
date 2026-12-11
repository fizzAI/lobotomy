"""A blocked Triton RMS norm for devices whose native reduction is slow.

On an Ascend NPU the native RMS-norm backward over a row runs at a small fraction
of the device's memory bandwidth: a ``(65536, 768)`` bf16 row costs about 1.06 ms
forward and 3.8 ms backward through the native op chain, against 0.18 ms and
0.45 ms for the kernels here. The hyperconnection gate normalisation and every
:class:`nn.RMSNorm` run that reduction once per branch, so it dominates a training
step on that device.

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
gradient deterministic, which an atomic accumulation would not.
"""

import torch
import triton
import triton.language as tl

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
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    col = tl.arange(0, B)
    mask = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
    x = tl.load(X + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / WIDTH + EPS)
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
    INV,
    DY,
    DX,
    PART,
    ROWS,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    B: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    block = tl.program_id(0)
    row = block * BT + tl.arange(0, BT)
    col = tl.arange(0, B)
    mask = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
    x = tl.load(X + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
    inv = tl.load(INV + row, row < ROWS, 0).to(tl.float32)
    dy = tl.load(DY + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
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


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        width = x.shape[-1]
        rows = x.numel() // width
        y = torch.empty_like(x)
        inv = torch.empty(rows, device=x.device, dtype=torch.float32)
        bt, _ = _block_sizes(width)
        blocks = triton.cdiv(rows, bt)
        # The kernel takes a weight pointer even when there is no affine. Give it a
        # dedicated, correctly sized buffer rather than None or an alias of another
        # argument: Triton-Ascend does not always eliminate the constexpr-guarded access,
        # and a stray load or store must not touch live data.
        weight_arg = (
            weight if weight is not None else torch.empty(width, device=x.device, dtype=x.dtype)
        )
        _rms_norm_forward[(blocks,)](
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
        )
        ctx.save_for_backward(x, weight, inv)
        ctx.width = width
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, inv = ctx.saved_tensors
        rows = x.numel() // ctx.width
        _, bt = _block_sizes(ctx.width)
        # The backward block size differs from the forward one, so it needs its own grid
        # and partial-buffer height; reusing the forward block count would leave the last
        # rows of the gradient unwritten.
        blocks = triton.cdiv(rows, bt)
        dx = torch.empty_like(x)
        partial = torch.empty((blocks, ctx.width), device=x.device, dtype=torch.float32)
        weight_arg = (
            weight if weight is not None else torch.empty(ctx.width, device=x.device, dtype=x.dtype)
        )
        _rms_norm_backward[(blocks,)](
            x,
            weight_arg,
            inv,
            dy.contiguous(),
            dx,
            partial,
            rows,
            ctx.width,
            bt,
            triton.next_power_of_2(ctx.width),
            weight is not None,
        )
        dw = partial.sum(0).to(weight.dtype) if weight is not None else None
        return dx, dw, None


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
    :class:`nn.RMSNorm` use.
    """
    if len(normalized_shape) != 1:
        raise ValueError("fused_rms_norm supports a single trailing normalized dimension")
    width = normalized_shape[0]
    if x.shape[-1] != width:
        raise ValueError(f"last dim {x.shape[-1]} does not match normalized shape {width}")
    flat = x.reshape(-1, width)
    if weight is not None:
        weight = weight.reshape(width)
    return _FusedRMSNorm.apply(flat, weight, eps).reshape(x.shape)
