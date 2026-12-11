"""A blocked Triton RMS norm for devices whose native reduction is slow.

On an Ascend NPU the native ``rms_norm`` backward over a wide row runs at a small
fraction of the device's memory bandwidth: a ``(65536, 768)`` bf16 row costs about
1.06 ms forward and 3.8 ms backward through ``aclnn``, against 0.18 ms and 0.45 ms
for the kernels here. The hyperconnection gate normalisation runs that reduction
once per branch, so it dominates a training step on that device.

The kernels keep one program per *block of tokens* rather than per token. A
per-token launch is overhead-bound on Ascend (tens of thousands of tiny programs),
while a block of a dozen or more tokens reaches near-peak bandwidth. The block size
is chosen from the row width so the fp32 working tiles fit the device's unified
buffer, which is much smaller than a CUDA SM's register file.

Accumulation is fp32 regardless of the input dtype, and the output is rounded back
to the input dtype. For bf16 this matches ``rms_norm(x.float()).to(bfloat16)`` to
within the reduction order (about one bf16 ULP), so it replaces the fp32 round trip
without a meaningful numerical change.

There is no affine weight: the hyperconnection gate norm has none. Adding one would
need a cross-block reduction for its gradient, which is not worth the complexity
until a caller needs it.
"""

import torch
import triton
import triton.language as tl

__all__ = ["fused_rms_norm"]


@triton.jit
def _rms_norm_forward(
    X,
    Y,
    INV,
    ROWS,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    B: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    col = tl.arange(0, B)
    mask = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
    x = tl.load(X + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / WIDTH + EPS)
    tl.store(INV + row, inv, row < ROWS)
    tl.store(
        Y + row[:, None] * WIDTH + col[None, :], (x * inv[:, None]).to(Y.dtype.element_ty), mask
    )


@triton.jit
def _rms_norm_backward(
    X,
    INV,
    DY,
    DX,
    ROWS,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    col = tl.arange(0, B)
    mask = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
    x = tl.load(X + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
    inv = tl.load(INV + row, row < ROWS, 0).to(tl.float32)
    dy = tl.load(DY + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
    n = x * inv[:, None]
    scale = inv * inv * tl.sum(dy * n, 1) / WIDTH
    dx = inv[:, None] * dy - scale[:, None] * x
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
    def forward(ctx, x, eps):
        width = x.shape[-1]
        rows = x.numel() // width
        y = torch.empty_like(x)
        inv = torch.empty(rows, device=x.device, dtype=torch.float32)
        bt, _ = _block_sizes(width)
        _rms_norm_forward[(triton.cdiv(rows, bt),)](
            x, y, inv, rows, width, bt, triton.next_power_of_2(width), eps
        )
        ctx.save_for_backward(x, inv)
        ctx.width = width
        return y

    @staticmethod
    def backward(ctx, dy):
        x, inv = ctx.saved_tensors
        rows = x.numel() // ctx.width
        _, bt = _block_sizes(ctx.width)
        dx = torch.empty_like(x)
        _rms_norm_backward[(triton.cdiv(rows, bt),)](
            x, inv, dy.contiguous(), dx, rows, ctx.width, bt, triton.next_power_of_2(ctx.width)
        )
        return dx, None


def fused_rms_norm(x: torch.Tensor, normalized_shape: tuple[int, ...], eps: float) -> torch.Tensor:
    """RMS norm over the last dim, fused and token-blocked, with fp32 accumulation.

    ``x`` is flattened to one row per normalisation group and returned in its own
    dtype. Only a single trailing dimension is supported, which is what the
    hyperconnection gate norm uses.
    """
    if len(normalized_shape) != 1:
        raise ValueError("fused_rms_norm supports a single trailing normalized dimension")
    width = normalized_shape[0]
    if x.shape[-1] != width:
        raise ValueError(f"last dim {x.shape[-1]} does not match normalized shape {width}")
    flat = x.reshape(-1, width)
    return _FusedRMSNorm.apply(flat, eps).reshape(x.shape)
