"""Full-precision split-half RoPE on contiguous BF16 Ascend attention heads."""

import torch
import triton
from triton import language as tl

from ._dispatch import npu_op


@triton.jit
def _rotate(
    X,
    SIN,
    COS,
    Y,
    SEQ,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    BT: tl.constexpr,
    TRANSPOSE: tl.constexpr,
):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    head = tl.arange(0, HEADS)
    col = tl.arange(0, HALF)
    pos = (token % SEQ)[:, None] * (2 * HALF) + col[None, :]
    s0 = tl.load(SIN + pos)
    s1 = tl.load(SIN + pos + HALF)
    c0 = tl.load(COS + pos)
    c1 = tl.load(COS + pos + HALF)
    off = (token[:, None, None] * HEADS + head[None, :, None]) * (2 * HALF) + col[None, None, :]
    x0 = tl.load(X + off).to(tl.float32)
    x1 = tl.load(X + off + HALF).to(tl.float32)
    # Transpose the per-pair matrix for backward. Caller-supplied tables need
    # not repeat the same sine and cosine in both halves.
    if TRANSPOSE:
        y0 = x0 * c0[:, None, :] + x1 * s1[:, None, :]
        y1 = x1 * c1[:, None, :] - x0 * s0[:, None, :]
    else:
        y0 = x0 * c0[:, None, :] - x1 * s0[:, None, :]
        y1 = x1 * c1[:, None, :] + x0 * s1[:, None, :]
    tl.store(Y + off, y0.to(tl.bfloat16))
    tl.store(Y + off + HALF, y1.to(tl.bfloat16))


@npu_op("rotate_heads")
def _rotate_heads(
    x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor, transpose: bool
) -> torch.Tensor:
    batch, seq, heads, head_dim = x.shape
    # Tuned token blocks: 8 for 16 heads, 16 for 8 heads, 32 for 2 or 4 heads.
    bt = 8 if heads == 16 else (16 if heads == 8 else 32)
    y = torch.empty_like(x)
    _rotate[(batch * seq // bt,)](x, sin, cos, y, seq, heads, head_dim // 2, bt, transpose)
    return y


@torch.library.register_fake(_rotate_heads)
def _(x, sin, cos, transpose):
    return torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    _, sin, cos, ctx.transpose = inputs
    ctx.save_for_backward(sin, cos)


def _backward(ctx, grad):
    sin, cos = ctx.saved_tensors
    return _rotate_heads(grad.contiguous(), sin, cos, not ctx.transpose), None, None, None


torch.library.register_autograd(_rotate_heads, _backward, setup_context=_setup_context)


def try_fused_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor | None:
    """Rotate BSND heads with fixed, batch-shared FP32 tables, or request the Torch path."""
    if (
        x.device.type != "npu"
        or x.ndim != 4
        or x.shape[2] not in (2, 4, 8, 16)
        or x.shape[3] not in (64, 128)
        or not 0 < x.numel() < 2**31  # The kernel uses signed 32-bit offsets.
        or x.shape[1] % 8
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
    ):
        return None
    bt = 8 if x.shape[2] == 16 else (16 if x.shape[2] == 8 else 32)
    if (x.shape[0] * x.shape[1]) % bt:
        return None
    for table in (sin, cos):
        if (
            table.shape != (1, x.shape[1], 1, x.shape[3])
            or table.device != x.device
            or table.dtype != torch.float32
            or not table.is_contiguous()
            or table.requires_grad
        ):
            return None
    return _rotate_heads(x, sin, cos, False)
