"""Scalar reads from four residual streams on Ascend.

Each program handles a block of tokens and all four streams. The backward
reduces the gate gradient over channels without writing a full-size FP32
product to device memory. Gates, accumulation and the mixed output are FP32.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _read_forward(X, G, Y, ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    stream = tl.arange(0, 4)
    channel = tl.arange(0, BC)
    row = token[:, None] * 4 + stream[None, :]
    mask = (token[:, None, None] < ROWS) & (channel[None, None, :] < WIDTH)
    x = tl.load(X + row[:, :, None] * WIDTH + channel[None, None, :], mask, 0).to(tl.float32)
    gate = tl.load(G + row, token[:, None] < ROWS, 0)
    mixed = tl.sum(x * gate[:, :, None], 1)
    output_mask = (token[:, None] < ROWS) & (channel[None, :] < WIDTH)
    tl.store(Y + token[:, None] * WIDTH + channel[None, :], mixed, output_mask)


@triton.jit
def _read_backward(X, G, DY, DX, DG, ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    stream = tl.arange(0, 4)
    channel = tl.arange(0, BC)
    row = token[:, None] * 4 + stream[None, :]
    offset = row[:, :, None] * WIDTH + channel[None, None, :]
    mask = (token[:, None, None] < ROWS) & (channel[None, None, :] < WIDTH)
    output_mask = (token[:, None] < ROWS) & (channel[None, :] < WIDTH)
    dy = tl.load(DY + token[:, None] * WIDTH + channel[None, :], output_mask, 0)
    x = tl.load(X + offset, mask, 0).to(tl.float32)
    gate = tl.load(G + row, token[:, None] < ROWS, 0)
    dgate = tl.sum(x * dy[:, None, :], 2)
    tl.store(DG + row, dgate, token[:, None] < ROWS)
    tl.store(DX + offset, dy[:, None, :] * gate[:, :, None], mask)


def _read_tile(width):
    channels = triton.next_power_of_2(width)
    # A tile spans four streams. Bound the FP32 tile to fit Ascend's unified buffer.
    return 8192 // (4 * channels), channels


class _ScalarRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        width = x.shape[-1]
        rows = x.numel() // (4 * width)
        bt, bc = _read_tile(width)
        mixed = torch.empty((*x.shape[:-2], width), dtype=gate.dtype, device=x.device)
        _read_forward[(triton.cdiv(rows, bt),)](x, gate, mixed, rows, width, bt, bc)
        ctx.save_for_backward(x, gate)
        return mixed

    @staticmethod
    def backward(ctx, dy):
        x, gate = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Keep the backward differentiable when the caller builds a gradient graph.
            dy = dy.unsqueeze(-2)
            return (dy * gate).to(x.dtype), (dy * x).sum(-1, keepdim=True)
        width = x.shape[-1]
        rows = x.numel() // (4 * width)
        bt, bc = _read_tile(width)
        dx, dg = torch.empty_like(x), torch.empty_like(gate)
        _read_backward[(triton.cdiv(rows, bt),)](
            x, gate, dy.contiguous(), dx, dg, rows, width, bt, bc
        )
        return dx, dg


def scalar_read(x, gate):
    """Read four contiguous streams with contiguous per-token FP32 scalar gates."""
    return _ScalarRead.apply(x, gate)
