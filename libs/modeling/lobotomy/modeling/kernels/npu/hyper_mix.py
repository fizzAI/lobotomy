"""Scalar reads and writes for four residual streams on Ascend.

Each program handles a block of tokens and all four streams. Both backward
kernels reduce the gate gradient over channels without writing a state-sized
FP32 product to device memory.
"""

import torch
import triton
import triton.language as tl

from ._dispatch import npu_op


@triton.jit
def _offsets(ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    stream = tl.arange(0, 4)
    channel = tl.arange(0, BC)
    row = token[:, None] * 4 + stream[None, :]
    state = row[:, :, None] * WIDTH + channel[None, None, :]
    branch = token[:, None] * WIDTH + channel[None, :]
    gate_mask = token[:, None] < ROWS
    state_mask = gate_mask[:, :, None] & (channel[None, None, :] < WIDTH)
    branch_mask = gate_mask & (channel[None, :] < WIDTH)
    return state, state_mask, branch, branch_mask, row, gate_mask


@triton.jit
def _read_forward(X, G, Y, ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    xs, xm, ys, ym, gs, gm = _offsets(ROWS, WIDTH, BT, BC)
    x = tl.load(X + xs, xm, 0).to(tl.float32)
    gate = tl.load(G + gs, gm, 0).to(tl.float32)
    product = (x * gate[:, :, None]).to(Y.dtype.element_ty).to(tl.float32)
    mixed = tl.sum(product, 1)
    tl.store(Y + ys, mixed, ym)


@triton.jit
def _read_backward(X, G, DY, DX, DG, ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    xs, xm, ys, ym, gs, gm = _offsets(ROWS, WIDTH, BT, BC)
    dy = tl.load(DY + ys, ym, 0).to(tl.float32)
    x = tl.load(X + xs, xm, 0).to(tl.float32)
    gate = tl.load(G + gs, gm, 0).to(tl.float32)
    product = (x * dy[:, None, :]).to(G.dtype.element_ty).to(tl.float32)
    dgate = tl.sum(product, 2)
    tl.store(DG + gs, dgate, gm)
    tl.store(DX + xs, dy[:, None, :] * gate[:, :, None], xm)


@triton.jit
def _update_forward(X, V, G, Y, ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    xs, xm, vs, vm, gs, gm = _offsets(ROWS, WIDTH, BT, BC)
    x = tl.load(X + xs, xm, 0).to(tl.float32)
    v = tl.load(V + vs, vm, 0).to(tl.float32)
    gate = tl.load(G + gs, gm, 0).to(tl.float32)
    # The native update rounds the product to the residual dtype before adding.
    product = (v[:, None, :] * gate[:, :, None]).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + xs, x + product, xm)


@triton.jit
def _update_backward(
    V,
    G,
    DY,
    DV,
    DG,
    ROWS,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
):
    xs, xm, vs, vm, gs, gm = _offsets(ROWS, WIDTH, BT, BC)
    dy = tl.load(DY + xs, xm, 0).to(tl.float32)
    v = tl.load(V + vs, vm, 0).to(tl.float32)
    gate = tl.load(G + gs, gm, 0).to(tl.float32)
    dgate_product = v[:, None, :] * dy
    dv_product = gate[:, :, None] * dy
    # Eager BF16 rounds each product. DVM keeps the fused multiply and
    # reduction in FP32 and only rounds the result.
    if ROUND_PRODUCTS:
        dgate_product = dgate_product.to(G.dtype.element_ty).to(tl.float32)
        dv_product = dv_product.to(G.dtype.element_ty).to(tl.float32)
    dgate = tl.sum(dgate_product, 2)
    dv = tl.sum(dv_product, 1)
    tl.store(DG + gs, dgate, gm)
    tl.store(DV + vs, dv, vm)


def _tile_sizes(width):
    channels = triton.next_power_of_2(width)
    # A tile spans four streams. Bound the FP32 tile to fit Ascend's unified buffer.
    return 8192 // (4 * channels), channels


class _ScalarRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        width = x.shape[-1]
        rows = x.numel() // (4 * width)
        bt, bc = _tile_sizes(width)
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
        bt, bc = _tile_sizes(width)
        dx, dg = torch.empty_like(x), torch.empty_like(gate)
        _read_backward[(triton.cdiv(rows, bt),)](
            x, gate, dy.contiguous(), dx, dg, rows, width, bt, bc
        )
        return dx, dg


def scalar_read(x, gate):
    """Read four contiguous streams with contiguous per-token scalar gates."""
    return _ScalarRead.apply(x, gate)


@npu_op("stream_update_backward")
def _stream_update_backward(
    output: torch.Tensor, gate: torch.Tensor, dy: torch.Tensor, round_products: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    width = output.shape[-1]
    rows = output.numel() // width
    bt, bc = _tile_sizes(width)
    doutput, dgate = torch.empty_like(output), torch.empty_like(gate)
    _update_backward[(triton.cdiv(rows, bt),)](
        output, gate, dy.contiguous(), doutput, dgate, rows, width, bt, bc, round_products
    )
    return doutput, dgate


@torch.library.register_fake(_stream_update_backward)
def _(output, gate, dy, round_products):
    return torch.empty_like(output), torch.empty_like(gate)


class _StreamUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, output, gate):
        ctx.save_for_backward(output, gate)
        # DVM already fuses the forward. Only backward needs a custom op to
        # avoid reading the full incoming gradient once for each reduction.
        if torch.compiler.is_compiling():
            return (x.unflatten(-1, (4, -1)) + gate * output.unsqueeze(-2)).flatten(-2)
        width = output.shape[-1]
        rows = output.numel() // width
        bt, bc = _tile_sizes(width)
        updated = torch.empty_like(x)
        _update_forward[(triton.cdiv(rows, bt),)](
            x, output, gate, updated, rows, width, bt, bc, enable_fp_fusion=False
        )
        return updated

    @staticmethod
    def backward(ctx, dy):
        output, gate = ctx.saved_tensors
        if torch.is_grad_enabled():
            dstate = dy.unflatten(-1, (4, -1)).to(gate.dtype)
            doutput = (dstate * gate).sum(-2).to(output.dtype)
            dgate = (dstate * output.unsqueeze(-2)).sum(-1, keepdim=True)
            return dy, doutput, dgate
        return dy, *_stream_update_backward(output, gate, dy, not torch.compiler.is_compiling())


def stream_update(x, output, gate):
    """Add a branch output to four contiguous streams with per-token scalar gates."""
    return _StreamUpdate.apply(x, output, gate)
