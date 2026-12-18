"""Fused full-state RMS normalization and small-output gate projection on Ascend.

The hyperconnection gate reads a normalized residual state only to project it
through a small output matrix (two scalar gates per stream). Applying the RMS
scale after the linear projection removes the full-width normalized copy from
the forward and backward paths; the projection sees the original state and the
inverse RMS is applied to the tiny gate logits. The gradient through the RMS
scale is folded into the elementwise state gradient kernel.

Only the BF16 path is provided here. The hyperconnection fusion guards check
shape, dtype, device, and hook requirements before selecting it.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ._dispatch import npu_op


@triton.jit
def _rms_inv(
    X,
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


@triton.jit
def _combine(
    X,
    G,
    INV,
    DINV,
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
    g = tl.load(G + row[:, None] * WIDTH + col[None, :], mask, 0).to(tl.float32)
    inv = tl.load(INV + row, row < ROWS, 0).to(tl.float32)
    d_inv = tl.load(DINV + row, row < ROWS, 0).to(tl.float32)
    scale = inv * inv * inv * d_inv / WIDTH
    dx = inv[:, None] * g - scale[:, None] * x
    tl.store(DX + row[:, None] * WIDTH + col[None, :], dx.to(DX.dtype.element_ty), mask)


def _block_sizes(width: int) -> tuple[int, int]:
    power = triton.next_power_of_2(width)
    # The reduction tile holds one fp32 working buffer per token; the backward
    # tile holds the state and the projected gradient at the same time.
    forward = max(1, min(16, 16384 // power))
    backward = max(1, min(8, 16384 // power))
    return forward, backward


def _rms_inv_impl(state: torch.Tensor, eps: float, width: int) -> torch.Tensor:
    rows = state.numel() // width
    inv = torch.empty((rows,), device=state.device, dtype=torch.float32)
    bt, _ = _block_sizes(width)
    _rms_inv[(triton.cdiv(rows, bt),)](
        state, inv, rows, width, bt, triton.next_power_of_2(width), eps
    )
    return inv


@npu_op("rms_norm_gate_projection")
def _rms_norm_gate_projection_op(
    state: torch.Tensor, weights: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        width = state.shape[-1]
        inv = _rms_inv_impl(state, eps, width)
        raw = F.linear(state, weights)
        logits = (raw.float() * inv[:, None]).to(raw.dtype)
        return logits, raw, inv


@torch.library.register_fake(_rms_norm_gate_projection_op)
def _(state, weights, eps):
    rows = state.numel() // state.shape[-1]
    out = weights.shape[0]
    logits = torch.empty((rows, out), device=state.device, dtype=state.dtype)
    raw = torch.empty((rows, out), device=state.device, dtype=state.dtype)
    inv = torch.empty((rows,), device=state.device, dtype=torch.float32)
    return logits, raw, inv


@npu_op("rms_norm_gate_projection_backward")
def _rms_norm_gate_projection_backward_op(
    state: torch.Tensor,
    weights: torch.Tensor,
    grad_logits: torch.Tensor,
    raw: torch.Tensor,
    inv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        width = state.shape[-1]
        rows = state.numel() // width
        grad_logits = grad_logits.contiguous()
        d_raw = (grad_logits.float() * inv[:, None]).to(state.dtype)
        grad_weights = torch.matmul(d_raw.transpose(0, 1), state)
        projected_grad = torch.matmul(grad_logits, weights)
        d_inv = (grad_logits.float() * raw.float()).sum(dim=-1)
        grad_state = torch.empty_like(state)
        _, bt = _block_sizes(width)
        _combine[(triton.cdiv(rows, bt),)](
            state,
            projected_grad,
            inv,
            d_inv,
            grad_state,
            rows,
            width,
            bt,
            triton.next_power_of_2(width),
        )
        return grad_state, grad_weights


@torch.library.register_fake(_rms_norm_gate_projection_backward_op)
def _(state, weights, grad_logits, raw, inv):
    return torch.empty_like(state), torch.empty_like(weights)


def _setup_context(ctx, inputs, output):
    state, weights, eps = inputs
    _, raw, inv = output
    ctx.save_for_backward(state, weights, raw, inv)
    ctx.eps = eps


def _backward(ctx, grad_logits, grad_raw, grad_inv):
    del grad_raw, grad_inv
    state, weights, raw, inv = ctx.saved_tensors
    grad_state, grad_weights = _rms_norm_gate_projection_backward_op(
        state, weights, grad_logits, raw, inv
    )
    return grad_state, grad_weights, None


torch.library.register_autograd(
    "lobotomy::rms_norm_gate_projection", _backward, setup_context=_setup_context
)


def fused_rms_norm_linear(state: torch.Tensor, weights: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply RMS normalization over the last dim then a BF16 linear projection.

    ``state`` is flattened to rows over its last dimension and returned as
    projection rows shaped ``(*state.shape[:-1], weights.shape[0])``.
    """
    width = state.shape[-1]
    flat = state.reshape(-1, width).contiguous()
    logits, _, _ = _rms_norm_gate_projection_op(flat, weights, eps)
    return logits.reshape(*state.shape[:-1], weights.shape[0])
