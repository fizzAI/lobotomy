"""SwiGLU for two contiguous BF16 projections on Ascend.

Recompute SiLU in the backward pass instead of saving a third hidden-width
activation for each feed-forward layer. Keep the BF16 rounding between SiLU
and the product, and when passing the product gradient back through SiLU.
"""

import torch
import triton
import triton.language as tl

_BLOCK = 4096


@triton.jit
def _swiglu_forward(GATE, LINEAR, OUT, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    gate = tl.load(GATE + i, i < N, 0).to(tl.float32)
    linear = tl.load(LINEAR + i, i < N, 0).to(tl.float32)
    silu = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + i, silu * linear, i < N)


@triton.jit
def _swiglu_backward(GATE, LINEAR, DY, DGATE, DLINEAR, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    gate = tl.load(GATE + i, i < N, 0).to(tl.float32)
    linear = tl.load(LINEAR + i, i < N, 0).to(tl.float32)
    dy = tl.load(DY + i, i < N, 0).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = (gate * sigmoid).to(tl.bfloat16).to(tl.float32)
    dsilu = (linear * dy).to(tl.bfloat16).to(tl.float32)
    dgate = dsilu * (sigmoid * (1 + gate * (1 - sigmoid)))
    tl.store(DGATE + i, dgate, i < N)
    tl.store(DLINEAR + i, silu * dy, i < N)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, linear):
        n = gate.numel()
        out = torch.empty_like(gate)
        _swiglu_forward[(triton.cdiv(n, _BLOCK),)](gate, linear, out, n, _BLOCK)
        ctx.save_for_backward(gate, linear)
        return out

    @staticmethod
    def backward(ctx, dy):
        gate, linear = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Ascend's native SiLU backward has no derivative. Use torch operations
            # that keep the BF16 rounding points and allow higher-order gradients.
            x = gate.float()
            output = (x * x.sigmoid()).to(gate.dtype) * linear
            inputs = gate, linear
            grads = iter(
                torch.autograd.grad(
                    output, [t for t in inputs if t.requires_grad], dy, create_graph=True
                )
            )
            return tuple(next(grads) if t.requires_grad else None for t in inputs)
        n = gate.numel()
        dgate, dlinear = torch.empty_like(gate), torch.empty_like(linear)
        _swiglu_backward[(triton.cdiv(n, _BLOCK),)](
            gate, linear, dy.contiguous(), dgate, dlinear, n, _BLOCK
        )
        return dgate, dlinear


def fused_swiglu(gate, linear):
    """Compute ``silu(gate) * linear`` for contiguous BF16 inputs of the same shape."""
    return _SwiGLU.apply(gate, linear)
