"""Fused ReLU^2 activation for Ascend NPUs.

A ReLU^2 MLP materializes ``relu(x)``, squares it, and in backward materializes
the same mask, product, and scale as separate elementwise kernels. Computing the
activation and its gradient in one kernel keeps the intermediate in the vector
unit and avoids the extra global-memory passes.
"""

import torch
import torch.nn.functional as F

from . import ascendc
from ._dispatch import npu_op


def _relu2_supported(x: torch.Tensor) -> bool:
    return (
        x.device.type == "npu"
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.is_contiguous()
        and x.numel() > 0
        and x.numel() % 16 == 0
        and ascendc.has_ascendc_kernels()
    )


@npu_op("relu2_forward")
def _relu2_forward_op(x: torch.Tensor) -> torch.Tensor:
    return ascendc.ascendc_relu2_forward(x)


@torch.library.register_fake(_relu2_forward_op)
def _(x):
    return torch.empty_like(x)


@npu_op("relu2_backward")
def _relu2_backward_op(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    return ascendc.ascendc_relu2_backward(x, dy)


@torch.library.register_fake(_relu2_backward_op)
def _(x, dy):
    return torch.empty_like(x)


def _relu2_setup_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _relu2_backward(ctx, dy):
    (x,) = ctx.saved_tensors
    if dy is None:
        return (None,)
    if torch.is_grad_enabled():
        return (2.0 * F.relu(x) * dy.to(dtype=x.dtype),)
    return (_relu2_backward_op(x, dy.to(dtype=x.dtype).contiguous()),)


torch.library.register_autograd(
    _relu2_forward_op, _relu2_backward, setup_context=_relu2_setup_context
)


def relu2(x: torch.Tensor) -> torch.Tensor:
    """Return ``relu(x) ** 2``, using a fused Ascend kernel when available."""
    if _relu2_supported(x):
        return _relu2_forward_op(x)
    return F.relu(x).square()


__all__ = ["relu2"]
