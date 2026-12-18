"""Shared Adam moment and update-direction operations."""

from __future__ import annotations

import math
from collections.abc import MutableMapping
from typing import Union

import torch

StepFactor = Union[float, torch.Tensor]


def init_adam_state(
    state: MutableMapping[str, object],
    p: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    step_key: str | None = None,
) -> None:
    """Initialize Adam moments and, optionally, a one-based step counter."""
    state["moment1_ema"] = torch.zeros_like(p, dtype=dtype)
    state["moment2_ema"] = torch.zeros_like(p, dtype=dtype)
    if step_key is not None:
        state[step_key] = 0


def update_adam_moments(
    grad: torch.Tensor,
    moment1_ema: torch.Tensor,
    moment2_ema: torch.Tensor,
    betas: tuple[float, float],
    *,
    step_factor: StepFactor = 1.0,
) -> torch.Tensor:
    """Update Adam moments and return ``grad`` in the state-buffer dtype.

    ``step_factor`` supports the optimizer's accepted/rejected-step convention:
    one advances the moments and zero leaves them unchanged.
    """
    beta1, beta2 = betas
    if grad.dtype != moment1_ema.dtype:
        grad = grad.type_as(moment1_ema)
    moment1_ema.lerp_(grad, step_factor * (1 - beta1))
    if isinstance(step_factor, (int, float)) and step_factor == 1.0:
        moment2_ema.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        return grad
    moment2_ema.mul_(1 - step_factor * (1 - beta2))
    moment2_ema.add_(step_factor * grad * grad, alpha=1 - beta2)
    return grad


def adam_bias_corrections(
    betas: tuple[float, float],
    step: int,
) -> tuple[float, float]:
    """Return Adam bias corrections for a one-based parameter step."""
    if step < 1:
        raise ValueError(f"Adam step must be one-based and >= 1, got {step}.")
    beta1, beta2 = betas
    return 1 - beta1**step, 1 - beta2**step


def adam_denominator(
    moment2_ema: torch.Tensor,
    *,
    beta2: float,
    step: int,
    eps: float,
) -> torch.Tensor:
    """Compute Adam's bias-corrected denominator without mutating its state."""
    if step < 1:
        raise ValueError(f"Adam step must be one-based and >= 1, got {step}.")
    bias_correction2 = 1 - beta2**step
    return moment2_ema.sqrt().div_(math.sqrt(bias_correction2)).add_(eps)


def adam_direction(
    moment1_ema: torch.Tensor,
    moment2_ema: torch.Tensor,
    *,
    betas: tuple[float, float],
    step: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the bias-corrected Adam direction and its denominator."""
    bias_correction1, _ = adam_bias_corrections(betas, step)
    denom = adam_denominator(
        moment2_ema,
        beta2=betas[1],
        step=step,
        eps=eps,
    )
    return moment1_ema.div(bias_correction1).div_(denom), denom


def apply_adam_update(
    target: torch.Tensor,
    moment1_ema: torch.Tensor,
    moment2_ema: torch.Tensor,
    *,
    betas: tuple[float, float],
    step: int,
    eps: float,
    step_size: StepFactor,
) -> torch.Tensor:
    """Apply a bias-corrected Adam direction without materializing it."""
    bias_correction1, _ = adam_bias_corrections(betas, step)
    denom = adam_denominator(
        moment2_ema,
        beta2=betas[1],
        step=step,
        eps=eps,
    )
    target.addcdiv_(moment1_ema, denom, value=-(step_size / bias_correction1))
    return denom


def update_adam_moments_foreach(
    grads: list[torch.Tensor],
    moment1_ema: list[torch.Tensor],
    moment2_ema: list[torch.Tensor],
    betas: tuple[float, float],
) -> list[torch.Tensor]:
    """Multi-tensor :func:`update_adam_moments` for accepted steps.

    Mirrors the ``step_factor == 1`` fast path exactly. Each grad is cast to
    its moment's dtype; moments must otherwise share one device and dtype.
    """
    beta1, beta2 = betas
    if not grads:
        return []
    grads = [
        grad if grad.dtype == moment1.dtype else grad.to(moment1.dtype)
        for grad, moment1 in zip(grads, moment1_ema)
    ]
    torch._foreach_lerp_(moment1_ema, grads, 1 - beta1)
    torch._foreach_mul_(moment2_ema, beta2)
    torch._foreach_addcmul_(moment2_ema, grads, grads, 1 - beta2)
    return grads


def adam_denominator_foreach(
    moment2_ema: list[torch.Tensor],
    *,
    beta2: float,
    step: int,
    eps: float,
) -> list[torch.Tensor]:
    """Multi-tensor :func:`adam_denominator`, one denominator per moment."""
    if step < 1:
        raise ValueError(f"Adam step must be one-based and >= 1, got {step}.")
    if not moment2_ema:
        return []
    bias_correction2 = 1 - beta2**step
    denominators = torch._foreach_sqrt(moment2_ema)
    torch._foreach_div_(denominators, math.sqrt(bias_correction2))
    torch._foreach_add_(denominators, eps)
    return denominators


def apply_adam_update_foreach(
    target: list[torch.Tensor],
    moment1_ema: list[torch.Tensor],
    moment2_ema: list[torch.Tensor],
    *,
    betas: tuple[float, float],
    step: int,
    eps: float,
    step_size: float,
) -> list[torch.Tensor]:
    """Multi-tensor :func:`apply_adam_update`; returns the denominators used.

    Moment operands are cast to their target's dtype exactly as single-tensor
    type promotion does when moments are stored narrower than the parameter.
    """
    bias_correction1, _ = adam_bias_corrections(betas, step)
    denominators = adam_denominator_foreach(moment2_ema, beta2=betas[1], step=step, eps=eps)
    first = _cast_to_targets(moment1_ema, target)
    second = _cast_to_targets(denominators, target)
    torch._foreach_addcdiv_(target, first, second, -(step_size / bias_correction1))
    return denominators


def _cast_to_targets(
    sources: list[torch.Tensor], targets: list[torch.Tensor]
) -> list[torch.Tensor]:
    """Cast each source to its target's dtype where they differ."""
    return [
        source if source.dtype == target.dtype else source.to(target.dtype)
        for source, target in zip(sources, targets)
    ]
