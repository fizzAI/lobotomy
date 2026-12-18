"""Lion optimizer (Google, 2023) and skip-step variant."""

from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer

from ..algorithms.weight_decay import (
    WeightDecayMode,
    apply_decay,
    apply_decay_foreach,
    hyperball_radius,
    normalize_weight_decay_groups,
    normalize_weight_decay_mode,
    with_hyperball,
)
from ..runtime.batching import batch_by, tensor_update_key
from ..runtime.distributed import get_local_tensor
from ..runtime.step import with_closure
from .skip_step import SkipStepOptimizer


@with_hyperball
def lion_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    moment1_ema: torch.Tensor,
    betas: tuple[float, float],
    step_factor: float | torch.Tensor,
    weight_decay_mode: WeightDecayMode = "adamw",
):
    beta1, beta2 = betas
    apply_decay(
        p,
        mode=weight_decay_mode,
        lr=lr,
        weight_decay=weight_decay,
        step_factor=step_factor,
    )
    # update = sign(beta1 * moment1_ema + (1 - beta1) * grad)
    # One allocation via .mul() (out-of-place) + in-place .add_().
    update = moment1_ema.mul(beta1).add_(grad, alpha=1 - beta1)
    update.mul_(step_factor).sign_()
    p.add_(update, alpha=-lr)
    moment1_ema.mul_(1 - step_factor * (1 - beta2)).add_(step_factor * grad, alpha=1 - beta2)


@with_hyperball
def lion_step_foreach(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    *,
    lr: float,
    weight_decay: float,
    moment1_ema: list[torch.Tensor],
    betas: tuple[float, float],
    weight_decay_mode: WeightDecayMode = "adamw",
) -> None:
    """Multi-tensor :func:`lion_step` for accepted (``step_factor == 1``) steps.

    Every list must line up parameter-to-state entry-by-entry and share one
    device and dtype within the list. Grads are cast to their moment's dtype.
    """
    beta1, beta2 = betas
    step_factor = 1.0
    apply_decay_foreach(
        params,
        mode=weight_decay_mode,
        lr=lr,
        weight_decay=weight_decay,
    )
    grads = [
        grad if grad.dtype == moment1.dtype else grad.to(moment1.dtype)
        for grad, moment1 in zip(grads, moment1_ema)
    ]
    # update = sign(beta1 * moment1_ema + (1 - beta1) * grad)
    updates = torch._foreach_mul(moment1_ema, beta1)
    torch._foreach_add_(updates, grads, alpha=1 - beta1)
    torch._foreach_sign_(updates)
    torch._foreach_add_(params, updates, alpha=-lr)
    # Same scalars as the single-tensor path so accepted steps stay
    # bit-identical.
    torch._foreach_mul_(moment1_ema, 1 - step_factor * (1 - beta2))
    torch._foreach_add_(moment1_ema, grads, alpha=1 - beta2)


def _lion_defaults(
    *,
    lr: float,
    betas: tuple[float, float],
    weight_decay: float,
    weight_decay_mode: WeightDecayMode,
) -> dict:
    """Validate Lion hyperparameters and build checkpoint-safe defaults."""
    if lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}.")
    if not all(0.0 <= beta <= 1.0 for beta in betas):
        raise ValueError(f"betas must be in [0, 1], got {betas}.")
    return {
        "lr": lr,
        "betas": betas,
        "weight_decay": weight_decay,
        "weight_decay_mode": normalize_weight_decay_mode(weight_decay_mode),
    }


def _lion_batch_key(entry) -> tuple:
    """Batch key: everything the multi-tensor Lion update shares per entry."""
    param, grad, moment1, _state = entry
    return tensor_update_key(param, grad, moment1)


def _run_lion_optimizer_step(optimizer) -> None:
    """Run the parameter loop shared by vanilla and skip-step Lion.

    Parameters are updated in multi-tensor batches; entries only share a
    batch when their dtypes and devices match, so the update is bit-identical
    to running :func:`lion_step` per parameter.
    """
    normalize_weight_decay_groups(optimizer.param_groups)
    for group in optimizer.param_groups:
        entries = []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = optimizer.state[p]
            if len(state) == 0:
                state["moment1_ema"] = torch.zeros_like(p)
            if group["weight_decay_mode"] == "hyperball":
                radius = hyperball_radius(p, state, "hyperball")
                lion_step(
                    p,
                    p.grad,
                    lr=group["lr"],
                    betas=group["betas"],
                    weight_decay=group["weight_decay"],
                    weight_decay_mode="hyperball",
                    step_factor=1.0,
                    hyperball_radius=radius,
                    moment1_ema=state["moment1_ema"],
                )
                continue
            entries.append(
                (
                    get_local_tensor(p),
                    get_local_tensor(p.grad),
                    get_local_tensor(state["moment1_ema"]),
                    state,
                )
            )
        for batch in batch_by(entries, key=_lion_batch_key):
            params, grads, moment1_ema, _states = zip(*batch)
            lion_step_foreach(
                list(params),
                list(grads),
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                moment1_ema=list(moment1_ema),
                betas=group["betas"],
                weight_decay_mode=group["weight_decay_mode"],
            )


class Lion(Optimizer):
    """Lion optimizer with selectable AdamW or AdamC weight decay."""

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
        weight_decay_mode: WeightDecayMode = "adamw",
    ):
        defaults = _lion_defaults(
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            weight_decay_mode=weight_decay_mode,
        )
        super().__init__(params, defaults)
        normalize_weight_decay_groups(self.param_groups)

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        _run_lion_optimizer_step(self)


class SkipStepLion(SkipStepOptimizer):
    """Lion with loss-spike step skipping and selectable weight decay."""

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
        weight_decay_mode: WeightDecayMode = "adamw",
    ) -> None:
        defaults = _lion_defaults(
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            weight_decay_mode=weight_decay_mode,
        )
        super().__init__(
            params,
            defaults,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
        )
        normalize_weight_decay_groups(self.param_groups)

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        if self._skip_decision:
            return
        _run_lion_optimizer_step(self)
