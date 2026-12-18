"""AdamW optimizer and skip-step variant."""

from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer

from ..algorithms.adam import (
    apply_adam_update,
    apply_adam_update_foreach,
    init_adam_state,
    update_adam_moments,
    update_adam_moments_foreach,
)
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
def adamw_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    moment1_ema: torch.Tensor,
    moment2_ema: torch.Tensor,
    step: int,
    step_factor: float | torch.Tensor,
    weight_decay_mode: WeightDecayMode = "adamw",
):
    apply_decay(
        p,
        mode=weight_decay_mode,
        lr=lr,
        weight_decay=weight_decay,
        step_factor=step_factor,
    )
    update_adam_moments(
        grad,
        moment1_ema,
        moment2_ema,
        betas,
        step_factor=step_factor,
    )
    parameter_step = step + 1
    apply_adam_update(
        p,
        moment1_ema,
        moment2_ema,
        betas=betas,
        step=parameter_step,
        eps=eps,
        step_size=lr * step_factor,
    )


@with_hyperball
def adamw_step_foreach(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    moment1_ema: list[torch.Tensor],
    moment2_ema: list[torch.Tensor],
    step: int,
    weight_decay_mode: WeightDecayMode = "adamw",
) -> None:
    """Multi-tensor :func:`adamw_step` for accepted (``step_factor == 1``) steps.

    Every list must line up parameter-to-state entry-by-entry and share one
    device and dtype within the list; moments may be narrower than their
    parameters, as on the single-tensor path. ``step`` is the shared
    zero-based step count of every entry, and callers advance it afterwards.
    """
    apply_decay_foreach(
        params,
        mode=weight_decay_mode,
        lr=lr,
        weight_decay=weight_decay,
    )
    update_adam_moments_foreach(grads, moment1_ema, moment2_ema, betas)
    apply_adam_update_foreach(
        params,
        moment1_ema,
        moment2_ema,
        betas=betas,
        step=step + 1,
        eps=eps,
        step_size=lr,
    )


def _adamw_defaults(
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    weight_decay_mode: WeightDecayMode,
) -> dict:
    """Validate AdamW hyperparameters and build checkpoint-safe defaults."""
    if lr < 0.0:
        raise ValueError(f"lr must be >= 0, got {lr}.")
    if not all(0.0 <= beta < 1.0 for beta in betas):
        raise ValueError(f"betas must be in [0, 1), got {betas}.")
    return dict(
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        weight_decay_mode=normalize_weight_decay_mode(weight_decay_mode),
    )


def _adam_batch_key(entry) -> tuple:
    """Batch key: everything the multi-tensor AdamW update shares per entry."""
    param, grad, moment1, moment2, state = entry
    return tensor_update_key(param, grad, moment1, moment2) + (state["step"],)


def _run_adamw_optimizer_step(optimizer) -> None:
    """Run the parameter loop shared by vanilla and skip-step AdamW.

    Parameters are updated in multi-tensor batches; entries only share a
    batch when their step count, dtypes, and devices match, so the update is
    bit-identical to running :func:`adamw_step` per parameter.
    """
    for group in optimizer.param_groups:
        entries = []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = optimizer.state[p]
            if len(state) == 0:
                init_adam_state(
                    state,
                    p,
                    dtype=optimizer.dtype,
                    step_key="step",
                )
            if group["weight_decay_mode"] == "hyperball":
                radius = hyperball_radius(p, state, "hyperball")
                adamw_step(
                    p,
                    p.grad,
                    lr=group["lr"],
                    betas=group["betas"],
                    weight_decay=group["weight_decay"],
                    weight_decay_mode="hyperball",
                    step_factor=1.0,
                    hyperball_radius=radius,
                    moment1_ema=state["moment1_ema"],
                    moment2_ema=state["moment2_ema"],
                    step=state["step"],
                    eps=group["eps"],
                )
                state["step"] += 1
                continue
            entries.append(
                (
                    get_local_tensor(p),
                    get_local_tensor(p.grad),
                    get_local_tensor(state["moment1_ema"]),
                    get_local_tensor(state["moment2_ema"]),
                    state,
                )
            )
        for batch in batch_by(entries, key=_adam_batch_key):
            params, grads, moment1_ema, moment2_ema, states = zip(*batch)
            adamw_step_foreach(
                list(params),
                list(grads),
                lr=group["lr"],
                betas=group["betas"],
                eps=group["eps"],
                weight_decay=group["weight_decay"],
                moment1_ema=list(moment1_ema),
                moment2_ema=list(moment2_ema),
                step=states[0]["step"],
                weight_decay_mode=group["weight_decay_mode"],
            )
            for state in states:
                state["step"] += 1


class AdamW(Optimizer):
    """AdamW with selectable AdamW or AdamC weight decay."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        dtype: torch.dtype | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
    ) -> None:
        defaults = _adamw_defaults(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            weight_decay_mode=weight_decay_mode,
        )
        super().__init__(params, defaults)
        normalize_weight_decay_groups(self.param_groups)
        self.dtype = dtype

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        normalize_weight_decay_groups(self.param_groups)
        _run_adamw_optimizer_step(self)


class SkipStepAdamW(SkipStepOptimizer):
    """AdamW with loss-spike step skipping.

    Set ``weight_decay_mode="adamc"`` to scale decay by ``lr**2`` instead of
    the default AdamW rule's ``lr``.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
        dtype: torch.dtype | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
    ) -> None:
        defaults = _adamw_defaults(
            lr=lr,
            betas=betas,
            eps=eps,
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
        self.dtype = dtype

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        normalize_weight_decay_groups(self.param_groups)
        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        if self._skip_decision:
            return
        _run_adamw_optimizer_step(self)
