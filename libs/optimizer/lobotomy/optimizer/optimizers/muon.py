"""Muon optimizer with Newton-Schulz orthogonalized momentum."""

from __future__ import annotations

from typing import Any

import torch
from torch.optim.optimizer import Optimizer

from ..algorithms.muon import (
    MuonAdjustLRStrategy,
    normalize_muon_adjust_lr,
)
from ..algorithms.muon import (
    init_muon_param_state as _init_muon_param_state,
)
from ..algorithms.muon import (
    normalize_muon_param_groups as _validate_muon_param_groups,
)
from ..algorithms.newton_schulz import zeropower_via_newtonschulz5
from ..algorithms.orthogonalization import (
    OrthogonalizationMethod,
    OrthogonalizationRequest,
    normalize_orthogonalization_method,
    orthogonalize,
    orthogonalize_grouped,
    validate_ns_steps,
)
from ..algorithms.weight_decay import (
    WeightDecayMode,
    apply_decay,
    apply_decay_foreach,
    hyperball_radius,
    hyperball_update_foreach,
    normalize_weight_decay_mode,
    with_hyperball,
)
from ..runtime.batching import batch_by, tensor_update_key
from ..runtime.distributed import get_local_tensor
from ..runtime.step import with_closure
from .skip_step import SkipStepOptimizer


def _apply_muon_decay(
    p: torch.Tensor,
    *,
    lr: float,
    lr_eff: float,
    weight_decay: float,
    weight_decay_mode: WeightDecayMode,
    step_factor: float | torch.Tensor = 1.0,
) -> None:
    """Apply raw-LR AdamW decay or effective-step-size AdamC decay."""
    decay_lr = lr_eff if weight_decay_mode == "adamc" else lr
    apply_decay(
        p,
        mode=weight_decay_mode,
        lr=decay_lr,
        weight_decay=weight_decay,
        step_factor=step_factor,
    )


def _apply_muon_decay_foreach(
    params: list[torch.Tensor],
    *,
    lr: float,
    lr_eff: float,
    weight_decay: float,
    weight_decay_mode: WeightDecayMode,
) -> None:
    """Multi-tensor :func:`_apply_muon_decay` for accepted steps."""
    decay_lr = lr_eff if weight_decay_mode == "adamc" else lr
    apply_decay_foreach(
        params,
        mode=weight_decay_mode,
        lr=decay_lr,
        weight_decay=weight_decay,
    )


@with_hyperball
def muon_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    mu: float,
    nesterov: bool,
    ns_steps: int,
    epsilon: float,
    ns_method: OrthogonalizationMethod,
    momentum_buffer: torch.Tensor,
    step_factor: float | torch.Tensor,
    lr_adjust_ratio: float = 1.0,
    weight_decay_mode: WeightDecayMode = "adamw",
):
    """Per-parameter Muon update with orthogonalized momentum.

    Applies the selected weight-decay mode and Newton-Schulz orthogonalized
    momentum. ``step_factor`` (1.0 or 0.0) controls whether the step proceeds
    (used for skip-step logic).
    """
    buf = momentum_buffer
    # A rejected functional step must leave momentum unchanged as well as p.
    buf.mul_(1 - step_factor * (1 - mu)).add_(grad * step_factor)
    d = grad.add(buf, alpha=mu) if nesterov else buf

    u = orthogonalize(
        d,
        zeropower_via_newtonschulz5,
        steps=ns_steps,
        eps=epsilon,
        method=ns_method,
    )

    lr_eff = lr * lr_adjust_ratio
    # Moonlight/AdamW decay uses the raw group LR. AdamC squares the actual
    # parameter-update step size, including Muon's shape adjustment.
    _apply_muon_decay(
        p,
        lr=lr,
        lr_eff=lr_eff,
        weight_decay=weight_decay,
        weight_decay_mode=weight_decay_mode,
        step_factor=step_factor,
    )
    p.add_(u, alpha=-step_factor * lr_eff)


def muon_adamw_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    moment1_ema: torch.Tensor,
    moment2_ema: torch.Tensor,
    step: int,
    step_factor: float | torch.Tensor,
    weight_decay_mode: WeightDecayMode = "adamw",
):
    """Per-parameter AdamW update for non-matrix params in Muon optimizers."""
    from .adamw import adamw_step

    adamw_step(
        p,
        grad,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        moment1_ema=moment1_ema,
        moment2_ema=moment2_ema,
        step=step,
        step_factor=step_factor,
        weight_decay_mode=weight_decay_mode,
    )


@with_hyperball
def muon_adamw_step_foreach(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    moment1_ema: list[torch.Tensor],
    moment2_ema: list[torch.Tensor],
    step: int,
    weight_decay_mode: WeightDecayMode = "adamw",
) -> None:
    """Multi-tensor :func:`muon_adamw_step` for accepted steps."""
    from .adamw import adamw_step_foreach

    adamw_step_foreach(
        params,
        grads,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        moment1_ema=moment1_ema,
        moment2_ema=moment2_ema,
        step=step,
        weight_decay_mode=weight_decay_mode,
    )


def _muon_momentum_batch_key(entry) -> tuple:
    """Batch key for the momentum update of one Muon-routed parameter."""
    p, state = entry
    return tensor_update_key(
        get_local_tensor(state["momentum_buffer"]),
        get_local_tensor(p.grad),
    )


def _muon_adamw_batch_key(entry) -> tuple:
    """Batch key for the AdamW update of one AdamW-routed Muon parameter."""
    p, state = entry
    return tensor_update_key(
        get_local_tensor(p),
        get_local_tensor(p.grad),
        get_local_tensor(state["moment1_ema"]),
        get_local_tensor(state["moment2_ema"]),
    ) + (state.get("_step", 0),)


def _muon_update_batch_key(entry) -> tuple:
    """Batch key for the decay + parameter update of one orthogonalized update."""
    direction, (p, lr_adjust_ratio, group, _original) = entry
    return tensor_update_key(p, direction) + (id(group), lr_adjust_ratio)


def _run_muon_optimizer_step(optimizer) -> None:
    """Run the shared conventional Muon/AdamW parameter update.

    Momentum and AdamW updates run in multi-tensor batches (entries share a
    batch only when their step count, dtypes, and devices match).
    Orthogonalization is grouped separately in
    :func:`~lobotomy.optimizer.algorithms.orthogonalization.orthogonalize_grouped`, including
    Hyperball updates. Batched low-precision matrix products may round
    differently from single-matrix products. Hyperball retains each matrix's
    saved radius and uses the raw group learning rate for projection.
    """
    _validate_muon_param_groups(optimizer.param_groups)
    requests: list[OrthogonalizationRequest] = []
    updates: list[tuple[torch.Tensor, float, dict]] = []

    for group in optimizer.param_groups:
        entries = []
        for p in group["params"]:
            if p.grad is None:
                continue
            if len(optimizer.state[p]) == 0:
                optimizer._init_state(p, group)
            state = optimizer.state[p]
            if group["weight_decay_mode"] == "hyperball":
                hyperball_radius(p, state, "hyperball")
            entries.append((p, state))
        if not entries:
            continue

        if group["algorithm"] == "muon":
            for batch in batch_by(entries, key=_muon_momentum_batch_key):
                momentums: list[torch.Tensor] = []
                grads: list[torch.Tensor] = []
                for p, state in batch:
                    momentum = get_local_tensor(state["momentum_buffer"])
                    grad = get_local_tensor(p.grad).detach()
                    grads.append(grad if grad.dtype == momentum.dtype else grad.to(momentum.dtype))
                    momentums.append(momentum)
                if group["weight_decay_mode"] == "hyperball" and momentums[0].dtype in (
                    torch.float16,
                    torch.bfloat16,
                ):
                    # Some foreach backends round low-precision scalar factors
                    # differently. Preserve the original stored momentum exactly;
                    # the expensive orthogonalization is still batched below.
                    for momentum, grad in zip(momentums, grads):
                        momentum.mul_(1 - (1 - group["mu"])).add_(grad)
                    sources = (
                        [
                            grad.add(momentum, alpha=group["mu"])
                            for grad, momentum in zip(grads, momentums)
                        ]
                        if group["nesterov"]
                        else momentums
                    )
                else:
                    torch._foreach_mul_(momentums, group["mu"])
                    torch._foreach_add_(momentums, grads)
                    sources = (
                        torch._foreach_add(grads, momentums, alpha=group["mu"])
                        if group["nesterov"]
                        else momentums
                    )
                for (p, state), source in zip(batch, sources):
                    requests.append(
                        OrthogonalizationRequest(
                            source=source,
                            reference=p,
                            steps=group["ns_steps"],
                            eps=group["epsilon"],
                        )
                    )
                    # Keep the original parameter: DTensor (FSDP) hyperball
                    # updates run on local shards but need the owning DTensor
                    # for global norms and state lookup.
                    updates.append((get_local_tensor(p), state["lr_adjust_ratio"], group, p))
            continue

        for batch in batch_by(entries, key=_muon_adamw_batch_key):
            params: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            moment1_ema: list[torch.Tensor] = []
            moment2_ema: list[torch.Tensor] = []
            states: list[dict] = []
            for p, state in batch:
                state["_step"] = state.get("_step", 0)
                params.append(get_local_tensor(p))
                grads.append(get_local_tensor(p.grad).detach())
                moment1_ema.append(get_local_tensor(state["moment1_ema"]))
                moment2_ema.append(get_local_tensor(state["moment2_ema"]))
                states.append(state)
            muon_adamw_step_foreach(
                params,
                grads,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                betas=group["betas"],
                eps=group["epsilon"],
                moment1_ema=moment1_ema,
                moment2_ema=moment2_ema,
                step=states[0]["_step"],
                weight_decay_mode=group["weight_decay_mode"],
                hyperball_radius=[state.get("hyperball_radius") for state in states],
                hyperball_references=[p for p, _ in batch],
            )
            for state in states:
                state["_step"] += 1

    directions = orthogonalize_grouped(
        requests,
        method=optimizer.ns_method,
        device_mesh=optimizer.distributed_mesh,
        single_fn=orthogonalize,
        batched_fn=zeropower_via_newtonschulz5,
    )
    for batch in batch_by(list(zip(directions, updates)), key=_muon_update_batch_key):
        direction_list = [item[0] for item in batch]
        params = [item[1][0] for item in batch]
        references = [item[1][3] for item in batch]
        lr_adjust_ratio = batch[0][1][1]
        group = batch[0][1][2]
        if group["weight_decay_mode"] == "hyperball":
            # Hyperball normalizes each direction and uses the raw group LR.
            # Reuse batched momentum/orthogonalization without constructing a
            # dummy parameter and running the single-tensor optimizer on it.
            # Local shards keep the batched path; DTensor-backed entries
            # reduce their norms across FSDP shards via ``references``.
            hyperball_update_foreach(
                params,
                direction_list,
                lr=group["lr"],
                radii=[optimizer.state[original]["hyperball_radius"] for original in references],
                references=references,
            )
            continue
        effective_lr = group["lr"] * lr_adjust_ratio
        _apply_muon_decay_foreach(
            params,
            lr=group["lr"],
            lr_eff=effective_lr,
            weight_decay=group["weight_decay"],
            weight_decay_mode=group["weight_decay_mode"],
        )
        torch._foreach_add_(params, direction_list, alpha=-effective_lr)


class Muon(Optimizer):
    """Muon optimizer with Newton-Schulz orthogonalized momentum.

    Muon orthogonalizes momentum using Newton-Schulz iteration before applying updates.
    Non-matrix parameters (1D, 3D, etc.) are automatically routed to AdamW.

    The default AdamW-style decay uses the raw group learning rate, following
    Moonlight (arXiv:2502.16982, Eq. 4). AdamC mode instead squares the
    shape-adjusted parameter-update step size.

    Args:
        params: Parameter groups or iterable of parameters.
        lr: Learning rate (default: 0.02).
        mu: Momentum coefficient (default: 0.95).
        nesterov: Whether to use Nesterov momentum (default: False).
        ns_steps: Number of Newton-Schulz iterations (default: 5).
        epsilon: Small constant for numerical stability (default: 1e-8).
        adjust_lr: Learning rate adjustment strategy. Options:
            - "rms_norm": Scale by 0.2 * sqrt(max(fan_out, fan_in))
            - "spectral_norm": Scale by sqrt(fan_out / fan_in)
            - None: No adjustment
        betas: AdamW beta parameters for non-matrix params (default: (0.9, 0.95)).
        weight_decay: Weight decay coefficient applied to all params (default: 0.1).
        weight_decay_mode: ``"adamw"`` for conventional decoupled decay or
            ``"adamc"`` for decay scaled by the squared update step.
        ns_method: Newton-Schulz method ("gram" or "standard", default: "gram").
        distributed_mesh: Optional device mesh for distributed training.
            When parameters are DTensors, the optimizer uses this mesh to
            gather shards for Newton-Schulz and redistribute after. If None,
            DTensor handling is still supported but uses the mesh from the
            parameters themselves.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        mu: float = 0.95,
        nesterov: bool = False,
        ns_steps: int = 5,
        epsilon: float = 1e-8,
        adjust_lr: str | MuonAdjustLRStrategy | None = MuonAdjustLRStrategy.rms_norm,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.1,
        ns_method: OrthogonalizationMethod = "gram",
        distributed_mesh: Any | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
    ):
        if lr < 0.0:
            raise ValueError(f"lr must be >= 0, got {lr}.")
        if mu < 0.0:
            raise ValueError(f"mu must be >= 0, got {mu}.")
        validate_ns_steps(ns_steps)
        adjust_lr = normalize_muon_adjust_lr(adjust_lr)
        weight_decay_mode = normalize_weight_decay_mode(weight_decay_mode)
        self.distributed_mesh = distributed_mesh
        self.ns_method = normalize_orthogonalization_method(ns_method)
        defaults = dict(
            lr=lr,
            mu=mu,
            nesterov=nesterov,
            ns_steps=ns_steps,
            epsilon=epsilon,
            adjust_lr=adjust_lr,
            betas=betas,
            weight_decay=weight_decay,
            weight_decay_mode=weight_decay_mode,
        )
        super().__init__(params, defaults)
        _validate_muon_param_groups(self.param_groups)

    def _init_state(self, p: torch.Tensor, group: dict) -> None:
        _init_muon_param_state(self.state[p], p, group)

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        _run_muon_optimizer_step(self)


class SkipStepMuon(SkipStepOptimizer):
    """Muon with loss-spike step skipping.

    Same as Muon but skips updates when the loss or gradient norm
    spikes beyond `sigma_factor` standard deviations from the rolling mean.

    Args:
        params: Parameter groups with optional "algorithm" key ("muon" or "adamw").
        lr: Learning rate (default: 0.02).
        mu: Momentum coefficient (default: 0.95).
        nesterov: Whether to use Nesterov momentum (default: False).
        ns_steps: Number of Newton-Schulz iterations (default: 5).
        epsilon: Small constant for numerical stability (default: 1e-8).
        adjust_lr: Learning rate adjustment strategy for Muon params.
        betas: AdamW beta parameters for non-matrix params (default: (0.9, 0.95)).
        weight_decay: Weight decay coefficient applied to all params (default: 0.1).
        weight_decay_mode: ``"adamw"`` for conventional decoupled decay or
            ``"adamc"`` for decay scaled by the squared update step.
        ns_method: Newton-Schulz method ("gram" or "standard", default: "gram").
        distributed_mesh: Optional device mesh for distributed training.
            See Muon for details.
        rolling_interval_length: Window size for step-skip statistics (default: 128).
        sigma_factor: Standard deviations for spike detection (default: 6).
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        mu: float = 0.95,
        nesterov: bool = False,
        ns_steps: int = 5,
        epsilon: float = 1e-8,
        adjust_lr: str | MuonAdjustLRStrategy | None = MuonAdjustLRStrategy.rms_norm,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.1,
        ns_method: OrthogonalizationMethod = "gram",
        distributed_mesh: Any | None = None,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
        weight_decay_mode: WeightDecayMode = "adamw",
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"lr must be >= 0, got {lr}.")
        if mu < 0.0:
            raise ValueError(f"mu must be >= 0, got {mu}.")
        validate_ns_steps(ns_steps)
        adjust_lr = normalize_muon_adjust_lr(adjust_lr)
        weight_decay_mode = normalize_weight_decay_mode(weight_decay_mode)
        self.distributed_mesh = distributed_mesh
        self.ns_method = normalize_orthogonalization_method(ns_method)
        defaults = dict(
            lr=lr,
            mu=mu,
            nesterov=nesterov,
            ns_steps=ns_steps,
            epsilon=epsilon,
            adjust_lr=adjust_lr,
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
        _validate_muon_param_groups(self.param_groups)

    def _init_state(self, p: torch.Tensor, group: dict) -> None:
        _init_muon_param_state(self.state[p], p, group)

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        if self._skip_decision:
            return
        _run_muon_optimizer_step(self)
