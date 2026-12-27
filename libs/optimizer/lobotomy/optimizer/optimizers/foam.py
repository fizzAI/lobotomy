"""FOAM optimizer for matrix parameters with optional AdamW auxiliary groups."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from torch.optim.optimizer import Optimizer

from ..algorithms.foam import (
    FoamMode,
    foam_step,
    foam_step_batched,
    init_foam_state,
    normalize_foam_mode,
)
from ..algorithms.weight_decay import (
    WeightDecayMode,
    normalize_weight_decay_groups,
    normalize_weight_decay_mode,
)
from ..runtime.distributed import get_local_tensor, is_dtensor
from ..runtime.step import with_closure
from .adamw import _run_adamw_optimizer_step
from .skip_step import SkipStepOptimizer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..algorithms.adam import StepFactor


def _validate_betas(betas: tuple[float, float]) -> None:
    if len(betas) != 2 or not all(0.0 <= beta < 1.0 for beta in betas):
        raise ValueError(f"betas must contain two values in [0, 1), got {betas}.")


def _resolve_refresh_column_moments(mode: FoamMode, value: bool | None) -> bool:
    if value is None:
        return mode == "foam"
    if not isinstance(value, bool):
        raise TypeError("refresh_column_moments must be a boolean.")
    if value and mode != "foam":
        raise ValueError("refresh_column_moments is only supported for mode='foam'")
    return value


def _ensure_foam_group_defaults(optimizer: Optimizer) -> None:
    for group in optimizer.param_groups:
        mode = group.setdefault("mode", "foam")
        group.setdefault("correct_trace_bias", True)
        group.setdefault(
            "refresh_column_moments",
            _resolve_refresh_column_moments(normalize_foam_mode(mode), None),
        )


def _validate_foam_group(group: Mapping[str, Any]) -> None:
    lr = group["lr"]
    if not math.isfinite(lr) or lr < 0.0:
        raise ValueError(f"lr must be finite and >= 0, got {lr}.")
    _validate_betas(group["betas"])
    eps = group["eps"]
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps}.")
    weight_decay = group["weight_decay"]
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay}.")
    frequency = group["precondition_frequency"]
    if isinstance(frequency, bool) or not isinstance(frequency, int):
        raise TypeError("precondition_frequency must be an integer.")
    if frequency < 1:
        raise ValueError("precondition_frequency must be >= 1.")
    tolerance = group["tolerance"]
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance}.")
    mode = normalize_foam_mode(group.get("mode", "foam"))
    correct_trace_bias = group.get("correct_trace_bias", True)
    if not isinstance(correct_trace_bias, bool):
        raise TypeError("correct_trace_bias must be a boolean.")
    refresh_column_moments = group.get("refresh_column_moments", mode == "foam")
    if not isinstance(refresh_column_moments, bool):
        raise TypeError("refresh_column_moments must be a boolean.")
    if refresh_column_moments and mode != "foam":
        raise ValueError("refresh_column_moments is only supported for mode='foam'")
    algorithm = group.get("algorithm", "foam")
    if algorithm not in ("foam", "adamw"):
        raise ValueError(f"Unsupported FOAM group algorithm: {algorithm!r}")


def _validate_foam_parameters(params) -> None:
    for p in params:
        if is_dtensor(p):
            raise NotImplementedError(
                "FOAM requires full local matrix parameters; DTensors are unsupported."
            )
        if p.ndim != 2:
            raise ValueError(
                f"Matrix-only FOAM requires every parameter to be 2D, got shape {tuple(p.shape)}."
            )
        if not p.is_floating_point():
            raise TypeError("FOAM parameters must have floating-point dtypes.")
        if p.numel() == 0:
            raise ValueError("FOAM requires nonempty matrix parameters.")


def _validate_adamw_parameters(params) -> None:
    for p in params:
        if is_dtensor(p):
            raise NotImplementedError(
                "FOAM requires full local parameters; DTensors are unsupported."
            )
        if not p.is_floating_point():
            raise TypeError("Auxiliary AdamW parameters must have floating-point dtypes.")
        if p.numel() == 0:
            raise ValueError("Auxiliary AdamW requires nonempty parameters.")


def _validate_routed_parameters(param_groups) -> None:
    for group in param_groups:
        algorithm = group.setdefault("algorithm", "foam")
        if algorithm == "foam":
            _validate_foam_parameters(group["params"])
        elif algorithm == "adamw":
            _validate_adamw_parameters(group["params"])
        else:
            raise ValueError(f"Unsupported FOAM group algorithm: {algorithm!r}")


def _foam_defaults(
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    precondition_frequency: int,
    tolerance: float,
    weight_decay_mode: WeightDecayMode,
    mode: FoamMode,
    correct_trace_bias: bool = True,
    refresh_column_moments: bool | None = None,
) -> dict[str, Any]:
    normalized_mode = normalize_foam_mode(mode)
    defaults = {
        "lr": lr,
        "betas": betas,
        "eps": eps,
        "weight_decay": weight_decay,
        "precondition_frequency": precondition_frequency,
        "tolerance": tolerance,
        "weight_decay_mode": normalize_weight_decay_mode(weight_decay_mode),
        "mode": normalized_mode,
        "correct_trace_bias": correct_trace_bias,
        "refresh_column_moments": _resolve_refresh_column_moments(
            normalized_mode, refresh_column_moments
        ),
    }
    _validate_foam_group(defaults)
    return defaults


def _restore_foam_dtypes(optimizer: Optimizer, state_dict: dict) -> None:
    _ensure_foam_group_defaults(optimizer)
    saved_state = state_dict.get("state", {})
    for saved_group, group in zip(state_dict["param_groups"], optimizer.param_groups, strict=False):
        for saved_id, parameter in zip(saved_group["params"], group["params"], strict=False):
            parameter_state = saved_state.get(saved_id, {})
            for key, value in parameter_state.items():
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    optimizer.state[parameter][key] = value.to(
                        device=parameter.device,
                        dtype=value.dtype,
                    ).clone()


def _run_foam_optimizer_step(optimizer, *, step_factor: StepFactor = 1.0) -> None:
    normalize_weight_decay_groups(optimizer.param_groups)
    _ensure_foam_group_defaults(optimizer)
    for group in optimizer.param_groups:
        _validate_foam_group(group)
    _validate_routed_parameters(optimizer.param_groups)

    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise RuntimeError("FOAM does not support sparse gradients.")
            if is_dtensor(p.grad):
                raise NotImplementedError(
                    "FOAM requires full local gradients; DTensors are unsupported."
                )

    for group in optimizer.param_groups:
        if group.get("algorithm", "foam") != "foam":
            continue
        batchable = (
            group["mode"] == "foam"
            and group["weight_decay_mode"] in ("none", "adamw")
            and isinstance(step_factor, (int, float))
            and step_factor != 0.0
        )
        buckets: dict[
            tuple[
                tuple[int, ...],
                torch.dtype,
                torch.device,
                torch.dtype,
                torch.dtype,
                torch.dtype,
                torch.dtype,
                int,
            ],
            tuple[list[torch.Tensor], list[torch.Tensor], list[dict[str, Any]]],
        ] = {}
        freq = group["precondition_frequency"]
        for p in group["params"]:
            if p.grad is None:
                continue
            local_p = get_local_tensor(p)
            grad = get_local_tensor(p.grad).detach()
            state = optimizer.state[p]
            if len(state) == 0:
                init_foam_state(
                    state,
                    local_p,
                    dtype=optimizer.dtype,
                    preconditioner_dtype=optimizer.preconditioner_dtype,
                    step_key="_foam_step",
                    mode=group["mode"],
                )
            current_step = state.get("_foam_step", 0)
            if batchable and (current_step + 1) % freq != 0:
                key = (
                    tuple(local_p.shape),
                    local_p.dtype,
                    local_p.device,
                    state["moment1_ema"].dtype,
                    state["foam_input_covariance"].dtype,
                    state["foam_input_orthogonal"].dtype,
                    state["foam_row_second_moment"].dtype,
                    current_step,
                )
                entry = buckets.get(key)
                if entry is None:
                    entry = ([], [], [])
                    buckets[key] = entry
                entry[0].append(local_p)
                entry[1].append(grad)
                entry[2].append(state)
                continue
            foam_step(
                local_p,
                grad,
                state,
                lr=group["lr"],
                betas=group["betas"],
                eps=group["eps"],
                weight_decay=group["weight_decay"],
                precondition_frequency=freq,
                tolerance=group["tolerance"],
                weight_decay_mode=group["weight_decay_mode"],
                step_factor=step_factor,
                mode=group["mode"],
                correct_trace_bias=group["correct_trace_bias"],
                refresh_column_moments=group["refresh_column_moments"],
            )
        for b_params, b_grads, b_states in buckets.values():
            if len(b_params) >= 2:
                foam_step_batched(
                    b_params,
                    b_grads,
                    b_states,
                    lr=group["lr"],
                    betas=group["betas"],
                    eps=group["eps"],
                    weight_decay=group["weight_decay"],
                    weight_decay_mode=group["weight_decay_mode"],
                    step_factor=float(step_factor),
                    correct_trace_bias=group["correct_trace_bias"],
                )
            else:
                foam_step(
                    b_params[0],
                    b_grads[0],
                    b_states[0],
                    lr=group["lr"],
                    betas=group["betas"],
                    eps=group["eps"],
                    weight_decay=group["weight_decay"],
                    precondition_frequency=freq,
                    tolerance=group["tolerance"],
                    weight_decay_mode=group["weight_decay_mode"],
                    step_factor=step_factor,
                    mode=group["mode"],
                    correct_trace_bias=group["correct_trace_bias"],
                    refresh_column_moments=group["refresh_column_moments"],
                )

    adam_groups = [group for group in optimizer.param_groups if group.get("algorithm") == "adamw"]
    if adam_groups:
        _run_adamw_optimizer_step(
            SimpleNamespace(
                param_groups=adam_groups,
                state=optimizer.state,
                dtype=optimizer.dtype,
            )
        )


class FOAM(Optimizer):
    """Factored One-sided Adam-Moment (FOAM) for matrix parameters.

    FOAM maintains an input-side covariance factor ``R = EMA(G^T G)`` and its
    eigenbasis ``Q = eigh(R)``, rotates only the input axis, and replaces the
    dense rotated second moment with a trace-matched outer product of
    bias-corrected row and column means. 2D parameter groups use FOAM by
    default. Groups with ``algorithm='adamw'`` use auxiliary AdamW updates and
    may contain any floating-point parameter shape.

    ``dtype`` selects the first-moment and factored second-moment state dtype.
    ``preconditioner_dtype`` selects the covariance and eigenbasis dtype, which
    defaults to FP32 (or FP64 for FP64 moment state).
    """

    _validate_parameters = staticmethod(_validate_foam_parameters)

    def __init__(
        self,
        params,
        lr: float = 2.5e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        precondition_frequency: int = 10,
        tolerance: float = 0.1,
        dtype: torch.dtype | None = None,
        preconditioner_dtype: torch.dtype | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
        mode: FoamMode = "foam",
        correct_trace_bias: bool = True,
        refresh_column_moments: bool | None = None,
    ) -> None:
        defaults = _foam_defaults(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            tolerance=tolerance,
            weight_decay_mode=weight_decay_mode,
            mode=mode,
            correct_trace_bias=correct_trace_bias,
            refresh_column_moments=refresh_column_moments,
        )
        super().__init__(params, defaults)
        normalize_weight_decay_groups(self.param_groups)
        for group in self.param_groups:
            _validate_foam_group(group)
        _validate_routed_parameters(self.param_groups)
        self.dtype = dtype
        self.preconditioner_dtype = preconditioner_dtype

    @with_closure
    @torch.no_grad()
    def step(self):
        _run_foam_optimizer_step(self)

    def load_state_dict(self, state_dict: dict) -> None:
        """Load FOAM state without downcasting preconditioner or moment buffers."""
        super().load_state_dict(state_dict)
        _restore_foam_dtypes(self, state_dict)


class SkipStepFOAM(SkipStepOptimizer):
    """FOAM with loss/gradient-norm spike step skipping."""

    _validate_parameters = staticmethod(_validate_foam_parameters)

    def __init__(
        self,
        params,
        lr: float = 2.5e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        precondition_frequency: int = 10,
        tolerance: float = 0.1,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
        dtype: torch.dtype | None = None,
        preconditioner_dtype: torch.dtype | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
        mode: FoamMode = "foam",
        correct_trace_bias: bool = True,
        refresh_column_moments: bool | None = None,
    ) -> None:
        defaults = _foam_defaults(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            tolerance=tolerance,
            weight_decay_mode=weight_decay_mode,
            mode=mode,
            correct_trace_bias=correct_trace_bias,
            refresh_column_moments=refresh_column_moments,
        )
        super().__init__(
            params,
            defaults,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
        )
        normalize_weight_decay_groups(self.param_groups)
        for group in self.param_groups:
            _validate_foam_group(group)
        _validate_routed_parameters(self.param_groups)
        self.dtype = dtype
        self.preconditioner_dtype = preconditioner_dtype

    def load_state_dict(self, state_dict: dict) -> None:
        """Load skip-step FOAM state while retaining saved buffer dtypes."""
        super().load_state_dict(state_dict)
        _restore_foam_dtypes(self, state_dict)

    @with_closure
    @torch.no_grad()
    def step(self):
        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        if self._skip_decision:
            return
        _run_foam_optimizer_step(self, step_factor=1.0)


class KLFOAM(FOAM):
    """FOAM with KL-Shampoo covariance estimation.

    Defaults to ``mode='full_kl'``, which jointly estimates the input-side
    covariance and both factored second-moment vectors from the restricted
    KL-Shampoo stationary conditions. ``mode='partial_kl'`` uses the
    KL-weighted covariance with FOAM's original second-moment estimation and
    a separate raw gradient-trace EMA.
    """

    def __init__(
        self,
        params,
        lr: float = 2.5e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        precondition_frequency: int = 10,
        tolerance: float = 0.1,
        dtype: torch.dtype | None = None,
        preconditioner_dtype: torch.dtype | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
        mode: FoamMode = "full_kl",
        correct_trace_bias: bool = True,
        refresh_column_moments: bool | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            tolerance=tolerance,
            dtype=dtype,
            preconditioner_dtype=preconditioner_dtype,
            weight_decay_mode=weight_decay_mode,
            mode=mode,
            correct_trace_bias=correct_trace_bias,
            refresh_column_moments=refresh_column_moments,
        )


class SkipStepKLFOAM(SkipStepFOAM):
    """KL-FOAM with loss/gradient-norm spike step skipping."""

    def __init__(
        self,
        params,
        lr: float = 2.5e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        precondition_frequency: int = 10,
        tolerance: float = 0.1,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
        dtype: torch.dtype | None = None,
        preconditioner_dtype: torch.dtype | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
        mode: FoamMode = "full_kl",
        correct_trace_bias: bool = True,
        refresh_column_moments: bool | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            tolerance=tolerance,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
            dtype=dtype,
            preconditioner_dtype=preconditioner_dtype,
            weight_decay_mode=weight_decay_mode,
            mode=mode,
            correct_trace_bias=correct_trace_bias,
            refresh_column_moments=refresh_column_moments,
        )


__all__ = [
    "FOAM",
    "KLFOAM",
    "SkipStepFOAM",
    "SkipStepKLFOAM",
    "foam_step",
]
