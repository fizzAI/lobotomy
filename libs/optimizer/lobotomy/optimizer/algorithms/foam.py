"""Factored One-sided Adam-Moment (FOAM) preconditioning for matrix parameters.

FOAM keeps only the input-side K-FAC factor, rotates gradients into its
eigenbasis, and represents the rotated second moment as a trace-normalized
outer product of bias-corrected row and column means.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from .adam import StepFactor, adam_bias_corrections
from .weight_decay import WeightDecayMode, apply_decay, with_hyperball

if TYPE_CHECKING:
    from collections.abc import MutableMapping


def _state_tensor(state: MutableMapping[str, object], key: str) -> torch.Tensor:
    return cast("torch.Tensor", state[key])


def _step_factor_is_zero(step_factor: StepFactor) -> bool:
    if isinstance(step_factor, (int, float)):
        return step_factor == 0.0
    if step_factor.numel() != 1:
        raise ValueError("FOAM step_factor tensor must be scalar.")
    return step_factor.detach().item() == 0.0


def init_foam_state(
    state: MutableMapping[str, object],
    p: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    preconditioner_dtype: torch.dtype | None = None,
    step_key: str = "_foam_step",
) -> None:
    """Initialize FOAM state for a matrix parameter ``p`` of shape ``(m, n)``."""
    if p.ndim != 2:
        raise ValueError(f"Matrix-only FOAM requires a 2D parameter, got shape {tuple(p.shape)}.")
    if p.numel() == 0:
        raise ValueError("FOAM requires nonempty matrix parameters.")

    state_dtype = dtype or p.dtype
    if preconditioner_dtype is None:
        preconditioner_dtype = torch.float64 if state_dtype == torch.float64 else torch.float32

    rows, cols = p.shape
    state["moment1_ema"] = torch.zeros_like(p, dtype=state_dtype)
    state["foam_row_second_moment"] = torch.zeros(
        rows,
        device=p.device,
        dtype=state_dtype,
    )
    state["foam_column_second_moment"] = torch.zeros(
        cols,
        device=p.device,
        dtype=state_dtype,
    )
    state["foam_input_covariance"] = torch.zeros(
        (cols, cols),
        device=p.device,
        dtype=preconditioner_dtype,
    )
    state["foam_input_orthogonal"] = torch.eye(
        cols,
        device=p.device,
        dtype=preconditioner_dtype,
    )
    state[step_key] = 0


def _foam_eigenbasis(covariance: torch.Tensor) -> torch.Tensor:
    """Return an eigenbasis for the symmetric input-side factor."""
    original_dtype = covariance.dtype
    matrix = (
        covariance if covariance.dtype in (torch.float32, torch.float64) else covariance.float()
    )
    matrix = matrix + 1e-30 * torch.eye(
        matrix.shape[0],
        device=matrix.device,
        dtype=matrix.dtype,
    )
    try:
        _, orthogonal = torch.linalg.eigh(matrix)
    except RuntimeError:
        _, orthogonal = torch.linalg.eigh(matrix.double())
    return orthogonal.to(dtype=original_dtype)


def foam_off_diagonal_ratio(covariance: torch.Tensor, orthogonal: torch.Tensor) -> float:
    """Return ``||B - diag(B)||_F / ||B||_F`` for ``B = Q^T R Q``."""
    matrix = (
        covariance if covariance.dtype in (torch.float32, torch.float64) else covariance.float()
    )
    q = orthogonal.to(dtype=matrix.dtype)
    rotated = q.T @ matrix @ q
    diagonal = torch.diag_embed(torch.diagonal(rotated))
    off_diagonal = rotated - diagonal
    norm = torch.linalg.matrix_norm(rotated)
    if float(norm.detach().item()) == 0.0:
        return 0.0
    return float((torch.linalg.matrix_norm(off_diagonal) / norm).detach().item())


def update_foam_factor(
    grad: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    beta2: float,
    step: int,
    precondition_frequency: int,
    tolerance: float,
    step_factor: StepFactor = 1.0,
) -> None:
    """Update the input-side factor and refresh its eigenbasis when required."""
    covariance = _state_tensor(state, "foam_input_covariance")
    orthogonal = _state_tensor(state, "foam_input_orthogonal")
    gradient = grad.to(dtype=covariance.dtype)
    covariance.lerp_(gradient.T @ gradient, step_factor * (1.0 - beta2))

    if step % precondition_frequency != 0:
        return
    # A zero tolerance refreshes at every scheduled interval, even when the
    # current basis already diagonalizes the factor.
    if tolerance == 0.0 or foam_off_diagonal_ratio(covariance, orthogonal) > tolerance:
        state["foam_input_orthogonal"] = _foam_eigenbasis(covariance)


def foam_direction(
    grad: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    betas: tuple[float, float],
    step: int,
    eps: float,
    precondition_frequency: int,
    tolerance: float,
    step_factor: StepFactor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update FOAM state and return its parameter-space update direction.

    ``step`` is the one-based FOAM step. The returned denominator is the
    bias-corrected, trace-matched second-moment square root plus ``eps``.
    """
    if step < 1:
        raise ValueError(f"FOAM step must be one-based and >= 1, got {step}.")

    beta1, beta2 = betas
    update_foam_factor(
        grad,
        state,
        beta2=beta2,
        step=step,
        precondition_frequency=precondition_frequency,
        tolerance=tolerance,
        step_factor=step_factor,
    )

    orthogonal = _state_tensor(state, "foam_input_orthogonal")
    covariance = _state_tensor(state, "foam_input_covariance")
    moment1 = _state_tensor(state, "moment1_ema")
    row_moment = _state_tensor(state, "foam_row_second_moment")
    column_moment = _state_tensor(state, "foam_column_second_moment")

    moment1.lerp_(grad.to(dtype=moment1.dtype), step_factor * (1.0 - beta1))

    rotated_gradient = grad.to(dtype=covariance.dtype) @ orthogonal
    squared = rotated_gradient.to(dtype=row_moment.dtype).square()
    row_second_moment = squared.mean(dim=1)
    column_second_moment = squared.mean(dim=0)
    second_moment_weight = step_factor * (1.0 - beta2)
    row_moment.lerp_(row_second_moment, second_moment_weight)
    column_moment.lerp_(column_second_moment, second_moment_weight)

    bias_correction1, bias_correction2 = adam_bias_corrections(betas, step)
    compute_dtype = orthogonal.dtype
    corrected_rows = row_moment.to(dtype=compute_dtype) / bias_correction2
    corrected_columns = column_moment.to(dtype=compute_dtype) / bias_correction2
    corrected_moment = (moment1.to(dtype=compute_dtype) @ orthogonal) / bias_correction1

    normalizer = corrected_rows.abs().sum() * corrected_columns.abs().sum()
    safe_normalizer = torch.where(normalizer > 0, normalizer, torch.ones_like(normalizer))
    trace = covariance.trace().to(dtype=compute_dtype)
    scale = torch.where(normalizer > 0, trace / safe_normalizer, torch.zeros_like(trace))

    rotated_second_moment = scale * corrected_rows.unsqueeze(1) * corrected_columns.unsqueeze(0)
    denominator = rotated_second_moment.sqrt().add_(eps)
    rotated_direction = corrected_moment.div(denominator)
    direction = (rotated_direction @ orthogonal.T).to(dtype=moment1.dtype)
    return direction, denominator


@with_hyperball
def foam_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    precondition_frequency: int,
    tolerance: float,
    weight_decay_mode: WeightDecayMode = "adamw",
    step_factor: StepFactor = 1.0,
) -> bool:
    """Apply one FOAM update to ``p`` using initialized ``state``.

    Returns ``True`` when a parameter update was applied and ``False`` for a
    rejected step. Decoupled weight decay is handled through the shared
    optimizer weight-decay policies.
    """
    if _step_factor_is_zero(step_factor):
        return False
    if "_foam_step" not in state:
        state["_foam_step"] = 0

    current_step = cast("int", state["_foam_step"])
    parameter_step = current_step + 1
    direction, _ = foam_direction(
        grad,
        state,
        betas=betas,
        step=parameter_step,
        eps=eps,
        precondition_frequency=precondition_frequency,
        tolerance=tolerance,
        step_factor=step_factor,
    )

    apply_decay(
        p,
        mode=weight_decay_mode,
        lr=lr,
        weight_decay=weight_decay,
        step_factor=step_factor,
    )
    if isinstance(step_factor, torch.Tensor):
        p.add_(direction * (-lr * step_factor))
    else:
        p.add_(direction, alpha=-lr * step_factor)
    state["_foam_step"] = parameter_step
    return True


__all__ = [
    "foam_direction",
    "foam_off_diagonal_ratio",
    "foam_step",
    "init_foam_state",
    "update_foam_factor",
]
