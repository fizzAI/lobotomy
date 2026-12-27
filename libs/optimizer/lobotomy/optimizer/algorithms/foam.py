"""Factored One-sided Adam-Moment preconditioning for matrix parameters.

FOAM keeps only the input-side K-FAC factor, rotates gradients into its
eigenbasis, and represents the rotated second moment as a trace-normalized
outer product of bias-corrected row and column means.

The optional partial and full KL-FOAM modes replace the input-side covariance
estimate with the restricted KL-Shampoo stationary condition
``R = E[G^T diag(r)^-1 G] / m``. The full variant also estimates the two
factored second-moment vectors jointly from the KL stationary conditions,
which removes the trace-matching scalar.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, cast

import torch

from .adam import StepFactor, adam_bias_corrections
from .weight_decay import WeightDecayMode, apply_decay, with_hyperball

if TYPE_CHECKING:
    from collections.abc import MutableMapping

FoamMode = Literal["foam", "partial_kl", "full_kl"]
_FOAM_MODES = ("foam", "partial_kl", "full_kl")


def normalize_foam_mode(mode: str) -> FoamMode:
    """Validate and normalize a FOAM covariance-estimation mode."""
    if mode not in _FOAM_MODES:
        choices = ", ".join(repr(item) for item in _FOAM_MODES)
        raise ValueError(f"Unknown FOAM mode: {mode!r}. Choose from {choices}.")
    return cast("FoamMode", mode)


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
    mode: FoamMode = "foam",
) -> None:
    """Initialize FOAM state for a matrix parameter ``p`` of shape ``(m, n)``."""
    if p.ndim != 2:
        raise ValueError(f"Matrix-only FOAM requires a 2D parameter, got shape {tuple(p.shape)}.")
    if p.numel() == 0:
        raise ValueError("FOAM requires nonempty matrix parameters.")
    mode = normalize_foam_mode(mode)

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
    if mode == "partial_kl":
        # Partial KL-FOAM keeps FOAM's original trace normalization, but the
        # KL-weighted covariance no longer tracks the unweighted Gram trace.
        state["foam_raw_trace"] = torch.zeros((), device=p.device, dtype=preconditioner_dtype)
    state[step_key] = 0


def _npu_eigenbasis(
    covariance: torch.Tensor, *, tolerance: float | None = None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run the Ascend blocked Jacobi eigendecomposition when it is available."""
    if covariance.device.type != "npu" or covariance.dtype != torch.float32:
        return None
    try:
        from lobotomy.modeling.kernels.npu import ascendc
        from lobotomy.modeling.kernels.npu.eigh import blocked_jacobi_eigh
    except ImportError:
        return None
    if not ascendc.has_ascendc_kernels():
        try:
            from lobotomy.modeling.kernels._triton import npu_triton_ready
        except ImportError:
            return None
        if not npu_triton_ready("the blocked Jacobi eigendecomposition"):
            return None
    if tolerance is not None and tolerance > 0.0:
        return blocked_jacobi_eigh(covariance, tolerance=tolerance)
    return blocked_jacobi_eigh(covariance)


def _foam_eigenbasis(
    covariance: torch.Tensor, *, tolerance: float | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return eigenvalues and an eigenbasis for the symmetric input-side factor."""
    original_dtype = covariance.dtype
    matrix = (
        covariance if covariance.dtype in (torch.float32, torch.float64) else covariance.float()
    )
    matrix = matrix + 1e-30 * torch.eye(
        matrix.shape[0],
        device=matrix.device,
        dtype=matrix.dtype,
    )
    decomposed = _npu_eigenbasis(matrix, tolerance=tolerance)
    if decomposed is not None:
        eigenvalues, orthogonal = decomposed
        return eigenvalues.to(dtype=original_dtype), orthogonal.to(dtype=original_dtype)
    try:
        eigenvalues, orthogonal = torch.linalg.eigh(matrix)
    except RuntimeError:
        eigenvalues, orthogonal = torch.linalg.eigh(matrix.double())
    return eigenvalues.to(dtype=original_dtype), orthogonal.to(dtype=original_dtype)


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


def _refresh_foam_basis(
    covariance: torch.Tensor,
    orthogonal: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    step: int,
    precondition_frequency: int,
    tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if step % precondition_frequency != 0:
        return orthogonal, None
    # A zero tolerance refreshes at every scheduled interval, even when the
    # current basis already diagonalizes the factor.
    if tolerance == 0.0 or foam_off_diagonal_ratio(covariance, orthogonal) > tolerance:
        eigenvalues, orthogonal = _foam_eigenbasis(covariance, tolerance=tolerance)
        state["foam_input_orthogonal"] = orthogonal
        return orthogonal, eigenvalues
    return orthogonal, None


def _factor_inverse(values: torch.Tensor, eps: float) -> torch.Tensor:
    floor = eps if eps > 0.0 else torch.finfo(values.dtype).tiny
    return values.clamp_min(floor).reciprocal()


def _factors_initialized(row_moment: torch.Tensor, column_moment: torch.Tensor) -> bool:
    if float(row_moment.detach().abs().sum().item()) <= 0.0:
        return False
    if float(column_moment.detach().abs().sum().item()) <= 0.0:
        return False
    return bool(
        torch.isfinite(row_moment).all().item() and torch.isfinite(column_moment).all().item()
    )


def _gauge_normalize_full(
    row_moment: torch.Tensor,
    column_moment: torch.Tensor,
    covariance: torch.Tensor,
) -> None:
    """Fix the joint scale ambiguity by setting the mean output factor to one.

    The gauge transform ``r -> g r``, ``c -> c / g``, ``R -> R / g`` leaves
    both the reconstructed second moment and every KL update unchanged.
    """
    compute_dtype = torch.float64 if covariance.dtype == torch.float64 else torch.float32
    mean_row = row_moment.to(dtype=compute_dtype).mean()
    value = float(mean_row.detach().item())
    if not math.isfinite(value) or value <= 0.0:
        return
    row_moment.div_(mean_row.to(dtype=row_moment.dtype))
    column_moment.mul_(mean_row.to(dtype=column_moment.dtype))
    covariance.mul_(mean_row.to(dtype=covariance.dtype))


def _update_standard_foam_factor(
    gradient: torch.Tensor,
    covariance: torch.Tensor,
    orthogonal: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    beta2: float,
    step: int,
    precondition_frequency: int,
    tolerance: float,
    step_factor: StepFactor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    covariance.lerp_(gradient.T @ gradient, step_factor * (1.0 - beta2))
    return _refresh_foam_basis(
        covariance,
        orthogonal,
        state,
        step=step,
        precondition_frequency=precondition_frequency,
        tolerance=tolerance,
    )


def _update_partial_kl_factor(
    gradient: torch.Tensor,
    covariance: torch.Tensor,
    orthogonal: torch.Tensor,
    row_moment: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    beta2: float,
    step: int,
    eps: float,
    precondition_frequency: int,
    tolerance: float,
    step_factor: StepFactor,
    previous_bias_correction: float,
) -> torch.Tensor:
    rows = gradient.shape[0]
    if float(row_moment.detach().abs().sum().item()) > 0.0:
        previous_rows = row_moment.to(dtype=covariance.dtype) / previous_bias_correction
    else:
        # Output-row energies are invariant to the input-side rotation, so the
        # current row means provide a well-scaled warm start on first use.
        previous_rows = gradient.square().mean(dim=1)
    inverse_rows = _factor_inverse(previous_rows, eps)
    weighted = gradient * inverse_rows.unsqueeze(1)
    covariance.lerp_(weighted.T @ weighted / rows, step_factor * (1.0 - beta2))
    orthogonal, _ = _refresh_foam_basis(
        covariance,
        orthogonal,
        state,
        step=step,
        precondition_frequency=precondition_frequency,
        tolerance=tolerance,
    )
    return orthogonal


def _update_full_kl_factors(
    gradient: torch.Tensor,
    covariance: torch.Tensor,
    orthogonal: torch.Tensor,
    row_moment: torch.Tensor,
    column_moment: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    beta2: float,
    step: int,
    eps: float,
    precondition_frequency: int,
    tolerance: float,
    step_factor: StepFactor,
    previous_bias_correction: float,
) -> torch.Tensor:
    rows = gradient.shape[0]
    weight = step_factor * (1.0 - beta2)
    fresh = not _factors_initialized(row_moment, column_moment)
    if fresh:
        # Warm-start from unweighted row statistics normalized to mean one.
        row_energy = gradient.square().mean(dim=1)
        mean_row_energy = row_energy.mean()
        mean_value = float(mean_row_energy.detach().item())
        if mean_value > 0.0 and math.isfinite(mean_value):
            previous_rows = row_energy / mean_row_energy
        else:
            previous_rows = torch.ones_like(row_energy)
        inverse_rows = _factor_inverse(previous_rows, eps)
        weighted = gradient * inverse_rows.unsqueeze(1)
        covariance.lerp_(weighted.T @ weighted / rows, weight)
        orthogonal, _ = _refresh_foam_basis(
            covariance,
            orthogonal,
            state,
            step=step,
            precondition_frequency=precondition_frequency,
            tolerance=tolerance,
        )
        rotated_gradient = gradient @ orthogonal
        squared = rotated_gradient.square()
        column_target = (squared * inverse_rows.unsqueeze(1)).mean(dim=0)
        inverse_columns = _factor_inverse(column_target, eps)
        row_target = (squared * inverse_columns.unsqueeze(0)).mean(dim=1)
    else:
        previous_rows = row_moment.to(dtype=covariance.dtype) / previous_bias_correction
        previous_columns = column_moment.to(dtype=covariance.dtype) / previous_bias_correction
        inverse_rows = _factor_inverse(previous_rows, eps)
        inverse_columns = _factor_inverse(previous_columns, eps)
        weighted = gradient * inverse_rows.unsqueeze(1)
        covariance.lerp_(weighted.T @ weighted / rows, weight)
        orthogonal, _ = _refresh_foam_basis(
            covariance,
            orthogonal,
            state,
            step=step,
            precondition_frequency=precondition_frequency,
            tolerance=tolerance,
        )
        rotated_gradient = gradient @ orthogonal
        squared = rotated_gradient.square()
        row_target = (squared * inverse_columns.unsqueeze(0)).mean(dim=1)
        column_target = (squared * inverse_rows.unsqueeze(1)).mean(dim=0)

    row_moment.lerp_(row_target.to(dtype=row_moment.dtype), weight)
    column_moment.lerp_(column_target.to(dtype=column_moment.dtype), weight)
    _gauge_normalize_full(row_moment, column_moment, covariance)
    return orthogonal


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
    """Update the original FOAM input-side factor and refresh its eigenbasis."""
    covariance = _state_tensor(state, "foam_input_covariance")
    orthogonal = _state_tensor(state, "foam_input_orthogonal")
    gradient = grad.to(dtype=covariance.dtype)
    _update_standard_foam_factor(
        gradient,
        covariance,
        orthogonal,
        state,
        beta2=beta2,
        step=step,
        precondition_frequency=precondition_frequency,
        tolerance=tolerance,
        step_factor=step_factor,
    )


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
    mode: FoamMode = "foam",
    correct_trace_bias: bool = True,
    refresh_column_moments: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update FOAM state and return its parameter-space update direction.

    ``step`` is the one-based FOAM step. The returned denominator is the
    bias-corrected second-moment square root plus ``eps``. ``mode='full_kl'``
    uses the restricted KL-Shampoo stationary conditions for both the input
    covariance and the factored second moments. ``mode='partial_kl'`` uses the
    KL-weighted covariance while retaining FOAM's original second-moment
    estimation and trace normalization.

    ``correct_trace_bias`` divides the trace-matching scalar by the second-moment
    bias correction for standard and partial KL-FOAM. ``refresh_column_moments``
    reconstructs the compressed column second moments from the refreshed
    covariance eigenvalues; it is defined only for standard FOAM (``mode='foam'``)
    and is enabled by default for that mode.
    """
    if step < 1:
        raise ValueError(f"FOAM step must be one-based and >= 1, got {step}.")
    mode = normalize_foam_mode(mode)
    if refresh_column_moments is None:
        refresh_column_moments = mode == "foam"
    elif refresh_column_moments and mode != "foam":
        raise ValueError("refresh_column_moments is only supported for mode='foam'")

    beta1, beta2 = betas
    covariance = _state_tensor(state, "foam_input_covariance")
    orthogonal = _state_tensor(state, "foam_input_orthogonal")
    moment1 = _state_tensor(state, "moment1_ema")
    row_moment = _state_tensor(state, "foam_row_second_moment")
    column_moment = _state_tensor(state, "foam_column_second_moment")
    gradient = grad.to(dtype=covariance.dtype)
    weight = step_factor * (1.0 - beta2)
    previous_bias_correction = 1.0 - beta2 ** (step - 1) if step > 1 else 1.0

    refreshed_eigenvalues: torch.Tensor | None = None
    if mode == "foam":
        orthogonal, refreshed_eigenvalues = _update_standard_foam_factor(
            gradient,
            covariance,
            orthogonal,
            state,
            beta2=beta2,
            step=step,
            precondition_frequency=precondition_frequency,
            tolerance=tolerance,
            step_factor=step_factor,
        )
    elif mode == "partial_kl":
        orthogonal = _update_partial_kl_factor(
            gradient,
            covariance,
            orthogonal,
            row_moment,
            state,
            beta2=beta2,
            step=step,
            eps=eps,
            precondition_frequency=precondition_frequency,
            tolerance=tolerance,
            step_factor=step_factor,
            previous_bias_correction=previous_bias_correction,
        )
    else:
        orthogonal = _update_full_kl_factors(
            gradient,
            covariance,
            orthogonal,
            row_moment,
            column_moment,
            state,
            beta2=beta2,
            step=step,
            eps=eps,
            precondition_frequency=precondition_frequency,
            tolerance=tolerance,
            step_factor=step_factor,
            previous_bias_correction=previous_bias_correction,
        )

    moment1.lerp_(grad.to(dtype=moment1.dtype), step_factor * (1.0 - beta1))

    if mode != "full_kl":
        rotated_gradient = gradient @ orthogonal
        squared = rotated_gradient.to(dtype=row_moment.dtype).square()
        row_moment.lerp_(squared.mean(dim=1), weight)
        reconstruct_columns = (
            mode == "foam" and refresh_column_moments and refreshed_eigenvalues is not None
        )
        if reconstruct_columns:
            assert refreshed_eigenvalues is not None
            rows = gradient.shape[0]
            reconstructed = (refreshed_eigenvalues.clamp_min(0) / rows).to(
                dtype=column_moment.dtype
            )
            column_moment.copy_(reconstructed)
        else:
            column_moment.lerp_(squared.mean(dim=0), weight)
        if mode == "partial_kl":
            if "foam_raw_trace" not in state:
                state["foam_raw_trace"] = torch.zeros(
                    (), device=covariance.device, dtype=covariance.dtype
                )
            raw_trace = _state_tensor(state, "foam_raw_trace")
            raw_trace.lerp_(gradient.square().sum().to(dtype=raw_trace.dtype), weight)

    bias_correction1, bias_correction2 = adam_bias_corrections(betas, step)
    compute_dtype = orthogonal.dtype
    corrected_rows = row_moment.to(dtype=compute_dtype) / bias_correction2
    corrected_columns = column_moment.to(dtype=compute_dtype) / bias_correction2
    corrected_moment = (moment1.to(dtype=compute_dtype) @ orthogonal) / bias_correction1

    if mode == "full_kl":
        rotated_second_moment = corrected_rows.unsqueeze(1) * corrected_columns.unsqueeze(0)
    else:
        normalizer = corrected_rows.abs().sum() * corrected_columns.abs().sum()
        safe_normalizer = torch.where(normalizer > 0, normalizer, torch.ones_like(normalizer))
        if mode == "partial_kl":
            if "foam_raw_trace" not in state:
                state["foam_raw_trace"] = torch.zeros(
                    (), device=covariance.device, dtype=covariance.dtype
                )
            trace = _state_tensor(state, "foam_raw_trace").to(dtype=compute_dtype)
        else:
            trace = covariance.trace().to(dtype=compute_dtype)
        if correct_trace_bias:
            trace = trace / bias_correction2
        scale = torch.where(normalizer > 0, trace / safe_normalizer, torch.zeros_like(trace))
        rotated_second_moment = scale * corrected_rows.unsqueeze(1) * corrected_columns.unsqueeze(0)

    denominator = rotated_second_moment.sqrt().add_(eps)
    if eps > 0.0:
        rotated_direction = corrected_moment.div(denominator)
    else:
        safe_denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
        rotated_direction = corrected_moment.div(safe_denominator)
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
    mode: FoamMode = "foam",
    correct_trace_bias: bool = True,
    refresh_column_moments: bool | None = None,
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
        mode=mode,
        correct_trace_bias=correct_trace_bias,
        refresh_column_moments=refresh_column_moments,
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


def foam_step_batched(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    states: list[MutableMapping[str, object]],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    weight_decay_mode: WeightDecayMode,
    step_factor: float,
    correct_trace_bias: bool,
) -> None:
    """Apply non-refresh standard FOAM updates to a homogeneous batch of 2D parameters.

    Every entry must share the same shape, parameter/state dtypes, device, and
    ``_foam_step`` value, use ``mode='foam'``, use ``weight_decay_mode`` in
    ``('none', 'adamw')``, and not be on a basis-refresh step.
    """
    if step_factor == 0.0 or not params:
        return
    beta1, beta2 = betas
    current_step = cast("int", states[0]["_foam_step"])
    parameter_step = current_step + 1
    bias_correction1, bias_correction2 = adam_bias_corrections(betas, parameter_step)

    covariances = [_state_tensor(s, "foam_input_covariance") for s in states]
    orthogonals = [_state_tensor(s, "foam_input_orthogonal") for s in states]
    moments = [_state_tensor(s, "moment1_ema") for s in states]
    row_moments = [_state_tensor(s, "foam_row_second_moment") for s in states]
    col_moments = [_state_tensor(s, "foam_column_second_moment") for s in states]

    covariance_b = torch.stack(covariances)
    orthogonal_b = torch.stack(orthogonals)
    moment_b = torch.stack(moments)
    row_b = torch.stack(row_moments)
    col_b = torch.stack(col_moments)
    grad_b = torch.stack(grads)

    compute_dtype = covariance_b.dtype
    g_compute = grad_b.to(dtype=compute_dtype)
    w1 = step_factor * (1.0 - beta1)
    w2 = step_factor * (1.0 - beta2)

    covariance_b.lerp_(torch.bmm(g_compute.transpose(-1, -2), g_compute), w2)
    moment_b.lerp_(grad_b.to(dtype=moment_b.dtype), w1)

    rotated_grad = torch.bmm(g_compute, orthogonal_b)
    squared = rotated_grad.to(dtype=row_b.dtype).square()
    row_b.lerp_(squared.mean(dim=2), w2)
    col_b.lerp_(squared.mean(dim=1), w2)

    orth_dtype = orthogonal_b.dtype
    corrected_rows = row_b.to(dtype=orth_dtype) / bias_correction2
    corrected_cols = col_b.to(dtype=orth_dtype) / bias_correction2
    corrected_moment = torch.bmm(moment_b.to(dtype=orth_dtype), orthogonal_b) / bias_correction1

    normalizer = corrected_rows.abs().sum(dim=1) * corrected_cols.abs().sum(dim=1)
    safe_normalizer = torch.where(normalizer > 0, normalizer, torch.ones_like(normalizer))
    trace = covariance_b.diagonal(dim1=-2, dim2=-1).sum(dim=-1).to(dtype=orth_dtype)
    if correct_trace_bias:
        trace = trace / bias_correction2
    scale = torch.where(normalizer > 0, trace / safe_normalizer, torch.zeros_like(trace))
    rotated_second_moment = (
        scale[:, None, None] * corrected_rows.unsqueeze(2) * corrected_cols.unsqueeze(1)
    )
    denominator = rotated_second_moment.sqrt().add_(eps)
    if eps > 0.0:
        rotated_direction = corrected_moment.div(denominator)
    else:
        safe_denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
        rotated_direction = corrected_moment.div(safe_denominator)
    direction_b = torch.bmm(rotated_direction, orthogonal_b.transpose(-1, -2)).to(
        dtype=moment_b.dtype
    )

    torch._foreach_copy_(covariances, list(covariance_b.unbind(0)))
    torch._foreach_copy_(moments, list(moment_b.unbind(0)))
    torch._foreach_copy_(row_moments, list(row_b.unbind(0)))
    torch._foreach_copy_(col_moments, list(col_b.unbind(0)))

    if weight_decay_mode == "adamw" and weight_decay != 0.0:
        torch._foreach_mul_(params, 1.0 - step_factor * (lr * weight_decay))
    torch._foreach_add_(params, list(direction_b.unbind(0)), alpha=-lr * step_factor)
    for s in states:
        s["_foam_step"] = parameter_step


__all__ = [
    "FoamMode",
    "foam_direction",
    "foam_off_diagonal_ratio",
    "foam_step",
    "foam_step_batched",
    "init_foam_state",
    "normalize_foam_mode",
    "update_foam_factor",
]
