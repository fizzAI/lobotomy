"""Shared matrix-only SOAP preconditioning and update-direction operations."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import cast

import torch

from .adam import (
    StepFactor,
    adam_bias_corrections,
    adam_denominator,
    init_adam_state,
)


def _state_tensor(
    state: MutableMapping[str, object],
    key: str,
) -> torch.Tensor:
    return cast("torch.Tensor", state[key])


def _state_optional_tensor(
    state: MutableMapping[str, object],
    key: str,
) -> torch.Tensor | None:
    return cast("torch.Tensor | None", state[key])


def _step_factor_is_zero(step_factor: StepFactor) -> bool:
    if isinstance(step_factor, (int, float)):
        return step_factor == 0.0

    if step_factor.numel() != 1:
        raise ValueError("SOAP step_factor tensor must be scalar.")

    return bool(step_factor.detach().item() == 0.0)


def init_soap_state(
    state: MutableMapping[str, object],
    p: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    preconditioner_dtype: torch.dtype | None = None,
    step_key: str | None = "_soap_step",
) -> None:
    """Initialize matrix-only SOAP state.

    ``moment1_ema`` is stored in the original parameter coordinates.
    ``moment2_ema`` is stored in the current SOAP eigenbasis.

    The Shampoo covariance matrices and their orthogonal eigenbases are
    maintained separately.
    """
    if p.ndim != 2:
        raise ValueError(f"Matrix-only SOAP requires a 2D parameter, got shape {tuple(p.shape)}.")

    state_dtype = dtype or p.dtype

    # Keep the preconditioner linear algebra in at least fp32 by default.
    if preconditioner_dtype is None:
        preconditioner_dtype = torch.float64 if state_dtype == torch.float64 else torch.float32

    # Adam state:
    #
    # moment1_ema: ordinary-coordinate first moment
    # moment2_ema: SOAP-coordinate second moment
    init_adam_state(
        state,
        p,
        dtype=state_dtype,
        step_key=step_key,
    )

    rows, cols = p.shape

    # Shampoo covariance EMAs:
    #
    # L ~= EMA(G G^T)
    # R ~= EMA(G^T G)
    state["soap_left_covariance"] = torch.zeros(
        (rows, rows),
        device=p.device,
        dtype=preconditioner_dtype,
    )

    state["soap_right_covariance"] = torch.zeros(
        (cols, cols),
        device=p.device,
        dtype=preconditioner_dtype,
    )

    # Q_L and Q_R, derived from the covariance matrices.
    #
    # None until the first gradient has initialized the preconditioner.
    state["soap_left_orthogonal"] = None
    state["soap_right_orthogonal"] = None


def soap_is_initialized(
    state: MutableMapping[str, object],
) -> bool:
    """Return whether SOAP has an initialized eigenbasis."""
    return (
        state.get("soap_left_orthogonal") is not None
        and state.get("soap_right_orthogonal") is not None
    )


def soap_project(
    x: torch.Tensor,
    left_orthogonal: torch.Tensor,
    right_orthogonal: torch.Tensor,
) -> torch.Tensor:
    """Project a matrix into the SOAP eigenbasis.

    Computes:

        Q_L^T @ X @ Q_R
    """
    x = x.to(dtype=left_orthogonal.dtype)

    return left_orthogonal.T @ x @ right_orthogonal


def soap_project_back(
    x: torch.Tensor,
    left_orthogonal: torch.Tensor,
    right_orthogonal: torch.Tensor,
) -> torch.Tensor:
    """Project a matrix from the SOAP eigenbasis.

    Computes:

        Q_L @ X @ Q_R^T
    """
    x = x.to(dtype=left_orthogonal.dtype)

    return left_orthogonal @ x @ right_orthogonal.T


def update_soap_covariances(
    grad: torch.Tensor,
    left_covariance: torch.Tensor,
    right_covariance: torch.Tensor,
    beta: float,
    *,
    step_factor: StepFactor = 1.0,
) -> None:
    """Update SOAP's Shampoo covariance EMAs."""
    g = grad.to(dtype=left_covariance.dtype)

    weight = step_factor * (1.0 - beta)

    left_covariance.lerp_(
        g @ g.T,
        weight,
    )

    right_covariance.lerp_(
        g.T @ g,
        weight,
    )


def _soap_eigenbasis(
    covariance: torch.Tensor,
) -> torch.Tensor:
    """Compute an eigenbasis for one SOAP covariance matrix."""
    original_dtype = covariance.dtype

    if covariance.dtype in (torch.float32, torch.float64):
        matrix = covariance
    else:
        matrix = covariance.float()

    # Matches the spirit of the reference implementation. The tiny diagonal
    # perturbation avoids some pathological eigendecomposition behavior while
    # not meaningfully changing the eigenvectors.
    matrix = matrix + 1e-30 * torch.eye(
        matrix.shape[0],
        device=matrix.device,
        dtype=matrix.dtype,
    )

    try:
        _, orthogonal = torch.linalg.eigh(matrix)
    except RuntimeError:
        # Extra fallback for troublesome decompositions.
        _, orthogonal = torch.linalg.eigh(matrix.double())

    # torch.linalg.eigh returns eigenvalues/eigenvectors in ascending order.
    orthogonal = orthogonal.flip(dims=(1,))

    return orthogonal.to(dtype=original_dtype)


def initialize_soap_basis(
    state: MutableMapping[str, object],
) -> None:
    """Compute SOAP's initial eigenbases from its covariance estimates."""
    left_covariance = _state_tensor(
        state,
        "soap_left_covariance",
    )
    right_covariance = _state_tensor(
        state,
        "soap_right_covariance",
    )

    state["soap_left_orthogonal"] = _soap_eigenbasis(
        left_covariance,
    )
    state["soap_right_orthogonal"] = _soap_eigenbasis(
        right_covariance,
    )


def _refresh_soap_axis(
    covariance: torch.Tensor,
    orthogonal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Refresh one SOAP eigenbasis using power iteration followed by QR.

    Returns:
        new_orthogonal:
            Updated orthogonal basis.

        order:
            Permutation used to keep the approximate eigenvectors ordered.
            The Adam second moment must receive the same permutation.
    """
    output_dtype = orthogonal.dtype

    if covariance.dtype in (torch.float32, torch.float64):
        matrix = covariance
    else:
        matrix = covariance.float()

    q = orthogonal.to(dtype=matrix.dtype)

    # Estimate the eigenvalue associated with each current eigenvector.
    eigenvalue_estimates = torch.diag(q.T @ matrix @ q)

    # Keep basis axes consistently ordered from large to small eigenvalue.
    order = torch.argsort(
        eigenvalue_estimates,
        descending=True,
    )

    q = q[:, order]

    # One power iteration.
    q = matrix @ q

    # Restore orthogonality.
    q, _ = torch.linalg.qr(q)

    return q.to(dtype=output_dtype), order


def refresh_soap_basis(
    state: MutableMapping[str, object],
) -> None:
    """Refresh both SOAP eigenbases and reorder the Adam second moment."""
    left_orthogonal = _state_optional_tensor(
        state,
        "soap_left_orthogonal",
    )
    right_orthogonal = _state_optional_tensor(
        state,
        "soap_right_orthogonal",
    )

    if left_orthogonal is None or right_orthogonal is None:
        raise RuntimeError("Cannot refresh SOAP basis before it has been initialized.")

    left_covariance = _state_tensor(
        state,
        "soap_left_covariance",
    )
    right_covariance = _state_tensor(
        state,
        "soap_right_covariance",
    )

    new_left_orthogonal, left_order = _refresh_soap_axis(
        left_covariance,
        left_orthogonal,
    )

    new_right_orthogonal, right_order = _refresh_soap_axis(
        right_covariance,
        right_orthogonal,
    )

    # moment2_ema lives in SOAP coordinates.
    #
    # When eigenvectors are reordered, its axes have to be reordered in the
    # same way. This is what the reference SOAP implementation does.
    moment2_ema = _state_tensor(
        state,
        "moment2_ema",
    )

    reordered = moment2_ema.index_select(0, left_order).index_select(1, right_order)

    moment2_ema.copy_(reordered)

    state["soap_left_orthogonal"] = new_left_orthogonal
    state["soap_right_orthogonal"] = new_right_orthogonal


def update_soap_moments(
    grad: torch.Tensor,
    moment1_ema: torch.Tensor,
    moment2_ema: torch.Tensor,
    left_orthogonal: torch.Tensor,
    right_orthogonal: torch.Tensor,
    betas: tuple[float, float],
    *,
    step_factor: StepFactor = 1.0,
) -> torch.Tensor:
    """Update SOAP's Adam moments.

    Unlike ordinary Adam:

    * moment1_ema tracks the raw gradient in parameter coordinates.
    * moment2_ema tracks the squared gradient in SOAP coordinates.

    Returns the projected gradient.
    """
    beta1, beta2 = betas

    raw_grad = grad.to(dtype=moment1_ema.dtype)

    projected_grad = soap_project(
        grad,
        left_orthogonal,
        right_orthogonal,
    ).to(dtype=moment2_ema.dtype)

    # First moment in ordinary coordinates.
    moment1_ema.lerp_(
        raw_grad,
        step_factor * (1.0 - beta1),
    )

    # Second moment in SOAP coordinates.
    if isinstance(step_factor, (int, float)) and step_factor == 1.0:
        moment2_ema.mul_(beta2).addcmul_(
            projected_grad,
            projected_grad,
            value=1.0 - beta2,
        )
    else:
        moment2_ema.mul_(1.0 - step_factor * (1.0 - beta2))
        moment2_ema.add_(
            step_factor * projected_grad * projected_grad,
            alpha=1.0 - beta2,
        )

    return projected_grad


def soap_direction(
    grad: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    betas: tuple[float, float],
    step: int,
    eps: float,
    step_factor: StepFactor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update SOAP's Adam moments and return its parameter-space direction.

    The basis must already have been initialized.

    ``step`` is the one-based Adam/SOAP update count. The initial gradient
    used only to initialize the SOAP basis does not count.
    """
    if step < 1:
        raise ValueError(f"SOAP step must be one-based and >= 1, got {step}.")

    left_orthogonal = _state_optional_tensor(
        state,
        "soap_left_orthogonal",
    )
    right_orthogonal = _state_optional_tensor(
        state,
        "soap_right_orthogonal",
    )

    if left_orthogonal is None or right_orthogonal is None:
        raise RuntimeError(
            "SOAP basis is not initialized. "
            "Initialize the preconditioner from the first gradient first."
        )

    moment1_ema = _state_tensor(
        state,
        "moment1_ema",
    )
    moment2_ema = _state_tensor(
        state,
        "moment2_ema",
    )

    update_soap_moments(
        grad,
        moment1_ema,
        moment2_ema,
        left_orthogonal,
        right_orthogonal,
        betas,
        step_factor=step_factor,
    )

    # First moment is maintained in ordinary coordinates, so project it into
    # the current SOAP basis before applying Adam's coordinate-wise scaling.
    moment1_projected = soap_project(
        moment1_ema,
        left_orthogonal,
        right_orthogonal,
    )

    bias_correction1, _ = adam_bias_corrections(
        betas,
        step,
    )

    denom = adam_denominator(
        moment2_ema,
        beta2=betas[1],
        step=step,
        eps=eps,
    )

    projected_direction = moment1_projected.div(bias_correction1).div(
        denom.to(dtype=moment1_projected.dtype)
    )

    # Adam happened in SOAP coordinates. Return the result to ordinary
    # parameter coordinates.
    direction = soap_project_back(
        projected_direction,
        left_orthogonal,
        right_orthogonal,
    )

    return direction.to(dtype=moment1_ema.dtype), denom


def apply_soap_update(
    target: torch.Tensor,
    grad: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    betas: tuple[float, float],
    step: int,
    eps: float,
    step_size: StepFactor,
    step_factor: StepFactor = 1.0,
) -> torch.Tensor:
    """Apply one SOAP update to ``target``.

    Weight decay is intentionally not handled here. Apply your existing
    AdamW-style decoupled weight decay in the optimizer itself.
    """
    direction, denom = soap_direction(
        grad,
        state,
        betas=betas,
        step=step,
        eps=eps,
        step_factor=step_factor,
    )

    if isinstance(step_size, torch.Tensor):
        target.add_(direction * (-step_size))
    else:
        target.add_(
            direction,
            alpha=-step_size,
        )

    return denom


def update_soap_preconditioner(
    grad: torch.Tensor,
    state: MutableMapping[str, object],
    *,
    beta: float,
    step: int,
    precondition_frequency: int,
    step_factor: StepFactor = 1.0,
) -> bool:
    """Update SOAP covariance statistics and, when needed, its basis.

    This should be called *after* the parameter update, except on the very
    first gradient, where it initializes the basis and the parameter update is
    skipped.

    Returns:
        True if this call initialized SOAP's basis for the first time.
        The caller should skip the parameter update on that first gradient.
    """
    if not 0.0 <= beta < 1.0:
        raise ValueError(f"SOAP covariance beta must be in [0, 1), got {beta}.")

    if precondition_frequency < 1:
        raise ValueError("precondition_frequency must be >= 1.")

    if _step_factor_is_zero(step_factor):
        return False

    left_covariance = _state_tensor(
        state,
        "soap_left_covariance",
    )
    right_covariance = _state_tensor(
        state,
        "soap_right_covariance",
    )

    update_soap_covariances(
        grad,
        left_covariance,
        right_covariance,
        beta,
        step_factor=step_factor,
    )

    if not soap_is_initialized(state):
        initialize_soap_basis(state)
        return True

    # Match the reference SOAP sequencing:
    #
    # update parameters
    # -> update covariance with current gradient
    # -> periodically update Q
    if step > 0 and step % precondition_frequency == 0:
        refresh_soap_basis(state)

    return False
