"""Small matrix operations used by PoLoRA.

The eight-step PolarExpress schedule follows the paper's reference implementation
(https://github.com/nikhilgsh/polora, Apache-2.0). All operations run in fp32.
"""

from __future__ import annotations

import torch

# Quintic coefficients for a matrix sign on singular values in [1e-3, 1].
_POLAR_EXPRESS_RAW = (
    (8.31968561540051, -23.85945031896673, 17.53144504181025),
    (4.123266419055485, -2.980709974760902, 0.5520797360741728),
    (3.9656114721772022, -2.941248486368672, 0.5589295013119786),
    (3.3312009004415994, -2.4980080275937966, 0.5111272954169234),
    (2.320007312889811, -1.6862169729967622, 0.42068027340235137),
    (1.8951443404954809, -1.2722050191923813, 0.377227344813122),
    (1.875006772051659, -1.250007524486259, 0.37500075245392533),
    (1.8750008025096776, -1.2500016050034328, 0.375000802493755),
)

# Keep the schedules materialized.  ``_coefficients`` used to recompute three
# powers of the safety factor on every matrix operation, which is needlessly
# expensive because the schedule is fixed and only has eight entries.  The
# final step is intentionally unscaled for every requested schedule length.
_POLAR_EXPRESS = []
for _steps in range(1, len(_POLAR_EXPRESS_RAW) + 1):
    schedule = []
    for _index, (_a, _b, _c) in enumerate(_POLAR_EXPRESS_RAW[:_steps]):
        if _index < _steps - 1:
            schedule.append((_a / 1.01, _b / 1.01**3, _c / 1.01**5))
        else:
            schedule.append((_a, _b, _c))
    _POLAR_EXPRESS.append(tuple(schedule))
_POLAR_EXPRESS = tuple(_POLAR_EXPRESS)

# LoRA ranks are normally small.  For these matrices an eigendecomposition is
# cheaper than eight quintic Gram-map iterations, while producing the same
# polar/inverse-square-root result to fp32 precision.  Larger ranks retain
# PolarExpress because its fixed polynomial schedule scales better there.
_EIGH_RANK_LIMIT = 32
_GRAM_NORM_RANK_LIMIT = 128


def _coefficients(steps: int):
    if not 1 <= steps <= len(_POLAR_EXPRESS_RAW):
        raise ValueError(f"ns_steps must be between 1 and 8, got {steps}.")
    return _POLAR_EXPRESS[steps - 1]


def _gram_maps(gram: torch.Tensor, steps: int) -> torch.Tensor:
    """Accumulate quintic maps on a small Gram matrix."""
    # Building ``a * eye + b * gram`` allocates two temporary matrices per
    # iteration.  The diagonal update below produces the same matrix with one
    # temporary and also avoids constructing an identity matrix on every call.
    identity = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    if gram.ndim == 2:
        accumulator = identity
    else:
        accumulator = identity.expand(*gram.shape[:-2], -1, -1).clone()
    for a, b, c in _coefficients(steps):
        transform = (gram @ gram).mul_(c).add_(gram, alpha=b)
        transform.diagonal(dim1=-2, dim2=-1).add_(a)
        accumulator = transform @ accumulator
        gram = transform @ gram @ transform
    return accumulator


def _eigh_inverse_sqrt(matrix: torch.Tensor) -> torch.Tensor:
    """Return an fp32 inverse square root for one or more small matrices."""
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    return _inverse_sqrt_from_eigen(eigenvalues, eigenvectors)


def _inverse_sqrt_from_eigen(
    eigenvalues: torch.Tensor,
    eigenvectors: torch.Tensor,
) -> torch.Tensor:
    """Build an inverse square root from an eigendecomposition."""
    inverse_values = eigenvalues.clamp_min(torch.finfo(torch.float32).tiny).rsqrt()
    if inverse_values.ndim > 1:
        inverse_values = inverse_values.unsqueeze(-2)
    return (eigenvectors * inverse_values) @ eigenvectors.transpose(-2, -1)


def damped_inverse_sqrt(
    matrix: torch.Tensor,
    *,
    delta: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a damped inverse square root and its undamped spectral norm.

    The optimizer uses this fused path for the default small-rank case.  The
    damping shift is a multiple of the identity, so the same eigensystem can
    be reused for both the norm and inverse square root.
    """
    matrix = matrix.float()
    matrix = (matrix + matrix.transpose(-2, -1)) * 0.5
    scale = matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps)
    if scale.ndim == 0:
        scale_view = scale
    else:
        scale_view = scale.unsqueeze(-1).unsqueeze(-1)
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix / scale_view)
    largest = eigenvalues[..., -1].clamp_min(0)
    damping = torch.maximum(
        delta * largest,
        eps / scale,
    )
    shifted = eigenvalues + (damping if damping.ndim == 0 else damping.unsqueeze(-1))
    inverse = _inverse_sqrt_from_eigen(shifted, eigenvectors)
    return inverse / scale_view.sqrt(), largest * scale


def matrix_sign(matrix: torch.Tensor, *, steps: int = 8) -> torch.Tensor:
    """Approximate the polar factor using the smaller fp32 Gram matrix."""
    matrix = matrix.float()
    if matrix.ndim == 2:
        if matrix.shape[0] > matrix.shape[1]:
            return matrix_sign(matrix.T, steps=steps).T
        scale = torch.linalg.vector_norm(matrix)
        normalized = matrix / scale.clamp_min(torch.finfo(torch.float32).tiny)
    else:
        if matrix.shape[-2] > matrix.shape[-1]:
            return matrix_sign(matrix.transpose(-2, -1), steps=steps).transpose(-2, -1)
        scale = torch.linalg.vector_norm(matrix, dim=(-2, -1), keepdim=True)
        normalized = matrix / scale.clamp_min(torch.finfo(torch.float32).tiny)
    if steps == len(_POLAR_EXPRESS_RAW) and matrix.shape[-2] <= _EIGH_RANK_LIMIT:
        gram = normalized @ normalized.transpose(-2, -1)
        inverse = _eigh_inverse_sqrt(gram)
        return inverse @ normalized
    return _gram_maps(normalized @ normalized.transpose(-2, -1), steps) @ normalized


def inverse_sqrt(matrix: torch.Tensor, *, steps: int = 8) -> torch.Tensor:
    """Inverse square root of a positive definite fp32 matrix via Gram NS."""
    matrix = matrix.float()
    matrix = (matrix + matrix.transpose(-2, -1)) * 0.5
    scale = matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    if scale.ndim == 0:
        scale_view = scale
    else:
        scale_view = scale.unsqueeze(-1).unsqueeze(-1)
    normalized = matrix / scale_view
    if steps == len(_POLAR_EXPRESS_RAW) and matrix.shape[-2] <= _EIGH_RANK_LIMIT:
        inverse = _eigh_inverse_sqrt(normalized)
        return inverse / scale_view.sqrt()
    return _gram_maps(normalized, steps) / scale_view.sqrt()


def spectral_norm_from_gram(
    matrix: torch.Tensor,
    state: dict,
    key: str,
    *,
    iterations: int | None = None,
    symmetric: bool = False,
) -> torch.Tensor:
    """Estimate a matrix spectral norm from its small Gram matrix.

    PoLoRA factors are usually ``rank x width`` or ``width x rank`` with a
    small rank.  Power iteration therefore performs many expensive matrix
    vector products.  Forming the rank-sized Gram matrix once and taking its
    largest eigenvalue is both faster and more accurate for this workload.
    The state key is retained as a normalized vector for checkpoint and state
    compatibility with :func:`spectral_norm`.
    """
    # Preserve the original tunable power-method behavior for callers that
    # explicitly request a short estimate.  The default eight iterations use
    # the faster exact small-Gram path below.
    if iterations is not None and iterations < len(_POLAR_EXPRESS_RAW):
        return spectral_norm(matrix, state, key, iterations=iterations)

    matrix = matrix.float()
    if matrix.shape[0] > matrix.shape[1]:
        matrix = matrix.T

    if matrix.shape[0] > _GRAM_NORM_RANK_LIMIT:
        return spectral_norm(
            matrix,
            state,
            key,
            iterations=8 if iterations is None else iterations,
        )

    if symmetric:
        # Curvature matrices are already positive semidefinite.  Avoid
        # squaring them again just to recover the same largest eigenvalue.
        eigenvalues = torch.linalg.eigvalsh((matrix + matrix.T) * 0.5)
        largest = eigenvalues[-1].clamp_min(0)
    else:
        gram = matrix @ matrix.T
        eigenvalues = torch.linalg.eigvalsh(gram)
        largest = eigenvalues[-1].clamp_min(0)

    # Keep the same warm-start state contract as the power-method helper.  It
    # is not needed by the eigensolver, but preserving it avoids changing
    # optimizer checkpoints and gives callers a useful diagnostic vector.
    vector = state.get(key)
    if (
        not isinstance(vector, torch.Tensor)
        or vector.shape != (matrix.shape[0],)
        or vector.device != matrix.device
        or vector.dtype != matrix.dtype
    ):
        vector = matrix.sum(dim=1)
        if torch.linalg.vector_norm(vector) == 0:
            vector = torch.zeros_like(vector)
            vector[0] = 1
        state[key] = vector / torch.linalg.vector_norm(vector).clamp_min(1e-30)
    return largest if symmetric else largest.sqrt()


def spectral_norm(
    matrix: torch.Tensor,
    state: dict,
    key: str,
    *,
    iterations: int = 8,
) -> torch.Tensor:
    """Guarded, warm-started power estimate of the largest singular value."""
    matrix = matrix.float()
    if matrix.shape[0] > matrix.shape[1]:
        matrix = matrix.T
    row_norms = torch.linalg.vector_norm(matrix, dim=1)
    lower_bound = row_norms.max()
    vector = state.get(key)
    if (
        vector is None
        or vector.shape != (matrix.shape[0],)
        or not torch.isfinite(vector).all()
        or torch.linalg.vector_norm(vector) == 0
    ):
        vector = matrix.sum(dim=1)
        if torch.linalg.vector_norm(vector) == 0:
            vector = row_norms
    vector = vector / torch.linalg.vector_norm(vector).clamp_min(1e-30)
    for _ in range(iterations):
        next_vector = matrix @ (matrix.T @ vector)
        vector = next_vector / torch.linalg.vector_norm(next_vector).clamp_min(1e-30)
    state[key] = vector
    return torch.maximum(torch.linalg.vector_norm(matrix.T @ vector), lower_bound)
