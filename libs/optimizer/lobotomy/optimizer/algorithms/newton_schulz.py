"""Newton-Schulz orthogonalization.

Two variants: standard (full n x m iteration) and gram (iterates on the small
n x n Gram matrix, faster for rectangular matrices). Both use Polar Express
coefficients (Amsel et al., 2025).
"""

from __future__ import annotations

import torch

# Polar Express coefficients (Amsel et al., 2025, https://arxiv.org/abs/2505.16932).
# Used as the default over the original quintic for better convergence properties.
POLAR_EXPRESS: list[tuple[float, float, float]] = [
    (7.892582874424408, -20.38301394587957, 13.555306149406924),
    (3.911484868135431, -2.5464635929060884, 0.4268988319673074),
    (3.760657955697423, -2.512819018216563, 0.4323647349070073),
    (3.160399673686287, -2.149649518898498, 0.3996366907664389),
    (2.1910971618617303, -1.441662010214663, 0.328146487623155),
]

# Original quintic coefficients (Bernstein & Newhouse, 2024)
QUINTIC: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


def _coeffs(t: int) -> tuple[float, float, float]:
    """Get the (a, b, c) coefficients for iteration t."""
    if not 0 <= t < len(POLAR_EXPRESS):
        raise ValueError(f"Polar Express defines {len(POLAR_EXPRESS)} iterations; got index {t}.")
    return POLAR_EXPRESS[t]


def _validate_steps(steps: int) -> None:
    if not 1 <= steps <= len(POLAR_EXPRESS):
        raise ValueError(
            f"steps must be between 1 and {len(POLAR_EXPRESS)} for the "
            f"published Polar Express coefficient sequence, got {steps}."
        )


def standard_newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Standard Newton-Schulz on one matrix or a batch of matrices."""
    if G.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D tensor, got {G.ndim}D")
    _validate_steps(steps)
    original_dtype = G.dtype
    X = G.float()
    if G.ndim == 2:
        X = X / (X.norm() + eps)
    else:
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    X = X.to(torch.float16)
    if G.size(-2) > G.size(-1):
        X = X.transpose(-2, -1)
    for t in range(steps):
        a, b, c = _coeffs(t)
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.transpose(-2, -1)
    return X.to(original_dtype)


def gram_newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Gram Newton-Schulz: iterates on the n x n Gram matrix XX^T for rectangular speedup."""
    if G.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got {G.ndim}D")
    _validate_steps(steps)
    original_dtype = G.dtype
    n, m = G.shape

    X = G.float()
    X = X / (X.norm() + eps)
    X = X.to(torch.float16)
    tall = n > m
    if tall:
        X = X.T
        n, m = m, n

    # R_0 = X X^T
    R = X @ X.T
    I = torch.eye(n, device=X.device, dtype=X.dtype)
    Q = I.clone()

    restart_at = {2}  # restart at iteration 3 (0-indexed) for stability
    for t in range(steps):
        a, b, c = _coeffs(t)
        if t in restart_at and t > 0:
            # Restart: re-materialize X from Q and recompute Gram
            X = Q @ X
            R = X @ X.T
            Q.copy_(I)

        # Z_t = a*I + b*R + c*R^2
        R2 = R @ R
        Z = a * I
        Z.add_(R, alpha=b)
        Z.add_(R2, alpha=c)

        # Q_t = Q_{t-1} * Z_t
        Q = Q @ Z

        # R_t = Z_t * R_{t-1} * Z_t (only needed for next iteration)
        if t < steps - 1:
            R = Z @ R @ Z

    # Q @ X gives the orthogonalized result
    result = Q @ X
    if tall:
        result = result.T
    return result.to(original_dtype)


def gram_newton_schulz_batched(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Batched Gram Newton-Schulz: processes a batch of matrices in parallel.

    Args:
        G: (batch, n, m) tensor of matrices to orthogonalize.
        steps: Number of NS iterations.
        eps: Small constant for numerical stability.

    Returns:
        (batch, n, m) tensor of orthogonalized matrices.
    """
    if G.ndim != 3:
        raise ValueError(f"Expected 3D tensor (batch, n, m), got {G.ndim}D")
    _validate_steps(steps)
    original_dtype = G.dtype
    batch, n, m = G.shape

    X = G.float()
    norms = X.norm(dim=(-2, -1), keepdim=True)
    X = X / (norms + eps)
    X = X.to(torch.float16)
    tall = n > m
    if tall:
        X = X.transpose(-2, -1)
        n, m = m, n

    # R_0 = X X^T
    R = X @ X.transpose(-2, -1)
    I = torch.eye(n, device=X.device, dtype=X.dtype).unsqueeze(0).expand(batch, -1, -1)
    Q = I.clone()

    restart_at = {2}
    for t in range(steps):
        a, b, c = _coeffs(t)
        if t in restart_at and t > 0:
            X = Q @ X
            R = X @ X.transpose(-2, -1)
            Q = I.clone()

        R2 = R @ R
        Z = a * I
        Z.add_(R, alpha=b)
        Z.add_(R2, alpha=c)

        Q = Q @ Z

        if t < steps - 1:
            R = Z @ R @ Z

    result = Q @ X
    if tall:
        result = result.transpose(-2, -1)
    return result.to(original_dtype)


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    method: str = "gram",
) -> torch.Tensor:
    """Orthogonalize G via Newton-Schulz. Uses optimized kernels from gram-newton-schulz if installed."""
    if G.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D tensor, got {G.ndim}D")
    _validate_steps(steps)
    if method == "gram":
        # Try optimized Gram NS package (Hopper/Blackwell with CuTeDSL kernels)
        try:
            # pyrefly: ignore [missing-import]
            from gram_newton_schulz import GramNewtonSchulz

            # pyrefly: ignore [missing-import]
            from gram_newton_schulz.coefficients import POLAR_EXPRESS_COEFFICIENTS

            if G.is_cuda:
                cache_key = (steps, eps)
                if not hasattr(zeropower_via_newtonschulz5, "_gns_cache"):
                    zeropower_via_newtonschulz5._gns_cache = {}  # type: ignore[attr-defined]
                gns_cache = zeropower_via_newtonschulz5._gns_cache  # type: ignore[attr-defined]
                if cache_key not in gns_cache:
                    coeffs = list(POLAR_EXPRESS_COEFFICIENTS[:steps])
                    gns_cache[cache_key] = GramNewtonSchulz(
                        ns_epsilon=eps,
                        ns_coefficients=coeffs,
                        gram_newton_schulz_reset_iterations=[2],
                        compile_kwargs=None,
                    )
                return gns_cache[cache_key](G)
        except ImportError:
            pass
        if G.ndim == 3:
            return gram_newton_schulz_batched(G, steps=steps, eps=eps)
        return gram_newton_schulz(G, steps=steps, eps=eps)
    if method == "standard":
        return standard_newton_schulz(G, steps=steps, eps=eps)
    raise ValueError(f"Unknown method: {method!r}. Use 'gram' or 'standard'.")
