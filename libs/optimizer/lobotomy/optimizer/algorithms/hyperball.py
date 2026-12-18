"""Frobenius-normalized steps with a fixed-radius base iterate.

Implements Equation 1 of https://arxiv.org/abs/2606.16899. Schedule-Free
uses this as its base optimizer; its averages are deliberately not projected.
"""

from __future__ import annotations

import torch

from ..runtime.distributed import global_dot, global_norm, global_sum


def project_hyperball_query(
    trial: torch.Tensor,
    radius: float | torch.Tensor,
    *,
    fallback: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a full matrix onto its radius, returning its pre-projection norm too.

    A zero trial or radius preserves ``fallback``, matching Hyperball's
    degenerate-update convention. Callers supply at least FP32 tensors.
    DTensor norms reduce across FSDP shards, so every rank projects with the
    whole matrix's norm.
    """
    norm = global_norm(trial)
    safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    projected = trial * (radius / safe_norm)
    return torch.where((norm > 0) & (radius > 0), projected, fallback), norm


def hyperball_projection_jvp(
    trial: torch.Tensor,
    direction: torch.Tensor,
    radius: float | torch.Tensor,
) -> torch.Tensor:
    """Differentiate R * trial / ||trial|| along ``direction``.

    This is the sensitivity of a projected Mechanic query to its scalar
    scale, where ``direction`` is the previous cumulative displacement.
    The zero-trial/radius fallback has zero sensitivity. DTensor operands
    reduce their norm and tangent sums across FSDP shards.
    """
    norm = global_norm(trial)
    safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    unit = trial / safe_norm
    tangent = direction - unit * global_sum(unit * direction)
    return torch.where(
        (norm > 0) & (radius > 0),
        (radius / safe_norm) * tangent,
        torch.zeros_like(direction),
    )


def hyperball_scale(
    direction: torch.Tensor, radius: float, *, reference: torch.Tensor
) -> torch.Tensor:
    """Return R / ||direction|| over the whole matrix, or zero for no update."""
    norm = global_dot(direction, direction, reference=reference).sqrt()
    safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    return torch.where(norm > 0, radius / safe_norm, torch.zeros_like(norm))


def hyperball_step(
    base: torch.Tensor,
    direction: torch.Tensor,
    *,
    alpha: float,
    radius: float,
    scale: torch.Tensor,
    reference: torch.Tensor,
) -> None:
    """Step z along R-normalized direction, then project z back to radius R.

    If the trial point is exactly zero (a radial step of relative length one),
    keep the previous base iterate rather than choosing an arbitrary direction.
    Zero directions and zero step sizes leave the base unchanged.
    """
    if alpha == 0.0:
        return
    trial = base - alpha * scale * direction
    norm = global_dot(trial, trial, reference=reference).sqrt()
    safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    projected = trial * (radius / safe_norm)
    base.copy_(torch.where((norm > 0) & (scale > 0), projected, base))
