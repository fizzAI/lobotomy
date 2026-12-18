"""Orthogonalization policy and grouped execution for Muon directions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch

from ..runtime.distributed import _from_local_like, is_dtensor
from .newton_schulz import POLAR_EXPRESS, zeropower_via_newtonschulz5

OrthogonalizationMethod = Literal["gram", "standard"]
OrthogonalizeFn = Callable[..., torch.Tensor]
_ORTHOGONALIZATION_METHODS = ("gram", "standard")


def normalize_orthogonalization_method(method: str) -> OrthogonalizationMethod:
    """Validate and normalize an orthogonalization method."""
    if method not in _ORTHOGONALIZATION_METHODS:
        choices = ", ".join(repr(item) for item in _ORTHOGONALIZATION_METHODS)
        raise ValueError(f"Unknown orthogonalization method: {method!r}. Choose from {choices}.")
    return cast("OrthogonalizationMethod", method)


def validate_ns_steps(steps: int) -> None:
    """Validate a requested length of the published coefficient sequence."""
    if not 1 <= steps <= len(POLAR_EXPRESS):
        raise ValueError(
            f"ns_steps must be between 1 and {len(POLAR_EXPRESS)} for the "
            f"published Polar Express coefficient sequence, got {steps}."
        )


def orthogonalize(
    direction: torch.Tensor,
    ns_fn: OrthogonalizeFn = zeropower_via_newtonschulz5,
    *,
    reference: torch.Tensor | None = None,
    device_mesh: Any = None,
    **ns_kwargs: Any,
) -> torch.Tensor:
    """Orthogonalize a global matrix and return the caller's local shard."""
    input_is_dtensor = is_dtensor(direction)
    distributed_reference = direction if input_is_dtensor else reference
    if is_dtensor(distributed_reference):
        if device_mesh is not None and distributed_reference.device_mesh != device_mesh:
            raise ValueError("DTensor parameter uses a different mesh than distributed_mesh")
        direction_dt = (
            direction
            if is_dtensor(direction)
            else _from_local_like(direction, distributed_reference)
        )
        direction_full = direction_dt.full_tensor()
        result_full = ns_fn(direction_full, **ns_kwargs)

        # Imported lazily so importing the optimizers does not require DTensor support.
        try:
            from torch.distributed.tensor import DTensor, Replicate
        except ImportError:  # pragma: no cover - older torch compatibility
            from torch.distributed._tensor import DTensor, Replicate

        replicated = DTensor.from_local(
            result_full,
            device_mesh=distributed_reference.device_mesh,
            placements=[Replicate() for _ in distributed_reference.placements],
            run_check=False,
        )
        redistributed = replicated.redistribute(placements=distributed_reference.placements)
        return redistributed if input_is_dtensor else redistributed.to_local()
    return ns_fn(direction, **ns_kwargs)


@dataclass(frozen=True)
class OrthogonalizationRequest:
    """One direction submitted to grouped orthogonalization."""

    source: torch.Tensor
    reference: torch.Tensor
    steps: int
    eps: float
    scale: float = 1.0


def _scale_result(result: torch.Tensor, scale: float) -> torch.Tensor:
    return result if scale == 1.0 else result * scale


def orthogonalize_grouped(
    requests: Sequence[OrthogonalizationRequest],
    *,
    method: OrthogonalizationMethod,
    device_mesh: Any = None,
    single_fn: OrthogonalizeFn = orthogonalize,
    batched_fn: OrthogonalizeFn = zeropower_via_newtonschulz5,
) -> list[torch.Tensor]:
    """Orthogonalize compatible directions together and preserve input order.

    DTensor-backed directions intentionally receive distinct grouping keys. Their
    global matrices may have matching shapes while their local shards or layouts
    differ, and the single-direction path performs the required redistribution.
    """
    method = normalize_orthogonalization_method(method)
    results: list[torch.Tensor | None] = [None] * len(requests)
    groups: dict[tuple, list[tuple[int, OrthogonalizationRequest]]] = {}

    for index, request in enumerate(requests):
        validate_ns_steps(request.steps)
        source = request.source
        key = (
            tuple(source.shape),
            source.device,
            source.dtype,
            request.steps,
            request.eps,
            id(request.reference) if is_dtensor(request.reference) else None,
        )
        groups.setdefault(key, []).append((index, request))

    for (_, _, _, steps, eps, _), entries in groups.items():
        if len(entries) == 1:
            index, request = entries[0]
            result = single_fn(
                request.source,
                batched_fn,
                reference=request.reference,
                device_mesh=device_mesh,
                steps=steps,
                eps=eps,
                method=method,
            )
            results[index] = _scale_result(result, request.scale)
            continue

        batch = torch.stack([request.source for _, request in entries])
        batch_results = batched_fn(batch, steps=steps, eps=eps, method=method)
        for result, (index, request) in zip(batch_results, entries):
            results[index] = _scale_result(result, request.scale)

    if any(result is None for result in results):  # pragma: no cover - invariant
        raise RuntimeError("Grouped orthogonalization did not produce every result.")
    return cast("list[torch.Tensor]", results)
