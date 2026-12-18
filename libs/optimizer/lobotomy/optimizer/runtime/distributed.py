"""Local and distributed tensor operations used by optimizers."""

from __future__ import annotations

from typing import Any

import torch

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # pragma: no cover - compatibility with older torch releases
    try:
        from torch.distributed._tensor import DTensor
    except ImportError:
        DTensor = None  # type: ignore[assignment,misc]


def is_dtensor(value: Any) -> bool:
    """Return whether ``value`` is a DTensor without requiring DTensor support."""
    return DTensor is not None and isinstance(value, DTensor)


def get_local_tensor(value: torch.Tensor) -> torch.Tensor:
    """Unwrap a DTensor to its local shard, or return an ordinary tensor as-is."""
    if is_dtensor(value):
        return value.to_local()
    return value


def _from_local_like(local: torch.Tensor, reference: torch.Tensor):
    """Give a local tensor the DTensor layout and metadata of ``reference``."""
    if not is_dtensor(reference):
        raise TypeError("reference must be a DTensor")
    return DTensor.from_local(  # type: ignore[union-attr]
        local,
        device_mesh=reference.device_mesh,
        placements=reference.placements,
        run_check=False,
        shape=reference.shape,
        stride=reference.stride(),
    )


def global_dot(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute an FP32 dot product, reducing DTensor shards when needed."""
    distributed_reference = left if is_dtensor(left) else right if is_dtensor(right) else reference
    if is_dtensor(distributed_reference):
        left_dt = left if is_dtensor(left) else _from_local_like(left, distributed_reference)
        right_dt = right if is_dtensor(right) else _from_local_like(right, distributed_reference)
        return (left_dt.float() * right_dt.float()).sum().full_tensor()

    return torch.dot(left.reshape(-1).float(), right.reshape(-1).float())


def global_abs_sum(
    value: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute an FP32 L1 sum, reducing DTensor shards when needed."""
    distributed_reference = value if is_dtensor(value) else reference
    if is_dtensor(distributed_reference):
        value_dt = value if is_dtensor(value) else _from_local_like(value, distributed_reference)
        return value_dt.float().abs().sum().full_tensor()
    return value.float().abs().sum()


def global_sum(
    value: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum every element, reducing DTensor shards when needed.

    ``reference`` supplies the DTensor layout when ``value`` is a local shard
    of that DTensor. The dtype is preserved (unlike :func:`global_dot`).
    """
    distributed_reference = value if is_dtensor(value) else reference
    if is_dtensor(distributed_reference):
        if not is_dtensor(value):
            value = _from_local_like(value, distributed_reference)
        return value.sum().full_tensor()
    return value.sum()


def global_norm(
    value: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute an L2 norm over the whole tensor, reducing DTensor shards when needed.

    ``reference`` supplies the DTensor layout when ``value`` is a local shard
    of that DTensor. The dtype is preserved; callers pass at least FP32 values
    so shard-local square sums cannot overflow low-precision ranges.
    """
    distributed_reference = value if is_dtensor(value) else reference
    if is_dtensor(distributed_reference):
        if not is_dtensor(value):
            value = _from_local_like(value, distributed_reference)
        return (value * value).sum().full_tensor().sqrt()
    return torch.linalg.vector_norm(value)
