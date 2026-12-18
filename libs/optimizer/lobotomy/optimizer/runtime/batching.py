"""Batching helpers for multi-tensor (``torch._foreach_*``) optimizer updates."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from typing import TypeVar

import torch

T = TypeVar("T")


def tensor_update_key(*tensors: torch.Tensor) -> tuple[object, ...]:
    """Describe the device and dtype of every tensor feeding one update.

    Multi-tensor ops apply one scalar across a whole tensor list and require
    every entry of each list to share one device and dtype, so tensors may
    only share an update batch when all of these match.
    """
    return tuple((tensor.device, tensor.dtype) for tensor in tensors)


def batch_by(items: Iterable[T], key: Callable[[T], Hashable]) -> Iterable[list[T]]:
    """Group *items* into non-empty batches with equal ``key`` values.

    Batches come back in first-seen key order and keep the original item
    order within each batch. Optimizer loops use this to split parameters
    into sets whose updates share every scalar, device, and dtype.
    """
    batches: dict[Hashable, list[T]] = {}
    for item in items:
        batches.setdefault(key(item), []).append(item)
    return batches.values()


def stack_state_tensors(values: list[torch.Tensor]) -> torch.Tensor:
    """Stack state, reusing adjacent views of an existing batch allocation.

    The result may alias its inputs. Optimizer state can retain the returned
    tensor's slices to avoid copying large factors again on subsequent steps.
    Missing gradients or changed groups simply rebuild the affected batches.
    """
    if not values:
        raise ValueError("Cannot stack an empty tensor list.")
    first = values[0]
    if len(values) == 1:
        return first.unsqueeze(0)
    stride = first.numel()
    dense = first.is_contiguous() or (first.ndim == 2 and first.mT.is_contiguous())
    if dense and all(
        value.shape == first.shape
        and value.dtype == first.dtype
        and value.device == first.device
        and value.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
        and value.stride() == first.stride()
        and value.storage_offset() == first.storage_offset() + index * stride
        for index, value in enumerate(values)
    ):
        return first.as_strided((len(values), *first.shape), (stride, *first.stride()))
    return torch.stack(values)
