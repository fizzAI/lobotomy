import dataclasses
from collections.abc import Sequence
from typing import Any, TypeVar

import torch

T = TypeVar("T")


def apply_to_tensors(fn, container: Any) -> None:
    """
    Recursively apply ``fn`` to all tensors in a container.
    """
    if isinstance(container, torch.Tensor):
        fn(container)
    elif isinstance(container, (list, tuple, set)):
        for x in container:
            apply_to_tensors(fn, x)
    elif isinstance(container, dict):
        for k, v in container.items():
            apply_to_tensors(fn, k)
            apply_to_tensors(fn, v)
    elif hasattr(container, "__dataclass_fields__"):
        for f in dataclasses.fields(container):
            name = f.name
            apply_to_tensors(fn, getattr(container, name))
    elif hasattr(container, "__next__"):
        for x in container:
            apply_to_tensors(fn, x)


def move_to_device[T](o: T, device: torch.device, non_blocking: bool | None = None) -> T:
    """
    Move a tensor or container of tensors to the given device.

    :param o: The object to move.
    :param device: The device to move to.
    """
    if non_blocking is None:
        non_blocking = device.type not in ("cpu", "mps")
    if isinstance(o, torch.Tensor):
        return o.to(device, non_blocking=non_blocking)  # type: ignore[return-value]
    if isinstance(o, dict):
        return {k: move_to_device(v, device) for k, v in o.items()}  # type: ignore[return-value]
    if isinstance(o, list):
        return [move_to_device(x, device) for x in o]  # type: ignore[return-value]
    if isinstance(o, tuple):
        return tuple(move_to_device(x, device) for x in o)  # type: ignore[return-value]
    return o


@torch.compiler.disable
def mark_dynamic(x: torch.Tensor, dim: int | Sequence[int], strict: bool = True):
    """
    Mark a tensor as having dynamic sizes for ``torch.compile()``.
    """
    if strict:
        # torch documents these entry points under ``torch._dynamo`` and exposes no
        # alias on ``torch.compiler``.
        torch._dynamo.mark_dynamic(x, dim)  # noqa: SLF001
    else:
        torch._dynamo.maybe_mark_dynamic(x, dim)  # noqa: SLF001


def get_element_size(dtype: torch.dtype) -> int:
    """
    Get the size in bytes of element of the given PyTorch dtype.
    """
    return torch.empty(0, dtype=dtype).element_size()
