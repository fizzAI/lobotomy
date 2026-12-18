"""Shared optimizer ``step`` call mechanics."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, TypeVar

import torch

F = TypeVar("F", bound=Callable[..., Any])


def with_closure(fn: F) -> F:
    """Evaluate an optional closure and publish its loss before stepping."""

    @functools.wraps(fn)
    def wrapper(self, closure=None, *args, **kwargs):  # type: ignore[no-untyped-def]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
            if loss is not None and hasattr(type(self), "latest_loss"):
                self.latest_loss = loss
        result = fn(self, *args, **kwargs)
        return loss if loss is not None else result

    return wrapper  # type: ignore[return-value]
