"""Helpers for optimizer-global metadata stored in parameter state dictionaries."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any


def first_parameter_state(
    param_groups,
    state: Mapping[Any, MutableMapping[str, Any]],
    *,
    required_key: str | None = None,
) -> MutableMapping[str, Any] | None:
    """Return the first existing parameter state, optionally containing a key."""
    for group in param_groups:
        for parameter in group["params"]:
            parameter_state = state.get(parameter)
            if parameter_state is None:
                continue
            if required_key is None or required_key in parameter_state:
                return parameter_state
    return None
