"""Shared Muon parameter routing, state, and learning-rate policy."""

from __future__ import annotations

import math
from collections.abc import MutableMapping
from enum import Enum
from typing import Optional

import torch

from .adam import init_adam_state
from .orthogonalization import validate_ns_steps
from .weight_decay import normalize_weight_decay_groups


class MuonAdjustLRStrategy(str, Enum):
    spectral_norm = "spectral_norm"
    rms_norm = "rms_norm"


MuonAdjustLR = Optional[str | MuonAdjustLRStrategy]


def normalize_muon_adjust_lr(adjust_lr: MuonAdjustLR) -> str | None:
    """Validate the Muon LR-adjustment policy and return checkpoint-safe data."""
    if adjust_lr is None:
        return None
    if isinstance(adjust_lr, str):
        adjust_lr = MuonAdjustLRStrategy(adjust_lr)
    return adjust_lr.value


def muon_lr_adjust_ratio(p: torch.Tensor, adjust_lr: MuonAdjustLR) -> float:
    """Return the shape-dependent multiplier for a Muon parameter update."""
    normalized = normalize_muon_adjust_lr(adjust_lr)
    if normalized is None:
        return 1.0
    if normalized == MuonAdjustLRStrategy.rms_norm.value:
        return 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
    fan_out, fan_in = p.shape[0], p.shape[1]
    return math.sqrt(fan_out / fan_in)


def normalize_muon_param_groups(param_groups) -> None:
    """Normalize Muon groups and route non-matrix parameters to AdamW."""
    normalize_weight_decay_groups(param_groups)
    index = 0
    while index < len(param_groups):
        group = param_groups[index]
        group["adjust_lr"] = normalize_muon_adjust_lr(group.get("adjust_lr"))
        validate_ns_steps(int(group["ns_steps"]))
        algorithm = group.setdefault("algorithm", "muon")
        if algorithm not in ("muon", "adamw"):
            raise ValueError(f"Unknown algorithm: {algorithm}")

        if algorithm == "muon":
            matrix_params = [p for p in group["params"] if p.ndim == 2]
            other_params = [p for p in group["params"] if p.ndim != 2]
            if other_params:
                if matrix_params:
                    group["params"] = matrix_params
                    adamw_group = {key: value for key, value in group.items() if key != "params"}
                    adamw_group["params"] = other_params
                    adamw_group["algorithm"] = "adamw"
                    param_groups.insert(index + 1, adamw_group)
                else:
                    group["params"] = other_params
                    group["algorithm"] = "adamw"
        index += 1


def init_muon_param_state(
    state: MutableMapping[str, object],
    p: torch.Tensor,
    group: dict,
    *,
    dtype: torch.dtype | None = None,
) -> None:
    """Initialize momentum or Adam state for one routed Muon parameter."""
    if group["algorithm"] == "muon":
        state["momentum_buffer"] = torch.zeros_like(p, dtype=dtype)
        state["lr_adjust_ratio"] = muon_lr_adjust_ratio(p, group.get("adjust_lr"))
    else:
        init_adam_state(state, p, dtype=dtype)
