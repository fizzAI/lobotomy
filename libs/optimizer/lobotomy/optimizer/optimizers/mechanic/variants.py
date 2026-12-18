"""Convenience APIs retaining the base optimizers' parameter-group policies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ...algorithms.mechanic import DEFAULT_MECHANIC_BETAS
from ...algorithms.muon import MuonAdjustLR, MuonAdjustLRStrategy
from ...algorithms.orthogonalization import OrthogonalizationMethod
from ...algorithms.weight_decay import WeightDecayMode
from ..adamw import AdamW
from ..muon import Muon
from .base import MechanicOptimizer


class MechanicAdamW(MechanicOptimizer):
    """Mechanic over AdamW, with a default base LR of 1.

    Adam's ``betas``, ``eps``, ``dtype``, and weight-decay options retain their
    usual meanings. Tuner options are keyword-only; ``mechanic_betas`` and
    ``mechanic_eps`` are independent of Adam's moments and denominator.
    ``weight_decay_mode="hyperball"`` selects projected Mechanic for
    matrices, preserving their saved radii and ignoring base weight decay.
    """

    def __init__(
        self,
        params,
        lr: float = 1.0,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        dtype: torch.dtype | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
        *,
        s_init: float = 1e-8,
        s_decay: float = 0.01,
        mechanic_betas: Sequence[float] = DEFAULT_MECHANIC_BETAS,
        mechanic_eps: float = 1e-8,
        store_delta: bool = True,
    ) -> None:
        base = AdamW(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            dtype=dtype,
            weight_decay_mode=weight_decay_mode,
        )
        super().__init__(
            base,
            s_init=s_init,
            s_decay=s_decay,
            mechanic_betas=mechanic_betas,
            mechanic_eps=mechanic_eps,
            store_delta=store_delta,
        )


class MechanicMuon(MechanicOptimizer):
    """Mechanic over Muon, including its automatic AdamW fallback.

    Matrix and non-matrix groups share one global scale while keeping their
    own base LR, shape adjustment, decay, and momentum/moment settings.
    ``epsilon`` is Muon's epsilon; ``mechanic_eps`` belongs to the tuner.
    Hyperball matrix groups bypass shape adjustment in the base and project
    the final Mechanic query to each matrix's saved radius.
    """

    def __init__(
        self,
        params,
        lr: float = 1.0,
        mu: float = 0.95,
        nesterov: bool = False,
        ns_steps: int = 5,
        epsilon: float = 1e-8,
        adjust_lr: MuonAdjustLR = MuonAdjustLRStrategy.rms_norm,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.1,
        ns_method: OrthogonalizationMethod = "gram",
        distributed_mesh: Any | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
        *,
        s_init: float = 1e-8,
        s_decay: float = 0.01,
        mechanic_betas: Sequence[float] = DEFAULT_MECHANIC_BETAS,
        mechanic_eps: float = 1e-8,
        store_delta: bool = True,
    ) -> None:
        base = Muon(
            params,
            lr=lr,
            mu=mu,
            nesterov=nesterov,
            ns_steps=ns_steps,
            epsilon=epsilon,
            adjust_lr=adjust_lr,
            betas=betas,
            weight_decay=weight_decay,
            ns_method=ns_method,
            distributed_mesh=distributed_mesh,
            weight_decay_mode=weight_decay_mode,
        )
        super().__init__(
            base,
            s_init=s_init,
            s_decay=s_decay,
            mechanic_betas=mechanic_betas,
            mechanic_eps=mechanic_eps,
            store_delta=store_delta,
        )
