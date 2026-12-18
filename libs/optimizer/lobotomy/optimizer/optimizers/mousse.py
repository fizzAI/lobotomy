"""Mousse: Shampoo-style curvature preconditioning of Muon."""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

from ..algorithms.adam import init_adam_state
from ..algorithms.mousse import init_mousse_state, mousse_direction, mousse_directions
from ..algorithms.muon import muon_lr_adjust_ratio, normalize_muon_adjust_lr
from ..algorithms.orthogonalization import (
    normalize_orthogonalization_method,
    validate_ns_steps,
)
from ..algorithms.weight_decay import (
    hyperball_radius,
    hyperball_update,
    normalize_weight_decay_groups,
    normalize_weight_decay_mode,
)
from ..runtime.batching import batch_by, tensor_update_key
from ..runtime.distributed import is_dtensor
from ..runtime.step import with_closure
from .muon import _apply_muon_decay, _apply_muon_decay_foreach, muon_adamw_step_foreach


def _reject_dtensor(value) -> None:
    if is_dtensor(value):
        raise ValueError(
            "Mousse does not support DTensor parameters or gradients; use ordinary tensors with DDP."
        )


def _validate_group(group: dict) -> None:
    for name in ("lr", "weight_decay", "curvature_exponent"):
        value = group[name]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and >= 0.")
    for name in ("mu", "preconditioner_beta"):
        if not 0 <= group[name] < 1:
            raise ValueError(f"{name} must be in [0, 1).")
    if len(group["betas"]) != 2 or any(not 0 <= beta < 1 for beta in group["betas"]):
        raise ValueError("betas must contain two values in [0, 1).")
    for name in ("epsilon", "preconditioner_epsilon"):
        if not math.isfinite(group[name]) or group[name] <= 0:
            raise ValueError(f"{name} must be finite and > 0.")
    frequency = group["precondition_frequency"]
    if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency < 1:
        raise ValueError("precondition_frequency must be an integer >= 1.")
    if isinstance(group["ns_steps"], bool) or not isinstance(group["ns_steps"], int):
        raise TypeError("ns_steps must be an integer.")
    validate_ns_steps(group["ns_steps"])
    group["adjust_lr"] = normalize_muon_adjust_lr(group["adjust_lr"])
    if group["ns_method"] != "reference":
        group["ns_method"] = normalize_orthogonalization_method(group["ns_method"])
    if group["precondition_side"] not in ("both", "left", "right"):
        raise ValueError("precondition_side must be 'both', 'left', or 'right'.")
    if group["preconditioner_precision"] not in ("auto", "float32", "bfloat16"):
        raise ValueError("preconditioner_precision must be 'auto', 'float32', or 'bfloat16'.")
    if group["preconditioner_precision"] == "bfloat16" and (
        group["dtype"] == torch.float64
        or any(p.device.type != "cuda" or p.dtype == torch.float64 for p in group["params"])
    ):
        raise ValueError("BF16 preconditioning requires CUDA tensors with FP32 covariance state.")
    if group["factor_method"] not in ("eigh", "qr"):
        raise ValueError("factor_method must be 'eigh' or 'qr'.")
    for name in ("qr_iterations", "factor_workers"):
        value = group[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be an integer >= 1.")
    size = group["batch_size"]
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 1):
        raise ValueError("batch_size must be None or an integer >= 1.")
    for name in ("nesterov", "graft"):
        if not isinstance(group[name], bool):
            raise TypeError(f"{name} must be a bool.")
    group["weight_decay_mode"] = normalize_weight_decay_mode(group["weight_decay_mode"])
    if group.get("algorithm", "mousse") not in ("mousse", "adamw"):
        raise ValueError("Mousse algorithm must be 'mousse' or 'adamw'.")
    if group["dtype"] not in (None, torch.float32, torch.float64):
        raise ValueError("dtype must be None, torch.float32, or torch.float64.")
    for p in group["params"]:
        _reject_dtensor(p)
        if not p.is_floating_point():
            raise ValueError("Mousse requires real floating-point parameters.")
        if p.ndim == 2 and 0 in p.shape:
            raise ValueError("Mousse matrix dimensions must be nonzero.")


def mousse_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    state: dict,
    *,
    lr: float,
    weight_decay: float,
    lr_adjust_ratio: float = 1.0,
    weight_decay_mode: str = "adamw",
    **direction_options,
) -> None:
    """Apply a matrix Mousse update using initialized state (under no_grad)."""
    _reject_dtensor(p)
    _reject_dtensor(grad)
    radius = hyperball_radius(p, state, weight_decay_mode)
    direction = mousse_direction(grad, state, **direction_options)
    if weight_decay_mode == "hyperball":
        hyperball_update(p, direction, lr=lr, radius=radius)
        return
    effective_lr = lr * lr_adjust_ratio
    _apply_muon_decay(
        p,
        lr=lr,
        lr_eff=effective_lr,
        weight_decay=weight_decay,
        weight_decay_mode=weight_decay_mode,
    )
    if direction_options["curvature_exponent"] == 0:
        p.add_(direction.to(p.dtype), alpha=-effective_lr)
    else:
        # Upstream applies LR to the BF16 direction before subtracting from the
        # model parameter. Casting first would change that rounding behavior.
        p.sub_((direction * effective_lr).to(p.dtype))


class Mousse(Optimizer):
    """Curvature-aware Muon with ordinary-tensor/DDP support.

    Two-dimensional parameters use Mousse; other ranks use AdamW. Explicit
    ``algorithm='adamw'`` groups can exclude embeddings and output heads.
    Covariance statistics and decompositions use at least FP32. ``dtype``
    optionally selects FP32/FP64 momentum and Adam state. Factor refreshes
    occur at updates 1, 1+T, 1+2T, where T is ``precondition_frequency``.
    Missing gradients do not advance state. DTensors are explicitly rejected.

    The practical paper defaults use exponent 1/8, trace normalization,
    spectral damping 1e-5, and norm grafting. Orthogonalization uses the
    authors' BF16 NS5 kernel by default. ``ns_method='gram'`` or ``'standard'``
    selects this library's Polar Express backend instead. FP32 factor paths
    round the momentum direction and final update to BF16 as upstream does.
    ``precondition_side`` selects both factors, or only the left/right factor.

    Compatible CUDA matrices run in batches of eight with up to eight factor
    workers by default; CPU/MPS use single-matrix execution. ``batch_size=1``
    disables batching and ``factor_workers=1`` serializes factor solves.
    ``factor_method='qr'`` initializes with eigh, then tracks the previous
    eigenbasis with power/QR steps and Rayleigh estimates. More iterations
    trade refresh cost for accuracy. ``preconditioner_precision='auto'`` uses
    BF16 products with FP32 outputs/state on CUDA, and FP32 products on CPU,
    MPS, or FP64 state. Select ``factor_method='eigh'`` and
    ``preconditioner_precision='float32'`` for the reference numerical path.
    QR/BF16 changes numerical updates; early convergence tests show a small
    quality cost, without establishing full-pretraining equivalence. Older
    checkpoints retain their original execution settings.
    """

    def __init__(
        self,
        params,
        lr=0.02,
        mu=0.95,
        nesterov=False,
        ns_steps=5,
        epsilon=1e-8,
        adjust_lr="rms_norm",
        betas=(0.9, 0.95),
        weight_decay=0.01,
        ns_method="reference",
        weight_decay_mode="adamw",
        preconditioner_beta=0.95,
        precondition_frequency=10,
        preconditioner_epsilon=1e-5,
        curvature_exponent=0.125,
        graft=True,
        dtype=None,
        precondition_side="both",
        factor_method="qr",
        qr_iterations=1,
        batch_size=None,
        factor_workers=8,
        preconditioner_precision="auto",
    ):
        defaults = {
            "lr": lr,
            "mu": mu,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "epsilon": epsilon,
            "adjust_lr": adjust_lr,
            "betas": betas,
            "weight_decay": weight_decay,
            "ns_method": ns_method,
            "weight_decay_mode": weight_decay_mode,
            "preconditioner_beta": preconditioner_beta,
            "precondition_frequency": precondition_frequency,
            "preconditioner_epsilon": preconditioner_epsilon,
            "curvature_exponent": curvature_exponent,
            "graft": graft,
            "dtype": dtype,
            "precondition_side": precondition_side,
            "factor_method": factor_method,
            "qr_iterations": qr_iterations,
            "batch_size": batch_size,
            "factor_workers": factor_workers,
            "preconditioner_precision": preconditioner_precision,
        }
        super().__init__(params, defaults)

    def add_param_group(self, param_group):
        group = dict(param_group)
        group["params"] = (
            list(group["params"])
            if not isinstance(group["params"], torch.Tensor)
            else [group["params"]]
        )
        candidate = {**self.defaults, **group}
        _validate_group(candidate)
        group = candidate
        group.setdefault("algorithm", "mousse")
        super().add_param_group(group)
        normalize_weight_decay_groups(self.param_groups)

    def load_state_dict(self, state_dict):
        # PyTorch normally casts all floating state to the parameter dtype.
        # Preserve covariance/basis precision and explicitly selected momentum
        # precision, including when resuming with BF16 model parameters.
        for group in self.param_groups:
            for p in group["params"]:
                _reject_dtensor(p)
        result = super().load_state_dict(state_dict)
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups):
            for key in (
                "factor_method",
                "qr_iterations",
                "batch_size",
                "factor_workers",
                "preconditioner_precision",
            ):
                group.setdefault(
                    key,
                    {
                        "factor_method": "eigh",
                        "qr_iterations": 1,
                        "batch_size": None,
                        "factor_workers": 4,
                        "preconditioner_precision": "float32",
                    }[key],
                )
            _validate_group(group)
            for saved_id, p in zip(saved_group["params"], group["params"]):
                for key, value in state_dict["state"].get(saved_id, {}).items():
                    if isinstance(value, torch.Tensor):
                        _reject_dtensor(value)
                        self.state[p][key] = value.to(device=p.device, copy=True)
        return result

    @with_closure
    @torch.no_grad()
    def step(self):
        # Preflight every group before mutating any parameter or optimizer state.
        for group in self.param_groups:
            _validate_group(group)
            for p in group["params"]:
                if p.grad is not None:
                    _reject_dtensor(p.grad)
                    if p.grad.is_sparse:
                        raise ValueError("Mousse does not support sparse gradients.")
                state = self.state.get(p, {})
                if state and "_precondition_side_code" in state:
                    if (
                        group["algorithm"] != "mousse"
                        or p.ndim != 2
                        or state["_precondition_side_code"]
                        != ("both", "left", "right").index(group["precondition_side"])
                    ):
                        raise ValueError(
                            "Cannot change routing or precondition_side after initializing Mousse state."
                        )
                elif state and group["algorithm"] == "mousse" and p.ndim == 2:
                    raise ValueError("Cannot change AdamW routing after initializing state.")
        for group in self.param_groups:
            matrices, adam = [], []
            for p in group["params"]:
                if p.grad is None:
                    continue
                matrix = group["algorithm"] == "mousse" and p.ndim == 2
                state = self.state[p]
                if not state:
                    if matrix:
                        init_mousse_state(
                            state,
                            p,
                            dtype=group["dtype"],
                            side=group["precondition_side"],
                        )
                    else:
                        init_adam_state(state, p, dtype=group["dtype"])
                (matrices if matrix else adam).append((p, state))
            options = {
                key: group[key]
                for key in (
                    "mu",
                    "nesterov",
                    "ns_steps",
                    "epsilon",
                    "ns_method",
                    "preconditioner_beta",
                    "precondition_frequency",
                    "preconditioner_epsilon",
                    "curvature_exponent",
                    "graft",
                    "precondition_side",
                    "factor_method",
                    "qr_iterations",
                    "factor_workers",
                    "preconditioner_precision",
                )
            }

            def matrix_key(entry, group=group):
                p, state = entry
                axes = (
                    ("left", "right")
                    if group["precondition_side"] == "both"
                    else (group["precondition_side"],)
                )
                return (
                    tuple(p.shape),
                    p.device,
                    p.dtype,
                    state["momentum_buffer"].dtype,
                    state["_mousse_step"],
                    state.get("_factor_exponent"),
                    tuple(state[f"{axis}_basis"] is None for axis in axes),
                )

            for entries in batch_by(matrices, key=matrix_key):
                size = group["batch_size"] or (8 if entries[0][0].is_cuda else 1)
                for start in range(0, len(entries), size):
                    chunk = entries[start : start + size]
                    params, states = zip(*chunk)
                    with torch.autocast(device_type=params[0].device.type, enabled=False):
                        batch_options = dict(options)
                        if batch_options["preconditioner_precision"] == "auto":
                            batch_options["preconditioner_precision"] = (
                                "bfloat16"
                                if params[0].is_cuda
                                and states[0]["momentum_buffer"].dtype != torch.float64
                                else "float32"
                            )
                        directions = mousse_directions(
                            [p.grad.detach() for p in params],
                            list(states),
                            **batch_options,
                        )
                    effective_lr = group["lr"] * muon_lr_adjust_ratio(params[0], group["adjust_lr"])
                    if group["weight_decay_mode"] == "hyperball":
                        for p, state, direction in zip(params, states, directions):
                            radius = hyperball_radius(p, state, "hyperball")
                            hyperball_update(p, direction, lr=group["lr"], radius=radius)
                        continue
                    _apply_muon_decay_foreach(
                        list(params),
                        lr=group["lr"],
                        lr_eff=effective_lr,
                        weight_decay=group["weight_decay"],
                        weight_decay_mode=group["weight_decay_mode"],
                    )
                    if group["curvature_exponent"] == 0:
                        torch._foreach_add_(
                            list(params),
                            [d.to(p.dtype) for d, p in zip(directions, params)],
                            alpha=-effective_lr,
                        )
                    else:
                        scaled = torch._foreach_mul(directions, effective_lr)
                        torch._foreach_sub_(
                            list(params),
                            [d.to(p.dtype) for d, p in zip(scaled, params)],
                        )

            def adam_key(entry):
                p, state = entry
                return tensor_update_key(p, p.grad, state["moment1_ema"], state["moment2_ema"]) + (
                    state.get("_step", 0),
                )

            for entries in batch_by(adam, key=adam_key):
                params, states = zip(*entries)
                muon_adamw_step_foreach(
                    list(params),
                    [p.grad.detach() for p in params],
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    betas=group["betas"],
                    eps=group["epsilon"],
                    moment1_ema=[s["moment1_ema"] for s in states],
                    moment2_ema=[s["moment2_ema"] for s in states],
                    step=states[0].get("_step", 0),
                    weight_decay_mode=group["weight_decay_mode"],
                    hyperball_radius=[
                        hyperball_radius(p, state, group["weight_decay_mode"])
                        for p, state in zip(params, states)
                    ],
                )
                for state in states:
                    state["_step"] = state.get("_step", 0) + 1
