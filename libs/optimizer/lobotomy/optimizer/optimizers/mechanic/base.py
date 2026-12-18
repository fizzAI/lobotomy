"""Composition of a first-order PyTorch optimizer with the Mechanic tuner."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch.optim import Optimizer

from ...algorithms.hyperball import hyperball_projection_jvp, project_hyperball_query
from ...algorithms.mechanic import DEFAULT_MECHANIC_BETAS, mechanic_tuner_step
from ...runtime.distributed import global_norm, is_dtensor
from ..schedule_free.base import ScheduleFreeOptimizer
from ..skip_step import SkipStepOptimizer


def _state_dtype(p: torch.Tensor) -> torch.dtype:
    return torch.float64 if p.dtype == torch.float64 else torch.float32


def _dot(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if is_dtensor(left) or is_dtensor(right):
        return (left * right).sum().full_tensor()
    return torch.dot(left.reshape(-1), right.reshape(-1))


def _restore_tensor_dtypes(saved, loaded):
    """Recover saved precision without a lossy cast through model dtypes."""
    if isinstance(saved, torch.Tensor):
        return saved.to(device=loaded.device, copy=True)
    if isinstance(saved, dict):
        return {key: _restore_tensor_dtypes(value, loaded[key]) for key, value in saved.items()}
    if isinstance(saved, (list, tuple)):
        return type(saved)(_restore_tensor_dtypes(a, b) for a, b in zip(saved, loaded))
    return loaded


class MechanicOptimizer(Optimizer):
    """Tune a base optimizer using Mechanic's cumulative-update rescaling.

    Example::

        base = torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.9)
        optimizer = MechanicOptimizer(base)

    ``param_groups`` are shared with ``base_optimizer``: schedulers can target
    this wrapper, and the group's LR still describes the *base* update. One
    global learned :attr:`scale` multiplies the accumulated updates, including
    base weight decay. ``s_decay`` regularizes only the tuner and is separate
    from the base optimizer's weight decay. No reported loss is required.

    By default, references and cumulative updates use FP32 (FP64 for FP64
    parameters). ``store_delta=False`` saves one parameter-sized buffer by
    approximately reconstructing the displacement from the rounded model
    weights. It is less accurate at small scales and with BF16/FP16 models.
    The base optimizer retains its own update precision and state policy.

    Dense, real parameters and single-gradient first-order optimizers are
    supported, including ordinary tensors/DDP and sharded DTensors. Parameters
    with no gradient are left unchanged and acquire a reference on their first
    active step. A completely gradient-free or base-rejected step does not
    advance the tuner. For a skip-step base, report loss/norm on the base.

    ``weight_decay_mode="hyperball"`` on the base selects an experimental
    projected variant for matrices, including sharded DTensors (FSDP) whose
    norms and projections reduce across shards. It keeps the base's normalized
    updates, projects the final query to the saved radius, and differentiates
    through that projection in the tuner. Non-matrices retain ordinary
    Mechanic rescaling of the base's no-decay fallback. The memory-saving mode
    additionally saves the unprojected norm and applied scale as scalars, since
    projection removes the radial information needed to recover displacement.

    Schedule-Free, LBFGS, and differentiable optimizers cannot be composed
    with this cumulative-update transformation.
    """

    def __init__(
        self,
        base_optimizer: Optimizer,
        *,
        s_init: float = 1e-8,
        s_decay: float = 0.01,
        mechanic_betas: Sequence[float] = DEFAULT_MECHANIC_BETAS,
        mechanic_eps: float = 1e-8,
        store_delta: bool = True,
    ) -> None:
        if not isinstance(base_optimizer, Optimizer):
            raise TypeError("base_optimizer must be a torch.optim.Optimizer instance.")
        if isinstance(
            base_optimizer, (MechanicOptimizer, ScheduleFreeOptimizer, torch.optim.LBFGS)
        ):
            raise ValueError(
                "Mechanic requires an unwrapped single-gradient first-order optimizer."
            )
        self._validate_config(s_init, s_decay, mechanic_betas, mechanic_eps, store_delta)
        self.s_init = float(s_init)
        self.s_decay = float(s_decay)
        self.mechanic_betas = tuple(mechanic_betas)
        self.mechanic_eps = float(mechanic_eps)
        self.store_delta = store_delta
        self._tuner = None
        self._mechanic_step = 0
        self._validate_groups(base_optimizer.param_groups)
        super().__init__(base_optimizer.param_groups, base_optimizer.defaults)
        self.base_optimizer = base_optimizer
        self.param_groups = base_optimizer.param_groups
        self.defaults = base_optimizer.defaults

    @staticmethod
    def _validate_config(s_init, s_decay, betas, eps, store_delta) -> None:
        if not math.isfinite(s_init) or s_init <= 0:
            raise ValueError("s_init must be finite and > 0.")
        if not math.isfinite(s_decay) or s_decay < 0:
            raise ValueError("s_decay must be finite and >= 0.")
        if not betas or not all(math.isfinite(b) and 0 <= b < 1 for b in betas):
            raise ValueError("mechanic_betas must be nonempty with finite values in [0, 1).")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("mechanic_eps must be finite and > 0.")
        if not isinstance(store_delta, bool):
            raise TypeError("store_delta must be a bool.")

    @staticmethod
    def _validate_groups(groups) -> None:
        for group in groups:
            if group.get("differentiable", False):
                raise ValueError("Mechanic does not support differentiable base optimizers.")
            for p in group["params"]:
                if not p.is_floating_point() or p.layout != torch.strided:
                    raise ValueError("Mechanic requires dense, real floating-point parameters.")

    def add_param_group(self, param_group: dict) -> None:
        if not hasattr(self, "base_optimizer"):
            super().add_param_group(param_group)
            return
        # Let PyTorch normalize iterables, defaults, and duplicate checks first.
        self.base_optimizer.add_param_group(param_group)
        self.param_groups = self.base_optimizer.param_groups
        try:
            self._validate_groups(self.param_groups)
        except (TypeError, ValueError):
            self.param_groups.pop()
            raise

    @property
    def scale(self) -> float:
        """Current total learned scale (zero before the first accepted step)."""
        return 0.0 if self._tuner is None else float(self._tuner["s"].sum())

    @property
    def scale_factors(self) -> torch.Tensor:
        """A copy of the current individual tuner scales, for logging."""
        if self._tuner is None:
            return torch.zeros(len(self.mechanic_betas))
        return self._tuner["s"].clone()

    @property
    def step_count(self) -> int:
        """Number of accepted Mechanic steps."""
        return self._mechanic_step

    def _init_tuner(self, device: torch.device) -> None:
        dtype = (
            torch.float64
            if any(p.dtype == torch.float64 for g in self.param_groups for p in g["params"])
            else torch.float32
        )
        self._tuner = {
            key: torch.zeros(len(self.mechanic_betas), device=device, dtype=dtype)
            for key in ("s", "m", "v", "r")
        }
        self._tuner["betas"] = torch.tensor(self.mechanic_betas, device=device, dtype=dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
            if loss is not None and isinstance(self.base_optimizer, SkipStepOptimizer):
                self.base_optimizer.latest_loss = loss

        self._validate_groups(self.param_groups)
        active = [
            (p, group.get("weight_decay_mode") == "hyperball" and p.ndim == 2)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not active:
            return loss
        if any(p.grad.layout != torch.strided or p.grad.is_complex() for p, _ in active):
            raise ValueError("Mechanic requires dense, real gradients.")

        # Snapshot the query point and gradients before BASE can modify them.
        # h must use the OLD cumulative displacement and query point, not the
        # newly updated parameters or displacement (Algorithm 1, line 10).
        entries = []
        old_scale = None if self._tuner is None else self._tuner["s"].sum()
        for p, constrained in active:
            current = p.detach().to(dtype=_state_dtype(p), copy=True)
            grad = p.grad.detach().to(dtype=current.dtype, copy=True)
            state = self.state.get(p, {})
            reference = state.get("reference", current)
            radius = None
            if constrained:
                # Reuse the base's saved radius when wrapping an already-used
                # optimizer. Otherwise the base captures this same norm below.
                radius = self.base_optimizer.state.get(p, {}).get("hyperball_radius")
                if radius is None:
                    radius = global_norm(current)
            if "reference" not in state:
                delta = torch.zeros_like(current)
            elif self.store_delta:
                delta = state["delta"]
            else:
                unprojected = current
                applied_scale = old_scale.to(p.device)
                if constrained and "hyperball_query_norm" in state:
                    radius_tensor = torch.as_tensor(radius, device=p.device, dtype=current.dtype)
                    safe_radius = torch.where(
                        radius_tensor > 0,
                        radius_tensor,
                        torch.ones_like(radius_tensor),
                    )
                    unprojected = current * (state["hyperball_query_norm"] / safe_radius)
                    applied_scale = state["hyperball_applied_scale"]
                delta = (unprojected - reference) / (applied_scale + self.mechanic_eps)
            sensitivity = delta
            if constrained:
                # d/ds P_R(reference + s*delta) = J_P * delta. Using delta
                # directly would let radial gradients drive the scale even
                # though changing scale cannot change the constrained norm.
                applied_scale = state.get("hyperball_applied_scale", old_scale)
                if applied_scale is None:
                    trial = reference
                elif not self.store_delta and "hyperball_query_norm" in state:
                    trial = unprojected
                else:
                    trial = reference + applied_scale.to(p.device) * delta
                sensitivity = hyperball_projection_jvp(trial, delta, radius)
            entries.append((p, current, grad, reference, delta, sensitivity, radius))

        result = self.base_optimizer.step()
        if (
            isinstance(self.base_optimizer, SkipStepOptimizer)
            and self.base_optimizer._skip_decision
        ):
            return loss if closure is not None else result
        if self._tuner is None:
            self._init_tuner(active[0][0].device)
        tuner = self._tuner
        zero = tuner["s"].new_zeros(())
        grad_sq, param_sq, product, decay_product = (zero.clone() for _ in range(4))
        for p, current, grad, reference, delta, sensitivity, radius in entries:
            product.add_(_dot(sensitivity, grad).to(zero))
            if self.s_decay:
                grad_sq.add_(_dot(grad, grad).to(zero))
                param_sq.add_(_dot(current, current).to(zero))
                # The tuner's radial regularizer is constant on each sphere.
                if radius is None:
                    decay_product.add_(_dot(delta, current).to(zero))
        h = product
        if self.s_decay:
            h = (
                h
                + self.s_decay
                * tuner["s"].sum()
                * grad_sq.sqrt()
                / (param_sq.sqrt() + self.mechanic_eps)
                * decay_product
            )
        new_scale = mechanic_tuner_step(
            h,
            betas=tuner["betas"],
            s_init=self.s_init,
            eps=self.mechanic_eps,
            max_product=tuner["m"],
            sum_squared_products=tuner["v"],
            reward=tuner["r"],
            scale=tuner["s"],
        )
        for p, current, grad, reference, delta, sensitivity, radius in entries:
            delta.add_(p.detach().to(dtype=current.dtype) - current)
            state = self.state[p]
            if "reference" not in state:
                state["reference"] = reference
            if self.store_delta:
                state["delta"] = delta
            applied_scale = new_scale.to(device=p.device, dtype=current.dtype)
            trial = reference + applied_scale * delta
            if radius is not None:
                query, norm = project_hyperball_query(trial, radius, fallback=current)
                state["hyperball_query_norm"] = norm
                state["hyperball_applied_scale"] = applied_scale
                p.copy_(query)
            else:
                p.copy_(trial)
        self._mechanic_step += 1
        return loss if closure is not None else result

    def state_dict(self):
        result = super().state_dict()
        result["_mechanic"] = {
            "s_init": self.s_init,
            "s_decay": self.s_decay,
            "betas": self.mechanic_betas,
            "eps": self.mechanic_eps,
            "store_delta": self.store_delta,
            "step": self._mechanic_step,
            "tuner": self._tuner,
        }
        result["_mechanic_base_optimizer"] = self.base_optimizer.state_dict()
        return result

    def load_state_dict(self, state_dict) -> None:
        metadata = state_dict.get("_mechanic")
        if metadata is None or "_mechanic_base_optimizer" not in state_dict:
            raise ValueError("Expected a Mechanic optimizer checkpoint with base optimizer state.")
        self._validate_config(
            metadata["s_init"],
            metadata["s_decay"],
            metadata["betas"],
            metadata["eps"],
            metadata["store_delta"],
        )
        super().load_state_dict(state_dict)
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups):
            for saved_id, p in zip(saved_group["params"], group["params"]):
                for key, value in state_dict["state"].get(saved_id, {}).items():
                    self.state[p][key] = value.to(device=p.device, dtype=_state_dtype(p), copy=True)
        base_state = state_dict["_mechanic_base_optimizer"]
        self.base_optimizer.load_state_dict(base_state)
        # Preserve explicitly configured moment precision in the base as well.
        for saved_group, group in zip(base_state["param_groups"], self.base_optimizer.param_groups):
            for saved_id, p in zip(saved_group["params"], group["params"]):
                if saved_id in base_state["state"]:
                    self.base_optimizer.state[p] = _restore_tensor_dtypes(
                        base_state["state"][saved_id],
                        self.base_optimizer.state[p],
                    )
        self.param_groups = self.base_optimizer.param_groups
        self.defaults = self.base_optimizer.defaults
        self._validate_groups(self.param_groups)
        for group in self.param_groups:
            if group.get("weight_decay_mode") != "hyperball":
                continue
            for p in group["params"]:
                state = self.base_optimizer.state.get(p, {})
                if p.ndim == 2 and state:
                    radius = state.get("hyperball_radius")
                    if radius is None or not math.isfinite(float(radius)) or float(radius) < 0:
                        raise ValueError(
                            "Hyperball checkpoint must contain a finite nonnegative radius."
                        )
                if p.ndim == 2 and "reference" in self.state.get(p, {}):
                    wrapper_state = self.state[p]
                    for key in ("hyperball_query_norm", "hyperball_applied_scale"):
                        value = wrapper_state.get(key)
                        if (
                            value is None
                            or value.numel() != 1
                            or not torch.isfinite(value)
                            or value < 0
                        ):
                            raise ValueError(
                                f"Hyperball checkpoint requires a finite nonnegative {key}."
                            )
        self.s_init = metadata["s_init"]
        self.s_decay = metadata["s_decay"]
        self.mechanic_betas = tuple(metadata["betas"])
        self.mechanic_eps = metadata["eps"]
        self.store_delta = metadata["store_delta"]
        self._mechanic_step = metadata["step"]
        tuner = metadata["tuner"]
        if tuner is None:
            self._tuner = None
        else:
            p = next(p for group in self.param_groups for p in group["params"])
            self._tuner = {
                key: value.to(device=p.device, copy=True) for key, value in tuner.items()
            }
