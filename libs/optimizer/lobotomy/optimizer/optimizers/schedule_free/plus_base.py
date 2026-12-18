"""Polyak step sizing layered on top of Schedule-Free optimization."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist

from ...runtime.distributed import get_local_tensor, global_dot, is_dtensor
from ...runtime.state import first_parameter_state
from .base import _STEP_KEY, ScheduleFreeOptimizer

_POLYAK_EMA_KEY = "_schedule_free_polyak_ema"


def _validate_max_eta(max_eta: float | None) -> float | None:
    if max_eta is not None and (not math.isfinite(max_eta) or max_eta < 0.0):
        raise ValueError(f"max_eta must be finite and >= 0, got {max_eta}.")
    return max_eta


class ScheduleFreePlusOptimizer(ScheduleFreeOptimizer):
    """Schedule-Free base extended with ScheduleFree+ Polyak step sizing.

    Concrete ScheduleFree+ optimizers inherit from this class and their
    fixed-learning-rate counterpart.  The split keeps loss-dependent sizing
    out of ordinary Schedule-Free optimizers while sharing the iterate update.
    """

    def _init_schedule_free_plus(
        self,
        *,
        polyak_beta: float,
        max_eta: float | None,
    ) -> None:
        if not (0.0 <= polyak_beta < 1.0):
            raise ValueError(f"polyak_beta must be in [0, 1), got {polyak_beta}.")
        self.polyak_beta = polyak_beta
        self.max_eta = _validate_max_eta(max_eta)
        self._polyak_ema: float = 0.0
        # Includes denominator-EMA updates made on rejected steps.
        self._polyak_ema_count: int = 0
        self._last_eta: float = 0.0
        self._last_unclipped_eta: float = 0.0
        # A training loop may uniformly scale gradients immediately before
        # ``step()``. Gradient-linear Polyak statistics must be restored to the
        # scale of the reported loss.
        self._next_gradient_scale: float = 1.0
        self._last_gradient_scale: float = 1.0
        self._consumed_loss_report_version = 0
        self._loss_reduction_device: torch.device | None = None
        self._loss_reduction_groups: tuple[Any, ...] | None = None

    def _prepare_latest_loss(self, loss):  # type: ignore[no-untyped-def]
        """Average a rank-local function value across the distributed model."""
        if not dist.is_available() or not dist.is_initialized():
            return loss

        if self._loss_reduction_groups is None:
            reference = None
            for group in self.param_groups:
                for parameter in group["params"]:
                    if is_dtensor(parameter):
                        reference = parameter
                        break
                if reference is not None:
                    break
            if reference is None:
                self._loss_reduction_device = self.device
                self._loss_reduction_groups = (dist.group.WORLD,)
            else:
                self._loss_reduction_device = get_local_tensor(reference).device
                self._loss_reduction_groups = tuple(reference.device_mesh.get_all_groups())

        if not self._loss_reduction_groups:
            return loss

        value = (
            torch.as_tensor(
                loss,
                device=self._loss_reduction_device,
                dtype=torch.float32,
            )
            .detach()
            .clone()
        )
        for process_group in self._loss_reduction_groups:
            dist.all_reduce(value, op=dist.ReduceOp.SUM, group=process_group)
            value.div_(dist.get_world_size(process_group))
        return value

    @property
    def polyak_eta(self) -> float:
        return self._last_eta

    @property
    def polyak_alpha(self) -> float:
        return self._last_alpha

    @property
    def latest_gradient_scale(self) -> float:
        """Uniform multiplier applied to gradients before the next step."""
        return self._next_gradient_scale

    @latest_gradient_scale.setter
    def latest_gradient_scale(self, scale: float | torch.Tensor) -> None:
        value = float(scale)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"latest_gradient_scale must be finite and positive, got {value}.")
        self._next_gradient_scale = value

    def _consume_gradient_scale(self) -> float:
        scale = self._next_gradient_scale
        self._next_gradient_scale = 1.0
        self._last_gradient_scale = scale
        return scale

    def polyak_metrics(self) -> dict[str, float]:
        return {
            "polyak alpha": self._last_alpha,
            "polyak eta": self._last_eta,
            "polyak eta unclipped": self._last_unclipped_eta,
            "polyak gradient scale": self._last_gradient_scale,
        }

    def _schedule_free_correction(self, local_cache: dict[int, dict[str, Any]]) -> torch.Tensor:
        """Return ``<g, z - x>`` over all active parameters."""
        correction = torch.zeros((), device=self.device, dtype=torch.float32)
        for cached in local_cache.values():
            # Subtract iterates first: separate large dot products lose the
            # small correction to cancellation, especially across shards.
            local_correction = global_dot(
                cached["g"], cached["z"] - cached["x"], reference=cached["p"]
            )
            correction += local_correction.to(device=correction.device)
        return correction

    def _compute_polyak_step(
        self,
        l1: float,
        inner: float,
        loss: float,
        t: int,
    ) -> float | None:
        denominator = l1 * math.sqrt(math.pi / 2)
        return self._compute_polyak_step_from_denominator(denominator, inner, loss, t)

    def _compute_polyak_step_from_denominator(
        self,
        denominator: float,
        inner: float,
        loss: float,
        t: int,
    ) -> float | None:
        """Compute the ScheduleFree+ Polyak multiplier for one step."""
        beta_tilde_t = self._compute_beta_tilde(t)
        self._polyak_ema = (
            self.polyak_beta * self._polyak_ema + (1 - self.polyak_beta) * denominator
        )
        self._polyak_ema_count += 1
        estimate = (
            self._polyak_ema / (1 - self.polyak_beta**self._polyak_ema_count)
            if self.polyak_beta > 0
            else denominator
        )

        numerator = max(0.0, loss + beta_tilde_t * inner)
        eta_unclipped = numerator / estimate if estimate > 0.0 else 0.0
        eta = min(eta_unclipped, self.max_eta) if self.max_eta is not None else eta_unclipped

        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        if self._skip_decision:
            return None

        self._last_unclipped_eta = eta_unclipped
        self._last_eta = eta
        return eta

    def _sync_global_state(self) -> None:
        super()._sync_global_state()
        state = first_parameter_state(self.param_groups, self.state, required_key=_STEP_KEY)
        if state is None:
            return
        state[_POLYAK_EMA_KEY] = self._polyak_ema
        state["_sf_polyak_ema_count"] = self._polyak_ema_count
        state["_sf_polyak_beta"] = self.polyak_beta
        state["_sf_max_eta"] = self.max_eta if self.max_eta is not None else 0.0
        state["_sf_max_eta_is_none"] = self.max_eta is None

    def _restore_global_state(self) -> None:
        super()._restore_global_state()
        self._consumed_loss_report_version = self._latest_loss_report_version
        state = first_parameter_state(self.param_groups, self.state, required_key=_STEP_KEY)
        if state is None:
            return
        self._polyak_ema = float(state.get(_POLYAK_EMA_KEY, 0.0))
        self._polyak_ema_count = int(state.get("_sf_polyak_ema_count", 0))
        if "_sf_polyak_beta" in state:
            self.polyak_beta = float(state["_sf_polyak_beta"])
        if "_sf_max_eta" in state:
            max_eta = float(state["_sf_max_eta"])
            if "_sf_max_eta_is_none" in state:
                self.max_eta = None if state["_sf_max_eta_is_none"] else max_eta
            else:
                self.max_eta = max_eta if max_eta > 0 else None
            _validate_max_eta(self.max_eta)
