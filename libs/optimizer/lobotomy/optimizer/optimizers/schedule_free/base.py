"""Shared machinery for fixed-learning-rate Schedule-Free optimizers.

``ScheduleFreeOptimizer`` owns the three iterates, outer-momentum annealing,
warmup, averaging weights, train/eval swapping, and checkpoint state.  Polyak
step sizing is deliberately implemented separately in :mod:`.plus_base` so an
ordinary Schedule-Free optimizer does not depend on a reported loss.

The `set_train_mode()` / `set_eval_mode()` methods swap model parameters
between the query point (for forward passes during training) and the
averaged iterate (for evaluation). These are not the same as
`nn.Module.train()` / `nn.Module.eval()` -- you should call both.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch

from ...runtime.batching import batch_by, tensor_update_key
from ...runtime.distributed import get_local_tensor
from ...runtime.state import first_parameter_state
from ..skip_step import SkipStepOptimizer

log = logging.getLogger(__name__)

# Keys for persisting optimizer-global scalar state in per-parameter state dicts.
_STEP_KEY = "_schedule_free_step"
_GAMMA_MAX_KEY = "_schedule_free_gamma_max"
_WEIGHT_SUM_KEY = "_schedule_free_weight_sum"
_TOTAL_STEPS_KEY = "_schedule_free_total_steps"
_FP32_STATE_KEYS = ("x", "z", "moment1_ema", "moment2_ema")


def write_schedule_free_query(
    query: torch.Tensor,
    average: torch.Tensor,
    base: torch.Tensor,
    beta: float,
) -> None:
    """Blend in the iterate dtype, then cast once into the model parameter."""
    if query.dtype == average.dtype:
        query.copy_(average)
        query.lerp_(base, 1 - beta)
    else:
        query.copy_(average.lerp(base, 1 - beta))


def write_schedule_free_query_foreach(
    query: list[torch.Tensor],
    average: list[torch.Tensor],
    base: list[torch.Tensor],
    beta: float,
) -> None:
    """Multi-tensor query blend with a single cast to the parameter dtype."""
    if not query:
        return
    if query[0].dtype == average[0].dtype:
        torch._foreach_copy_(query, average)
        torch._foreach_lerp_(query, base, 1 - beta)
    else:
        blended = torch._foreach_lerp(average, base, 1 - beta)
        torch._foreach_copy_(query, blended)


def update_schedule_free_iterates(
    query: torch.Tensor,
    base: torch.Tensor,
    average: torch.Tensor,
    *,
    averaging_weight: float,
    beta: float,
    update_query_point: bool = True,
) -> None:
    """Average a new base iterate and optionally write the next query point."""
    average.lerp_(base, averaging_weight)
    if update_query_point:
        write_schedule_free_query(query, average, base, beta)


def update_schedule_free_iterates_foreach(
    query: list[torch.Tensor],
    base: list[torch.Tensor],
    average: list[torch.Tensor],
    *,
    averaging_weight: float,
    beta: float,
    update_query_point: bool = True,
) -> None:
    """Multi-tensor :func:`update_schedule_free_iterates`.

    The lists must line up entry-by-entry and share one device and dtype.
    """
    if not average:
        return
    torch._foreach_lerp_(average, base, averaging_weight)
    if update_query_point:
        write_schedule_free_query_foreach(query, average, base, beta)


def _iterate_batch_key(entry) -> tuple:
    """Batch key for one local (query, average, base) iterate triple."""
    query, average, base = entry
    return tensor_update_key(query, average, base)


class ScheduleFreeOptimizer(SkipStepOptimizer):
    """Schedule-free base with iterate averaging and momentum annealing."""

    def __init__(
        self,
        params,
        defaults: dict[str, Any],
        *,
        sf_beta: float,
        sf_beta_max: float,
        anneal_steps: int,
        warmup_steps: int,
        c_warmup_steps: int,
        r: float,
        weight_lr_power: float,
        rolling_interval_length: int,
        sigma_factor: int,
    ) -> None:
        super().__init__(
            params,
            defaults,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
        )
        if not (0.0 <= sf_beta < 1.0):
            raise ValueError(f"sf_beta must be in [0, 1), got {sf_beta}.")
        if not (0.0 <= sf_beta_max < 1.0):
            raise ValueError(f"sf_beta_max must be in [0, 1), got {sf_beta_max}.")
        if anneal_steps < -1:
            raise ValueError(
                f"anneal_steps must be >= -1, got {anneal_steps}. "
                "Use -1 to anneal over the full training run (requires set_total_steps())."
            )
        self.sf_beta = sf_beta
        self.sf_beta_max = sf_beta_max
        self.anneal_steps = anneal_steps
        self.warmup_steps = warmup_steps
        self.c_warmup_steps = c_warmup_steps
        self.r = r
        self.weight_lr_power = weight_lr_power
        self.peak_lr: float = 0.0
        self._step_count = 0
        self._gamma_max = 0.0
        self._weight_sum = 0.0
        self._beta_tilde = sf_beta
        self._train_mode = False
        self._total_steps: int | None = None

        self._last_alpha: float = 0.0

        # Pre-compute log constants for _compute_beta_tilde (avoid per-step math)
        self._log1m_beta: float = math.log1p(-sf_beta)
        self._log1m_beta_max: float = math.log1p(-sf_beta_max)

    @property
    def train_mode(self) -> bool:
        return self._train_mode

    def _compute_beta_tilde(self, t: int) -> float:
        if self.sf_beta_max <= self.sf_beta:
            return self.sf_beta
        if self.anneal_steps == -1:
            if self._total_steps is None:
                raise ValueError(
                    "'anneal_steps=-1' requires the total number of training steps. "
                    "Call set_total_steps() before training."
                )
            anneal_steps = self._total_steps
        else:
            anneal_steps = self.anneal_steps
        if anneal_steps <= 0:
            return self.sf_beta
        tau = min(t / anneal_steps, 1.0)
        return 1.0 - math.exp((1 - tau) * self._log1m_beta + tau * self._log1m_beta_max)

    def set_total_steps(self, total_steps: int | None) -> None:
        self._total_steps = total_steps

    def _compute_gamma(self, t: int, lr: float | None = None) -> float:
        """Compute the effective learning rate at step *t*, with optional warmup.

        If *lr* is not given, falls back to ``self.peak_lr``.
        """
        peak = lr if lr is not None else self.peak_lr
        if self.warmup_steps > 0:
            return peak * min(t / self.warmup_steps, 1.0)
        return peak

    def _validate_shared_lr(self) -> None:
        """Require the single LR used by the global averaging sequence."""
        for group in self.param_groups:
            if float(group["lr"]) != float(self.peak_lr):
                raise ValueError(
                    f"{type(self).__name__} requires one shared lr across parameter "
                    "groups so that its averaging weight remains global."
                )

    def _update_averaging_weight(self, t: int) -> float:
        """Compute the averaging weight for step *t*, updating internal state.

        This is not a pure function -- it accumulates into _weight_sum.
        """
        if t <= self.c_warmup_steps:
            return 1.0
        w = (t**self.r) * (self._gamma_max**self.weight_lr_power)
        self._weight_sum += w
        if self._weight_sum == 0.0:
            return 1.0
        return w / self._weight_sum

    def _init_schedule_free_state(self, p: torch.Tensor) -> None:
        """Initialise FP32 z/x buffers independently of the parameter dtype."""
        state = self.state[p]
        state["z"] = p.detach().to(dtype=torch.float32, copy=True)
        state["x"] = p.detach().to(dtype=torch.float32, copy=True)

    def _init_state(self, p: torch.Tensor, group: dict) -> None:
        """Initialize optimizer-specific state for a parameter."""
        raise NotImplementedError

    def _collect_schedule_free_state(
        self,
    ) -> dict[int, dict[str, Any]]:
        """Collect local gradient and iterate references for an update."""
        local_cache: dict[int, dict[str, Any]] = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if len(self.state[p]) == 0:
                    self._init_state(p, group)
                state = self.state[p]
                grad = get_local_tensor(p.grad).detach().float()
                base = get_local_tensor(state["z"])
                average = get_local_tensor(state["x"])
                local_cache[id(p)] = {
                    "p": p,
                    "group": group,
                    "g": grad,
                    "z": base,
                    "x": average,
                }
        return local_cache

    def _advance_step(self, t: int) -> None:
        """Update bookkeeping after a successful step."""
        self._step_count = t
        self._train_mode = True

    def _update_schedule_free_coefficients(
        self,
        t: int,
        step_scale: float = 1.0,
    ) -> tuple[float, float]:
        """Compute the global update and averaging coefficients for a step."""
        alpha = self._compute_gamma(t) * step_scale
        self._last_alpha = alpha
        self._gamma_max = max(self._gamma_max, alpha)
        return alpha, self._update_averaging_weight(t)

    def _local_iterate_triples(
        self,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Collect local ``(query, average, base)`` triples for every parameter.

        Parameters without iterates (never stepped) are skipped.
        """
        triples = []
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state.get(p)
                if state is None or "z" not in state or "x" not in state:
                    continue
                triples.append(
                    (
                        get_local_tensor(p),
                        get_local_tensor(state["x"]),
                        get_local_tensor(state["z"]),
                    )
                )
        return triples

    # -- Train / eval ---------------------------------------------------------

    @torch.no_grad()
    def set_train_mode(self):
        """Swap model parameters to the schedule-free query point for training.

        This writes y = beta_tilde * x + (1 - beta_tilde) * z into each
        parameter. Call this in addition to model.train() -- it does not
        set the module's training flag.
        """
        if self._train_mode:
            return
        for batch in batch_by(self._local_iterate_triples(), key=_iterate_batch_key):
            query, average, base = (list(items) for items in zip(*batch))
            write_schedule_free_query_foreach(query, average, base, self._beta_tilde)
        self._train_mode = True

    @torch.no_grad()
    def set_eval_mode(self):
        """Swap model parameters to the averaged iterate x for evaluation.

        Call this in addition to model.eval() -- it does not set the
        module's training flag.
        """
        if not self._train_mode:
            return
        for batch in batch_by(self._local_iterate_triples(), key=_iterate_batch_key):
            query, average, _base = (list(items) for items in zip(*batch))
            torch._foreach_copy_(query, average)
        self._train_mode = False

    # Backwards-compatible aliases
    def train(self):
        """Alias for :meth:`set_train_mode`. Prefer the explicit name."""
        return self.set_train_mode()

    def eval(self):
        """Alias for :meth:`set_eval_mode`. Prefer the explicit name."""
        return self.set_eval_mode()

    # -- Serialization --------------------------------------------------------

    def state_dict(self):
        self._sync_global_state()
        return super().state_dict()

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        # PyTorch casts floating optimizer state to each parameter's dtype.
        # Recover from the original checkpoint tensors, before that cast, so
        # FP32 checkpoints do not take a lossy round trip through BF16/FP16.
        # Older low-precision checkpoints are promoted, preserving their values.
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups):
            for saved_id, p in zip(saved_group["params"], group["params"]):
                saved_state = state_dict["state"].get(saved_id, {})
                for key in _FP32_STATE_KEYS:
                    if key in saved_state:
                        self.state[p][key] = saved_state[key].to(
                            device=p.device, dtype=torch.float32, copy=True
                        )
        self._restore_global_state()
        # Ensure model parameters contain the evaluation iterate x.
        # A checkpoint saved during training may have y in the parameters;
        # calling set_eval_mode() swaps to x regardless of current state.
        self._train_mode = True  # force set_eval_mode to actually run
        self.set_eval_mode()

    def _sync_global_state(self) -> None:
        state = first_parameter_state(self.param_groups, self.state)
        if state is None:
            return
        state[_STEP_KEY] = self._step_count
        state[_GAMMA_MAX_KEY] = self._gamma_max
        state[_WEIGHT_SUM_KEY] = self._weight_sum
        state[_TOTAL_STEPS_KEY] = self._total_steps if self._total_steps is not None else 0
        state["_sf_peak_lr"] = self.peak_lr
        state["_sf_sf_beta"] = self.sf_beta
        state["_sf_sf_beta_max"] = self.sf_beta_max
        state["_sf_anneal_steps"] = self.anneal_steps
        state["_sf_warmup_steps"] = self.warmup_steps
        state["_sf_c_warmup_steps"] = self.c_warmup_steps
        state["_sf_r"] = self.r
        state["_sf_weight_lr_power"] = self.weight_lr_power

    def _restore_global_state(self) -> None:
        state = first_parameter_state(self.param_groups, self.state, required_key=_STEP_KEY)
        if state is None:
            log.warning("No schedule-free global state found; starting from scratch.")
            return
        self._step_count = int(state[_STEP_KEY])
        self._gamma_max = float(state[_GAMMA_MAX_KEY])
        self._weight_sum = float(state[_WEIGHT_SUM_KEY])
        total_steps = int(state.get(_TOTAL_STEPS_KEY, 0))
        self._total_steps = total_steps if total_steps > 0 else None
        # Restore behavior-defining attributes if persisted
        if "_sf_peak_lr" in state:
            self.peak_lr = float(state["_sf_peak_lr"])
        if "_sf_sf_beta" in state:
            self.sf_beta = float(state["_sf_sf_beta"])
            self._log1m_beta = math.log1p(-self.sf_beta)
        if "_sf_sf_beta_max" in state:
            self.sf_beta_max = float(state["_sf_sf_beta_max"])
            self._log1m_beta_max = math.log1p(-self.sf_beta_max)
        if "_sf_anneal_steps" in state:
            self.anneal_steps = int(state["_sf_anneal_steps"])
        if "_sf_warmup_steps" in state:
            self.warmup_steps = int(state["_sf_warmup_steps"])
        if "_sf_c_warmup_steps" in state:
            self.c_warmup_steps = int(state["_sf_c_warmup_steps"])
        if "_sf_r" in state:
            self.r = float(state["_sf_r"])
        if "_sf_weight_lr_power" in state:
            self.weight_lr_power = float(state["_sf_weight_lr_power"])
        self._beta_tilde = self._compute_beta_tilde(self._step_count)
