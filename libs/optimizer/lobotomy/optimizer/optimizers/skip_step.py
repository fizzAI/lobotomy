"""Base optimizer with loss-spike / grad-norm-spike step skipping."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Union

import torch
from torch.optim.optimizer import Optimizer

from .._utils import get_default_device
from ..runtime.state import first_parameter_state

ParamsT = Union[Iterable[torch.Tensor], Iterable[dict[str, Any]]]


class _RunningStats:
    """Ring-buffer backed running mean/variance tracker."""

    __slots__ = (
        "_buf",
        "_count",
        "_maxlen",
        "_pos",
        "_prev_count",
        "_prev_sum",
        "_prev_sum_sq",
    )

    def __init__(self, maxlen: int) -> None:
        self._maxlen = maxlen
        self._buf: list[float | None] = [None] * maxlen
        self._pos: int = 0
        self._count: int = 0
        # Running sums over all values except the most recent.
        self._prev_sum: float = 0.0
        self._prev_sum_sq: float = 0.0
        self._prev_count: int = 0

    def __len__(self) -> int:
        return self._count

    def append(self, value: float) -> None:
        # When the buffer is full, the value being evicted was the previous "newest"
        # that had been promoted to the prev window.  Remove it from prev sums.
        if self._count == self._maxlen:
            evicted = self._buf[self._pos]
            if evicted is not None:
                # The evicted value is in the previous window, since the newest
                # value is at the slot immediately before this one.
                self._prev_sum -= evicted
                self._prev_sum_sq -= evicted * evicted
                self._prev_count -= 1

        # The current "newest" value (if any) moves from newest to prev.
        if self._count > 0:
            newest_idx = (self._pos - 1) % self._maxlen
            newest_val = self._buf[newest_idx]
            if newest_val is not None:
                self._prev_sum += newest_val
                self._prev_sum_sq += newest_val * newest_val
                self._prev_count += 1

        # Write the new value.
        self._buf[self._pos] = value
        self._pos = (self._pos + 1) % self._maxlen
        if self._count < self._maxlen:
            self._count += 1

    def pop_last(self) -> None:
        """Remove a rejected observation from the comparison window."""
        if self._count == 0:
            return
        newest_idx = (self._pos - 1) % self._maxlen
        self._buf[newest_idx] = None
        self._pos = newest_idx
        self._count -= 1
        if self._count > 0:
            previous_newest = self._buf[(self._pos - 1) % self._maxlen]
            if previous_newest is not None:
                self._prev_sum -= previous_newest
                self._prev_sum_sq -= previous_newest * previous_newest
                self._prev_count -= 1

    @property
    def last(self) -> float | None:
        if self._count == 0:
            return None
        return self._buf[(self._pos - 1) % self._maxlen]

    def mean_std_prev(self) -> tuple[float, float]:
        """Mean and sample std (Bessel-corrected) of all values except the most recent."""
        n = self._prev_count
        if n == 0:
            return 0.0, 0.0
        mean = self._prev_sum / n
        if n < 2:
            return mean, 0.0
        var = (self._prev_sum_sq - n * mean * mean) / (n - 1)  # Bessel's correction
        std = var**0.5 if var > 0 else 0.0
        return mean, std

    def state_dict(self) -> dict:
        return {
            "buf": list(self._buf),
            "pos": self._pos,
            "count": self._count,
            "maxlen": self._maxlen,
            "prev_sum": self._prev_sum,
            "prev_sum_sq": self._prev_sum_sq,
            "prev_count": self._prev_count,
        }

    def load_state_dict(self, d: dict) -> None:
        self._maxlen = d["maxlen"]
        self._buf = list(d["buf"])
        self._pos = d["pos"]
        self._count = d["count"]
        self._prev_sum = d["prev_sum"]
        self._prev_sum_sq = d["prev_sum_sq"]
        self._prev_count = d["prev_count"]


class SkipStepOptimizer(Optimizer):
    """Optimizer that skips updates on loss or gradient-norm spikes.

    Set `latest_loss` and (optionally) `latest_grad_norm` before calling
    `step()`. Steps are skipped when current values exceed the rolling
    mean + sigma_factor standard deviations.
    """

    def __init__(
        self,
        params: ParamsT,
        defaults: dict[str, Any],
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
    ) -> None:
        super().__init__(params, defaults)
        if rolling_interval_length < 1:
            raise ValueError("rolling_interval_length must be >= 1")
        if not math.isfinite(sigma_factor) or sigma_factor < 0:
            raise ValueError("sigma_factor must be finite and >= 0")
        self.rolling_interval_length = rolling_interval_length
        self.sigma_factor = sigma_factor
        self._loss_stats = _RunningStats(rolling_interval_length + 1)
        self._grad_norm_stats = _RunningStats(rolling_interval_length + 1)
        self._device: torch.device | None = None
        self._step_skipped: torch.Tensor | None = None
        self._skip_decision: bool = False
        self._step_factor_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
        self._latest_loss_raw: float | None = None
        self._latest_grad_norm_raw: float | None = None
        self._latest_loss_report_version = 0
        self._loss_pending = False
        self._grad_norm_pending = False
        self._loss_spike = False
        self._grad_norm_spike = False

    # -- Serialization for rolling statistics -----------------------------------

    def _restore_skip_step_state(self) -> None:
        """Restore statistics embedded in checkpoints made before this format."""
        state = first_parameter_state(self.param_groups, self.state)
        if state is None:
            return
        if "_skip_step_loss_stats" in state:
            self._loss_stats.load_state_dict(state["_skip_step_loss_stats"])
            self.rolling_interval_length = self._loss_stats._maxlen - 1
        if "_skip_step_grad_norm_stats" in state:
            self._grad_norm_stats.load_state_dict(state["_skip_step_grad_norm_stats"])

    def state_dict(self):
        result = super().state_dict()
        result["_skip_step_stats"] = {
            "loss": self._loss_stats.state_dict(),
            "grad_norm": self._grad_norm_stats.state_dict(),
            "rolling_interval_length": self.rolling_interval_length,
            "sigma_factor": self.sigma_factor,
        }
        return result

    def load_state_dict(self, state_dict) -> None:
        stats = state_dict.get("_skip_step_stats")
        super().load_state_dict(state_dict)
        if stats is None:
            self._restore_skip_step_state()
        else:
            self._loss_stats.load_state_dict(stats["loss"])
            self._grad_norm_stats.load_state_dict(stats["grad_norm"])
            self.rolling_interval_length = stats.get(
                "rolling_interval_length", self._loss_stats._maxlen - 1
            )
            self.sigma_factor = stats.get("sigma_factor", self.sigma_factor)
        self._latest_loss_raw = None
        self._latest_grad_norm_raw = None
        self._latest_loss_report_version = 0
        self._loss_pending = False
        self._grad_norm_pending = False
        self._loss_spike = False
        self._grad_norm_spike = False
        self._skip_decision = False
        self._step_skipped = None

    @property
    def device(self) -> torch.device:
        if self._device is None:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.numel() > 0:
                        self._device = p.device
                        break
            if self._device is None:
                self._device = get_default_device()
        return self._device

    def _get_cached_tensor(self, device: torch.device, value: float) -> torch.Tensor:
        """Return a pre-allocated tensor for *value* on *device*, creating it once."""
        cache = self._step_factor_cache.get(device)
        if cache is None:
            zero = torch.tensor(0.0, device=device)
            one = torch.tensor(1.0, device=device)
            cache = (zero, one)
            self._step_factor_cache[device] = cache
        return cache[0] if value == 0.0 else cache[1]

    @property
    def step_skipped(self) -> torch.Tensor:
        if self._step_skipped is not None:
            return self._step_skipped
        return torch.tensor(0.0)

    @property
    def latest_loss(self) -> torch.Tensor | None:
        val = self._latest_loss_raw
        if val is None:
            val = self._loss_stats.last
        if val is None:
            return None
        return torch.tensor(val)

    def _prepare_latest_loss(self, loss):  # type: ignore[no-untyped-def]
        """Transform a reported loss before recording it.

        Subclasses can override this hook when the scalar needs collective
        processing. It deliberately runs before the rolling statistics are
        updated so every process records the same value.
        """
        return loss

    @latest_loss.setter
    def latest_loss(self, loss: torch.Tensor):
        loss = self._prepare_latest_loss(loss)
        val = float(loss.detach()) if isinstance(loss, torch.Tensor) else float(loss)
        self._latest_loss_raw = val
        self._latest_loss_report_version += 1
        self._loss_pending = True
        if math.isfinite(val):
            self._loss_stats.append(val)

    @property
    def latest_grad_norm(self) -> torch.Tensor | None:
        val = self._latest_grad_norm_raw
        if val is None:
            val = self._grad_norm_stats.last
        if val is None:
            return None
        return torch.tensor(val)

    @latest_grad_norm.setter
    def latest_grad_norm(self, grad_norm: torch.Tensor):
        val = float(grad_norm)
        self._latest_grad_norm_raw = val
        self._grad_norm_pending = True
        if math.isfinite(val):
            self._grad_norm_stats.append(val)

    @torch._dynamo.disable()
    def get_step_factor(self) -> torch.Tensor:
        """Returns 1.0 if the step should proceed, 0.0 if it should be skipped.

        Also sets self._skip_decision to a CPU bool for callers that
        need the decision without a GPU sync via .item().
        """
        dev = self.device

        min_observations = max(2, self.rolling_interval_length // 2)
        loss_appended = (
            self._loss_pending
            and self._latest_loss_raw is not None
            and math.isfinite(self._latest_loss_raw)
        )
        norm_appended = (
            self._grad_norm_pending
            and self._latest_grad_norm_raw is not None
            and math.isfinite(self._latest_grad_norm_raw)
        )
        if self._loss_pending:
            current_loss = self._latest_loss_raw
            if current_loss is not None:
                if not math.isfinite(current_loss):
                    self._loss_spike = True
                else:
                    self._loss_spike = False
                    if len(self._loss_stats) >= min_observations:
                        mean, std = self._loss_stats.mean_std_prev()
                        self._loss_spike = current_loss - mean > self.sigma_factor * std
            self._loss_pending = False

        if self._grad_norm_pending:
            current_norm = self._latest_grad_norm_raw
            if current_norm is not None:
                if not math.isfinite(current_norm):
                    self._grad_norm_spike = True
                else:
                    self._grad_norm_spike = False
                    if len(self._grad_norm_stats) >= min_observations:
                        mean, std = self._grad_norm_stats.mean_std_prev()
                        self._grad_norm_spike = current_norm - mean > self.sigma_factor * std
            self._grad_norm_pending = False

        skip = self._loss_spike or self._grad_norm_spike
        if skip:
            if loss_appended:
                self._loss_stats.pop_last()
            if norm_appended:
                self._grad_norm_stats.pop_last()
        self._skip_decision = skip
        return self._get_cached_tensor(dev, 0.0 if skip else 1.0)
