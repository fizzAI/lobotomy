import logging
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from math import cos, pi, sqrt
from typing import TYPE_CHECKING, Any

import torch

from lobotomy.config import Config, Registrable, StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError

from .config import INITIAL_LR_FIELD, LR_FIELD

if TYPE_CHECKING:
    from ..trainer_protocol import TrainerProtocol

log = logging.getLogger(__name__)


class SchedulerUnits(StrEnum):
    steps = "steps"
    tokens = "tokens"


@dataclass
class Scheduler(Config, Registrable, metaclass=ABCMeta):
    """
    Learning rate scheduler base class.
    """

    lr_field: str = LR_FIELD
    initial_lr_field: str = INITIAL_LR_FIELD
    units: SchedulerUnits = SchedulerUnits.steps

    @abstractmethod
    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        """
        Get the learning rate given the initial/max learning rate, current step/token
        count, and the maximum number of steps/tokens.
        """
        raise NotImplementedError

    def set_lr(self, group: dict[str, Any], trainer: "TrainerProtocol") -> float | torch.Tensor:
        """
        Set the learning rate on an optimizer param group given a trainer's state.
        """
        if (lr_field := self.lr_field) not in group and (
            initial_lr_field := self.initial_lr_field
        ) not in group:
            group_fields_list = "\n - ".join(
                [f"{k}: {v}" for k, v in group.items() if k != "params"]
            )
            raise RuntimeError(
                f"learning rate field '{lr_field}' and initial learning rate field "
                f"'{initial_lr_field}' not found in optimizer param group "
                f"with {len(group['params'])} parameter(s):\n"
                f" - {group_fields_list}"
            )

        # Ensure 'initial_lr' is set.
        if group.get(self.initial_lr_field) is None:
            group[self.initial_lr_field] = group[self.lr_field]

        # Set new LR.
        if self.units == SchedulerUnits.steps:
            if trainer.max_steps is None:
                raise OLMoConfigurationError(
                    "'max_steps' must be known in the trainer for step-based scheduling."
                )
            new_lr = self.get_lr(
                group[self.initial_lr_field],
                trainer.global_step,
                trainer.max_steps,
            )
        elif self.units == SchedulerUnits.tokens:
            if trainer.max_tokens is None:
                raise OLMoConfigurationError(
                    "'max_tokens' must be known in the trainer for token-based scheduling."
                )
            new_lr = self.get_lr(
                group[self.initial_lr_field],
                trainer.global_train_tokens_seen,
                trainer.max_tokens,
            )
        else:
            raise NotImplementedError(self.units)

        if isinstance(current_lr := group.get(self.lr_field), torch.Tensor):
            current_lr.fill_(new_lr)
        else:
            group[self.lr_field] = new_lr

        return new_lr


@Scheduler.register("constant")
@dataclass
class ConstantScheduler(Scheduler):
    """
    Constant learning rate schedule, basically a no-op.
    """

    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        del current, t_max
        return initial_lr


@Scheduler.register("constant_with_warmup")
@dataclass
class ConstantWithWarmup(Scheduler):
    """
    Constant learning rate schedule with a warmup.
    """

    warmup: int | None = None
    warmup_fraction: float | None = None
    warmup_min_lr: float = 0.0

    def __post_init__(self, *args):
        del args

        _validate_duration(self.warmup, self.warmup_fraction, "warmup")

    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        warmup = _resolve_duration(self.warmup, self.warmup_fraction, t_max)

        if warmup > 0 and current <= warmup:
            return _linear_warmup(initial_lr, current, warmup, self.warmup_min_lr)

        return initial_lr


@Scheduler.register("wsd")
@dataclass
class WSD(Scheduler):
    """
    Warmup-stable-decay scheduler.

    A zero warmup or decay duration skips that phase, including when a fraction
    rounds to zero. With no decay, the peak LR is retained through the final step.
    """

    warmup: int | None = None
    warmup_fraction: float | None = None
    decay: int | None = None
    decay_fraction: float | None = 0.1
    warmup_min_lr: float = 0.0
    decay_min_lr: float = 0.0

    def __post_init__(self, *args):
        del args

        _validate_duration(self.warmup, self.warmup_fraction, "warmup")

        _validate_duration(self.decay, self.decay_fraction, "decay")

    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        warmup = _resolve_duration(self.warmup, self.warmup_fraction, t_max)

        if warmup > 0 and current <= warmup:
            return _linear_warmup(initial_lr, current, warmup, self.warmup_min_lr)

        decay = _resolve_duration(self.decay, self.decay_fraction, t_max)

        if decay > 0 and current >= t_max - decay:
            return _linear_decay(initial_lr, t_max - current, decay, self.decay_min_lr)

        return initial_lr


@Scheduler.register("fractionation")
@dataclass
class FractionationScheduler(Scheduler):
    """
    Repeat linear warmup, optional stable, and linear decay phases at a fixed interval.

    Inspired by repeated induction and emergence in hypnotic fractionation, each cycle
    raises the LR from ``initial_lr * alpha_f`` to ``initial_lr``, optionally holds it
    there, then lowers it to the same floor. Warmup repeats in every cycle. Set
    ``stable=0`` for a triangular pattern, or also set ``warmup=0`` for a sawtooth
    with an abrupt rise after each interval.

    Durations are measured in :attr:`~Scheduler.units` (steps or tokens). Decay takes
    the remainder of each interval, which must be positive. Exact positive multiples
    of ``interval`` belong to the ending cycle and return the LR floor; the next
    step/token begins the next warmup (or jumps to the decay phase if warmup is zero).

    Like an absolute-time :class:`ComposableScheduler`, this scheduler ignores ``t_max``.
    Cycles repeat until training stops, so extending training preserves the schedule.
    Training that ends partway through a cycle does not necessarily end at the LR floor.

    For example, a 1,000-step cycle with 100 steps of warmup, 200 stable steps, and
    700 steps of decay down to 10% of the peak LR::

        scheduler = FractionationScheduler(interval=1_000, warmup=100, stable=200, alpha_f=0.1)
    """

    interval: int = 1_000
    """Duration of each complete warmup-stable-decay cycle."""

    warmup: int = 100
    """Linear warmup duration in each cycle; zero gives an abrupt rise."""

    stable: int = 0
    """Duration at the peak LR in each cycle; zero omits the stable phase."""

    alpha_f: float = 0.0
    """LR floor as a fraction of the initial/peak LR, between zero and one."""

    def __post_init__(self, *args):
        del args
        for name in ("interval", "warmup", "stable"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise OLMoConfigurationError(f"'{name}' must be an integer.")
        if self.interval <= 0:
            raise OLMoConfigurationError("'interval' must be > 0.")
        if self.warmup < 0 or self.stable < 0:
            raise OLMoConfigurationError("'warmup' and 'stable' must be >= 0.")
        if self.warmup + self.stable >= self.interval:
            raise OLMoConfigurationError(
                "'warmup' + 'stable' must be less than 'interval' to leave time for decay."
            )
        if not 0.0 <= self.alpha_f <= 1.0:
            raise OLMoConfigurationError("'alpha_f' must be between 0 and 1.")

    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        """Get the LR at an absolute step/token count, independent of ``t_max``."""
        del t_max
        # Keep interval endpoints at the floor, including when warmup is disabled.
        position = (current - 1) % self.interval + 1 if current > 0 else 0
        min_lr = initial_lr * self.alpha_f
        if position == self.interval:
            return min_lr
        if position < self.warmup:
            return min_lr + (initial_lr - min_lr) * (position / self.warmup)
        if position < self.warmup + self.stable:
            return initial_lr
        decay = self.interval - self.warmup - self.stable
        return min_lr + (initial_lr - min_lr) * ((self.interval - position) / decay)


@Scheduler.register("power_lr")
@dataclass
class PowerLR(Scheduler):
    """
    Power learning‑rate schedule with

    1. **Linear warm‑up** to a reference peak LR (`initial_lr`) during the first
       `warmup` steps/tokens.
    2. **Power phase** where the LR decays following a power‑law
       `lr = initial_lr * (current / warmup) ** b`.
       This makes the LR independent of the eventual training horizon.
    3. **Optional linear decay tail** during the last `decay` steps/tokens to
       smoothly anneal to `decay_min_lr`.

    Notes
    -----
    * `b` should be *negative* (e.g. ‑0.51); magnitude controls how quickly the
      LR decays in the power phase.
    * If both `warmup` and `warmup_fraction` (or both `decay` and
      `decay_fraction`) are specified, an `OLMoConfigurationError` is raised to
      mirror the behaviour of other schedulers in this file.
    """

    b: float = -0.51  # power‑law exponent (negative)
    warmup: int | None = None
    warmup_fraction: float | None = None
    warmup_min_lr: float = 0.0

    decay: int | None = None
    decay_fraction: float | None = 0.1
    decay_min_lr: float = 0.0

    def __post_init__(self, *args):
        del args

        # --- sanity checks -------------------------------------------------------------
        _validate_duration(self.warmup, self.warmup_fraction, "warmup")

        _validate_duration(self.decay, self.decay_fraction, "decay")

        if self.b >= 0:
            raise OLMoConfigurationError("'b' must be negative for a decaying power‑law.")

    # -------------------------------------------------------------------------
    # Core scheduling logic
    # -------------------------------------------------------------------------
    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        """
        Compute the learning rate for the given *current* step/token count.

        *Linear warm‑up*:
            lr = warmup_min_lr + (initial_lr - warmup_min_lr) * current / warmup

        *Power phase*:
            lr = initial_lr * (current / warmup) ** b

        *Linear decay tail* (last ``decay`` steps/tokens):
            lr is linearly annealed from the power‑phase value at the start of
            the tail to ``decay_min_lr``.
        """
        # --- warm‑up and decay extents ------------------------------------------------
        warmup = _resolve_duration(self.warmup, self.warmup_fraction, t_max)
        decay = _resolve_duration(self.decay, self.decay_fraction, t_max)

        # --- phase 1: warm‑up ---------------------------------------------------------
        if current <= warmup:
            return _linear_warmup(initial_lr, current, warmup, self.warmup_min_lr)

        # --- phase 3: linear decay tail ----------------------------------------------
        if current >= t_max - decay:
            # lr at the beginning of decay‑tail
            lr_start_tail = initial_lr * ((t_max - decay) / warmup) ** self.b
            return _linear_decay(lr_start_tail, t_max - current, decay, self.decay_min_lr)

        # --- phase 2: power‑law region -----------------------------------------------
        return initial_lr * (current / warmup) ** self.b


@Scheduler.register("linear_with_warmup")
@dataclass
class LinearWithWarmup(Scheduler):
    """
    Linear learning rate schedule with a warmup.
    """

    alpha_f: float = 0.1
    t_max: int | None = None
    warmup: int | None = None
    warmup_fraction: float | None = None
    warmup_min_lr: float = 0.0

    def __post_init__(self, *args):
        del args

        _validate_duration(self.warmup, self.warmup_fraction, "warmup")

    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        t_max = t_max if self.t_max is None else self.t_max
        eta_min = initial_lr * self.alpha_f

        warmup = _resolve_duration(self.warmup, self.warmup_fraction, t_max)

        if current < warmup:
            return _linear_warmup(initial_lr, current, warmup, self.warmup_min_lr)
        if current >= t_max:
            return eta_min
        current = current - warmup
        t_max = t_max - warmup
        return initial_lr - (initial_lr - eta_min) * (current / t_max)


@Scheduler.register("air")
@dataclass
class AIR(Scheduler):
    """Affine inverse-square-root decay after linear warmup."""

    warmup: int | None = None
    warmup_fraction: float | None = None
    warmup_min_lr: float = 0.0
    alpha_f: float = 0.1
    time_scale_fraction: float = 0.125
    t_max: int | None = None

    def __post_init__(self, *args):
        del args
        _validate_duration(self.warmup, self.warmup_fraction, "warmup")
        if self.warmup is not None and self.warmup < 0:
            raise OLMoConfigurationError("'warmup' must be nonnegative.")
        if not 0 <= self.alpha_f <= 1:
            raise OLMoConfigurationError("'alpha_f' must be between 0 and 1.")
        if not 0 < self.time_scale_fraction < float("inf"):
            raise OLMoConfigurationError("'time_scale_fraction' must be finite and positive.")

    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        t_max = t_max if self.t_max is None else self.t_max
        warmup = _resolve_duration(self.warmup, self.warmup_fraction, t_max)
        if t_max <= warmup:
            raise OLMoConfigurationError("AIR requires a positive decay duration after warmup.")
        if current < warmup:
            return _linear_warmup(initial_lr, current, warmup, self.warmup_min_lr)
        if current >= t_max:
            return initial_lr * self.alpha_f

        progress = (current - warmup) / (t_max - warmup)
        q = 1 / sqrt(1 + progress / self.time_scale_fraction)
        q_end = 1 / sqrt(1 + 1 / self.time_scale_fraction)
        return initial_lr * (self.alpha_f + (1 - self.alpha_f) * (q - q_end) / (1 - q_end))


@Scheduler.register("cos_with_warmup")
@dataclass
class CosWithWarmup(Scheduler):
    """
    Cosine learning rate schedule with a warmup.
    """

    warmup: int | None = None
    warmup_fraction: float | None = None
    alpha_f: float = 0.1
    t_max: int | None = None
    warmup_min_lr: float = 0.0

    def __post_init__(self, *args):
        del args

        _validate_duration(self.warmup, self.warmup_fraction, "warmup")

    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        t_max = t_max if self.t_max is None else self.t_max
        eta_min = initial_lr * self.alpha_f

        warmup = _resolve_duration(self.warmup, self.warmup_fraction, t_max)

        if current < warmup:
            return _linear_warmup(initial_lr, current, warmup, self.warmup_min_lr)
        if current >= t_max:
            return eta_min
        current = current - warmup
        t_max = t_max - warmup
        return eta_min + (initial_lr - eta_min) * (1 + cos(pi * current / t_max)) / 2


def _validate_duration(duration: int | None, fraction: float | None, name: str) -> None:
    if (fraction is None) == (duration is None):
        raise OLMoConfigurationError(f"Either '{name}_fraction' or '{name}' must be specified.")
    if fraction is not None and not 0 <= fraction <= 1:
        raise OLMoConfigurationError(f"'{name}_fraction' must be between 0 and 1.")


def _resolve_duration(duration: int | None, fraction: float | None, t_max: int) -> int:
    if duration is not None:
        return duration
    assert fraction is not None
    return round(t_max * fraction)


def _linear_warmup(
    initial_lr: float | torch.Tensor, current: int, warmup: int, warmup_min_lr: float = 0.0
) -> float | torch.Tensor:
    if isinstance(initial_lr, float):  # not worth the potential host-device sync if it's a tensor
        assert 0 <= warmup_min_lr < initial_lr
    return warmup_min_lr + (initial_lr - warmup_min_lr) * min(current, warmup) / warmup


def _linear_decay(
    initial_lr: float | torch.Tensor,
    step_from_end: int,
    decay: int,
    decay_min_lr: float = 0.0,
) -> float | torch.Tensor:
    if isinstance(initial_lr, float):  # not worth the potential host-device sync if it's a tensor
        assert 0 <= decay_min_lr < initial_lr

    return decay_min_lr + (initial_lr - decay_min_lr) * min(step_from_end, decay) / decay
