from dataclasses import dataclass
from typing import Optional, Tuple, Type

from prejac import (
    ScheduleFreeAdamW,
    ScheduleFreeOptimizer,
    ScheduleFreePlusAdamW,
    WeightDecayMode,
    schedule_free_adamw_step,
)

from lobotomy.modeling.config import DType
from .config import OptimConfig

__all__ = [
    "ScheduleFreeAdamW",
    "ScheduleFreeAdamWConfig",
    "ScheduleFreeOptimizer",
    "schedule_free_adamw_step",
    "ScheduleFreePlusAdamW",
    "ScheduleFreePlusAdamWConfig",
]


@OptimConfig.register("schedule_free_adamw")
@dataclass
class ScheduleFreeAdamWConfig(OptimConfig[ScheduleFreeAdamW]):
    """Configuration class for building :class:`prejac.ScheduleFreeAdamW`."""

    lr: float = 0.0025
    """The peak value of the linear warmup schedule."""

    betas: Tuple[float, float] = (0.9, 0.95)
    """The Adam first- and second-moment coefficients."""

    eps: float = 1e-8
    """The numerical stability constant."""

    weight_decay: float = 0.0
    """The AdamC weight-decay coefficient."""

    weight_decay_mode: WeightDecayMode = "adamc"

    sf_beta: float = 0.9
    """The schedule-free momentum used to blend the average and base iterates."""

    sf_beta_max: float = 0.95
    """The maximum schedule-free momentum when annealing is enabled."""

    anneal_steps: int = 0
    """Steps over which to anneal ``sf_beta``; ``-1`` uses the full training run."""

    warmup_steps: int = 0
    """Steps over which the peak learning rate linearly warms up."""

    c_warmup_steps: int = 0
    """Steps during which the averaging weight is forced to one."""

    r: float = 0.0
    """The polynomial weighting power used for the schedule-free average."""

    weight_lr_power: float = 2.0
    """The learning-rate power used in the schedule-free averaging weights."""

    dtype: Optional[DType] = None
    """The dtype to use for the first- and second-moment buffers."""

    rolling_interval_length: int = 128
    """The rolling window used to compute loss and gradient-norm statistics."""

    sigma_factor: int = 6
    """The number of standard deviations above the mean at which to skip a step."""

    @classmethod
    def optimizer(cls) -> Type[ScheduleFreeAdamW]:
        """Get the optimizer class associated with this config."""
        return ScheduleFreeAdamW


@OptimConfig.register("schedule_free_plus_adamw")
@dataclass
class ScheduleFreePlusAdamWConfig(ScheduleFreeAdamWConfig):
    """Configuration for adaptive :class:`prejac.ScheduleFreePlusAdamW`."""

    lr: float = 1.0
    """Multiplier for the adaptive step size."""

    polyak_beta: float = 0.9
    """Decay coefficient for the Polyak loss estimate."""

    max_eta: Optional[float] = None
    """Optional upper bound on the adaptive step size."""

    @classmethod
    def optimizer(cls) -> Type[ScheduleFreePlusAdamW]:
        """Get the optimizer class associated with this config."""
        return ScheduleFreePlusAdamW
