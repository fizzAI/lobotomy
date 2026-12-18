from dataclasses import dataclass

import torch

from lobotomy.optimizer import SkipStepAdamW, WeightDecayMode, adamw_step
from lobotomy.runtime.dtypes import DType

from .config import OptimConfig

__all__ = ["AdamWConfig", "SkipStepAdamW", "SkipStepAdamWConfig", "adamw_step"]


@OptimConfig.register("adamw")
@dataclass
class AdamWConfig(OptimConfig[torch.optim.AdamW]):
    """Configuration class for building a :class:`torch.optim.AdamW` optimizer."""

    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 1e-2
    foreach: bool | None = None
    fused: bool | None = None

    @classmethod
    def optimizer(cls) -> type[torch.optim.AdamW]:
        """Get the optimizer class associated with this config."""
        return torch.optim.AdamW


@OptimConfig.register("skip_step_adamw")
@dataclass
class SkipStepAdamWConfig(OptimConfig[SkipStepAdamW]):
    """Configuration class for building :class:`lobotomy.optimizer.SkipStepAdamW`."""

    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 1e-2
    dtype: DType | None = None
    """The dtype to use for the first- and second-moment buffers."""

    rolling_interval_length: int = 128
    """The rolling window used to compute loss and gradient-norm statistics."""

    sigma_factor: int = 6
    """The number of standard deviations above the mean at which to skip a step."""

    weight_decay_mode: WeightDecayMode = "adamw"
    """Select AdamW, AdamC, Hyperball (fixed initial matrix norm), or no decay."""

    @classmethod
    def optimizer(cls) -> type[SkipStepAdamW]:
        """Get the optimizer class associated with this config."""
        return SkipStepAdamW
