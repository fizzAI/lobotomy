from dataclasses import dataclass

from lobotomy.optimizer import Lion, SkipStepLion, WeightDecayMode, lion_step

from .config import OptimConfig

__all__ = ["Lion", "LionConfig", "SkipStepLion", "SkipStepLionConfig", "lion_step"]


@OptimConfig.register("lion")
@dataclass
class LionConfig(OptimConfig[Lion]):
    """Configuration class for building :class:`lobotomy.optimizer.Lion`."""

    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.0
    weight_decay_mode: WeightDecayMode = "adamw"
    """Select AdamW, AdamC, Hyperball (fixed initial matrix norm), or no decay."""

    @classmethod
    def optimizer(cls) -> type[Lion]:
        """Get the optimizer class associated with this config."""
        return Lion


@OptimConfig.register("skip_step_lion")
@dataclass
class SkipStepLionConfig(OptimConfig[SkipStepLion]):
    """Configuration class for building :class:`lobotomy.optimizer.SkipStepLion`."""

    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.0
    rolling_interval_length: int = 128
    sigma_factor: int = 6
    weight_decay_mode: WeightDecayMode = "adamw"
    """Select AdamW, AdamC, Hyperball (fixed initial matrix norm), or no decay."""

    @classmethod
    def optimizer(cls) -> type[SkipStepLion]:
        """Get the optimizer class associated with this config."""
        return SkipStepLion
