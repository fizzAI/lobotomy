from dataclasses import dataclass

from lobotomy.optimizer import NoOpOptimizer

from .config import OptimConfig

__all__ = ["NoOpConfig", "NoOpOptimizer"]


@OptimConfig.register("noop")
@dataclass
class NoOpConfig(OptimConfig[NoOpOptimizer]):
    """Configuration class for building :class:`lobotomy.optimizer.NoOpOptimizer`."""

    rolling_interval_length: int = 128
    """The rolling window used to compute loss and gradient-norm statistics."""

    sigma_factor: int = 6
    """The number of standard deviations above the mean at which to skip a step."""

    @classmethod
    def optimizer(cls) -> type[NoOpOptimizer]:
        """Get the optimizer class associated with this config."""
        return NoOpOptimizer
