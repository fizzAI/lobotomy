"""Resolved raw-token budgets for patch pretraining."""

import math
from dataclasses import dataclass

from lobotomy.modeling.config import Config


@dataclass
class PatchTrainingConfig(Config):
    """A whole-step patch phase followed by ordinary next-token training.

    Use :meth:`from_budget` to resolve the raw-token fraction. Attach a matching
    :class:`~lobotomy.data.PatchDataLoader` and
    :class:`~lobotomy.train.callbacks.PatchTrainingCallback` to the trainer.
    Sequence length and microbatch capacity are measured in transformer positions.
    """

    size: int = 4
    patch_steps: int = 0
    token_steps: int = 0
    batch_size: int = 1

    def __post_init__(self):
        if self.size < 2 or self.patch_steps < 0 or self.token_steps < 0 or self.batch_size < 1:
            raise ValueError("Invalid patch size, phase lengths, or batch size")

    @classmethod
    def from_budget(
        cls, *, size: int, frac: float, tokens: int, batch_size: int
    ) -> "PatchTrainingConfig":
        """Round the patch phase down and cover the remaining budget with token steps."""
        if isinstance(size, bool) or not isinstance(size, int) or size < 2:
            raise ValueError("Patch size must be an integer >= 2")
        if not math.isfinite(frac) or not 0 <= frac <= 1 or tokens < 1 or batch_size < 1:
            raise ValueError("Patch fraction must be in [0, 1] and budgets must be positive")
        patch_steps = math.floor(frac * tokens / (size * batch_size))
        token_steps = math.ceil((tokens - patch_steps * size * batch_size) / batch_size)
        if frac == 1:
            patch_steps = math.ceil(tokens / (size * batch_size))
            token_steps = 0
        if 0 < frac < 1 and patch_steps == 0:
            raise ValueError("Raw-token budget is too small for a patch step at this fraction")
        return cls(
            size=size, patch_steps=patch_steps, token_steps=token_steps, batch_size=batch_size
        )

    @property
    def total_steps(self) -> int:
        """Total optimizer steps in both phases."""
        return self.patch_steps + self.token_steps

    @property
    def patch_tokens(self) -> int:
        """Raw tokens consumed during patch prediction."""
        return self.patch_steps * self.size * self.batch_size

    @property
    def total_tokens(self) -> int:
        """Actual raw-token budget after whole-step rounding."""
        return self.patch_tokens + self.token_steps * self.batch_size
