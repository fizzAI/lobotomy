"""No-op optimizer that tracks step-skipping stats without updating parameters."""

from __future__ import annotations

import torch

from ..runtime.step import with_closure
from .skip_step import SkipStepOptimizer


class NoOpOptimizer(SkipStepOptimizer):
    """No-op optimizer for gathering training statistics without modifying parameters."""

    def __init__(
        self,
        params,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
    ) -> None:
        defaults = dict()
        super().__init__(
            params,
            defaults,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
        )

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                if not self._skip_decision:
                    state["step"] += 1
