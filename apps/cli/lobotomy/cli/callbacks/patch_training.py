"""Coordinate the optimizer reset between patch and token pretraining."""

from dataclasses import dataclass
from typing import Any, Dict

from .callback import Callback


@dataclass
class PatchTrainingCallback(Callback):
    """Reset optimizer state exactly once before loading the first token batch."""

    transitioned: bool = False

    def state_dict(self) -> Dict[str, Any]:
        """Save whether the phase boundary has already been applied."""
        patch = self.trainer.train_module.patch
        return {"transitioned": self.transitioned, "schedule": patch.as_dict()}

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Restore the transition marker and validate the complete schedule."""
        if state_dict["schedule"] != self.trainer.train_module.patch.as_dict():
            raise ValueError("Checkpoint patch schedule differs from the configured schedule")
        self.transitioned = state_dict["transitioned"]

    def pre_load_batch(self):
        """Apply the phase change before the loader advances its raw-token cursor."""
        module = self.trainer.train_module
        patch = module.patch
        if (
            not self.transitioned
            and patch.patch_steps > 0
            and patch.token_steps > 0
            and self.step >= patch.patch_steps
            and self.step < patch.total_steps
        ):
            module.reset_patch_optimizer()
            self.transitioned = True
