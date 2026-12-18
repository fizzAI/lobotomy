"""Mechanic learning-rate tuning with distributed-checkpoint-compatible state."""

from dataclasses import dataclass
from typing import Any

import torch

from lobotomy.optimizer import MechanicAdamW as PrejacMechanicAdamW
from lobotomy.optimizer import MechanicMuon as PrejacMechanicMuon
from lobotomy.optimizer import MechanicOptimizer, WeightDecayMode
from lobotomy.runtime.dtypes import DType

from .config import OptimConfig
from .muon import MuonConfig

__all__ = [
    "MechanicAdamW",
    "MechanicAdamWConfig",
    "MechanicMuon",
    "MechanicMuonConfig",
    "MechanicOptimizer",
]

_BASE_PREFIX = "_mechanic_base_"
_TUNER_PREFIX = "_mechanic_tuner_"
_SETTINGS_KEY = "_mechanic_settings"


class _CheckpointableMechanicOptimizer(MechanicOptimizer):
    def _checkpoint_settings(self) -> torch.Tensor:
        return torch.tensor(
            [
                self.s_init,
                self.s_decay,
                self.mechanic_eps,
                self.store_delta,
                self.step_count,
                *self.mechanic_betas,
            ],
            dtype=torch.float64,
        )

    def _sync_checkpoint_state(self) -> None:
        metadata = {
            _SETTINGS_KEY: self._checkpoint_settings(),
            **{f"{_TUNER_PREFIX}{k}": v for k, v in (self._tuner or {}).items()},
        }
        for param, state in self.state.items():
            state.update(metadata)
            state.update(
                {
                    f"{_BASE_PREFIX}{k}": v
                    for k, v in self.base_optimizer.state.get(param, {}).items()
                }
            )

    def step(self, closure=None):
        """Take a Mechanic step and expose checkpoint keys in the live parameter state."""
        result = super().step(closure)
        # PyTorch's flattened-state loader enumerates optim.state[param], rather than
        # state_dict()["state"][pid]. Keep the packed keys visible there as well.
        self._sync_checkpoint_state()
        return result

    def state_dict(self) -> dict[str, Any]:
        """Store the base state and global tuner under parameter IDs for PyTorch DCP."""
        original = super().state_dict()
        metadata = original["_mechanic"]
        base_state = original["_mechanic_base_optimizer"]["state"]
        settings = self._checkpoint_settings()
        state = {}
        for group in original["param_groups"]:
            for pid in group["params"]:
                state[pid] = {
                    **original["state"].get(pid, {}),
                    **{f"{_BASE_PREFIX}{k}": v for k, v in base_state.get(pid, {}).items()},
                    _SETTINGS_KEY: settings,
                    **{f"{_TUNER_PREFIX}{k}": v for k, v in (metadata["tuner"] or {}).items()},
                }
        # DCP drops optimizer-global top-level keys. Replicate the small tuner state under
        # every parameter so each pipeline stage can restore it.
        return {"state": state, "param_groups": original["param_groups"]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore packed DCP state, or a native prejac Mechanic checkpoint."""
        if "_mechanic" in state_dict:
            super().load_state_dict(state_dict)
            self._sync_checkpoint_state()
            return
        wrapper_state, base_state = {}, {}
        metadata = None
        for pid, packed in state_dict["state"].items():
            if metadata is None:
                settings = packed[_SETTINGS_KEY].tolist()
                tuner = {
                    k.removeprefix(_TUNER_PREFIX): v
                    for k, v in packed.items()
                    if k.startswith(_TUNER_PREFIX)
                }
                metadata = {
                    "s_init": settings[0],
                    "s_decay": settings[1],
                    "eps": settings[2],
                    "store_delta": bool(settings[3]),
                    "step": int(settings[4]),
                    "betas": tuple(settings[5:]),
                    "tuner": tuner or None,
                }
            wrapper = {
                k: v
                for k, v in packed.items()
                if k != _SETTINGS_KEY
                and not k.startswith(_BASE_PREFIX)
                and not k.startswith(_TUNER_PREFIX)
            }
            base = {
                k.removeprefix(_BASE_PREFIX): v
                for k, v in packed.items()
                if k.startswith(_BASE_PREFIX)
            }
            if wrapper:
                wrapper_state[pid] = wrapper
            if base:
                base_state[pid] = base
        super().load_state_dict(
            {
                "state": wrapper_state,
                "param_groups": state_dict["param_groups"],
                "_mechanic": metadata,
                "_mechanic_base_optimizer": {
                    "state": base_state,
                    "param_groups": state_dict["param_groups"],
                },
            }
        )
        self._sync_checkpoint_state()


class MechanicAdamW(_CheckpointableMechanicOptimizer, PrejacMechanicAdamW):
    """Prejac Mechanic AdamW with state compatible with distributed checkpointing."""


class MechanicMuon(_CheckpointableMechanicOptimizer, PrejacMechanicMuon):
    """Prejac Mechanic Muon with state compatible with distributed checkpointing."""


@dataclass
class _MechanicConfig:
    s_init: float = 1e-8
    """Initial learned scale."""

    s_decay: float = 0.01
    """Tuner regularization, independent of the base optimizer's weight decay."""

    mechanic_betas: tuple[float, ...] = (0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999)
    """Decay coefficients for the scalar tuners, independent of Adam's moments."""

    mechanic_eps: float = 1e-8
    """Numerical stability constant for the scalar tuners."""

    store_delta: bool = True
    """Store cumulative updates; disabling this saves memory at the cost of precision."""


@OptimConfig.register("mechanic_adamw")
@dataclass
class MechanicAdamWConfig(_MechanicConfig, OptimConfig[MechanicAdamW]):
    """Build :class:`MechanicAdamW`, which learns a global scale for AdamW updates.

    External schedulers control the base learning rates. No loss reporting or train/eval
    parameter swapping is required. Hyperball projection requires full local matrices.
    """

    lr: float = 1.0
    """Base learning rate before Mechanic's learned scaling."""

    betas: tuple[float, float] = (0.9, 0.999)
    """Adam first- and second-moment coefficients."""

    eps: float = 1e-8
    """Numerical stability constant for Adam."""

    weight_decay: float = 1e-2
    """Base optimizer weight-decay coefficient."""

    weight_decay_mode: WeightDecayMode = "adamw"
    """Select AdamW, AdamC, Hyperball, or no decay."""

    dtype: DType | None = None
    """Optional precision for Adam's moment buffers."""

    @classmethod
    def optimizer(cls) -> type[MechanicAdamW]:
        """Get the optimizer class associated with this config."""
        return MechanicAdamW


@OptimConfig.register("mechanic_muon")
@dataclass
class MechanicMuonConfig(_MechanicConfig, MuonConfig):
    """Build :class:`MechanicMuon`, sharing one tuner across Muon and AdamW groups.

    Inherits Muon's parameter routing, auxiliary learning rates, decay overrides, and
    distributed mesh configuration. External schedulers control the base learning rates.
    Hyperball projection requires full local matrices.
    """

    lr: float = 1.0
    """Base learning rate before shape adjustment and Mechanic's learned scaling."""

    @classmethod
    def optimizer(cls) -> type[MechanicMuon]:
        """Get the optimizer class associated with this config."""
        return MechanicMuon
