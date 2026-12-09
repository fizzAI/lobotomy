import random
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from packaging.version import parse as parse_version

from lobotomy.config import Config

from .accelerator import resolve


def seed_all(seed: int):
    """
    Seed all RNG states.
    """
    if seed < 0 or seed > 2**32 - 1:
        raise ValueError(f"Seed {seed} is invalid. It must be on [0; 2^32 - 1]")
    random.seed(seed)
    # This module manages numpy's *global* RNG on purpose: third-party code in the
    # process draws from it, and a private Generator could not seed or checkpoint it.
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    # torch.manual_seed seeds every device already; this repeats it for the accelerator
    # explicitly so the contract does not depend on that implementation detail.
    resolve().manual_seed_all(seed)


@dataclass
class LibRngState:
    #: The library version that produced ``state``, or ``None`` when the stream has no
    #: version of its own and only the Torch version governs it.
    version: tuple[int, int] | None
    state: Any


@dataclass
class EnvRngStates(Config):
    python: LibRngState
    numpy: LibRngState
    torch: LibRngState
    #: The accelerator's random state, when one was captured. CPU runs have none.
    accelerator: LibRngState | None = None

    def restore(self) -> bool:
        all_restored = True
        if self.python.version == _get_python_version():
            random.setstate(self.python.state)
        else:
            all_restored = False

        if self.numpy.version == _get_numpy_version():
            np.random.set_state(self.numpy.state)  # noqa: NPY002
        else:
            all_restored = False

        if self.torch.version == _get_torch_version():
            torch.set_rng_state(self.torch.state)
        else:
            all_restored = False

        if self.accelerator is not None and not self._restore_accelerator():
            all_restored = False

        return all_restored

    def _restore_accelerator(self) -> bool:
        assert self.accelerator is not None
        device = resolve()
        # A state saved by a different library version restores into a differently shaped
        # generator stream, so it is dropped rather than silently changing results.
        if self.accelerator.version is not None and (
            self.accelerator.version != device.rng_version()
        ):
            return False
        if device.get_rng_state() is None:
            return False
        device.set_rng_state(self.accelerator.state)
        return True

    @classmethod
    def current_state(cls) -> "EnvRngStates":
        python_rng = LibRngState(version=_get_python_version(), state=random.getstate())
        numpy_rng = LibRngState(version=_get_numpy_version(), state=np.random.get_state())  # noqa: NPY002
        torch_rng = LibRngState(version=_get_torch_version(), state=torch.random.get_rng_state())
        accelerator = resolve()
        accelerator_state = accelerator.get_rng_state()
        accelerator_rng = (
            None
            if accelerator_state is None
            else LibRngState(version=accelerator.rng_version(), state=accelerator_state)
        )
        return cls(
            python=python_rng, numpy=numpy_rng, torch=torch_rng, accelerator=accelerator_rng
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], overrides: list[str] | None = None) -> "EnvRngStates":
        # overriding this from the base class since omegaconf doesn't like whatever objects
        # we get for the states, like numpy ndarrays.
        assert overrides is None
        # Checkpoints written before the accelerator layer existed keyed this state "cuda".
        accelerator = data.get("accelerator", data.get("cuda"))
        return cls(
            python=_parse_lib_rng_state(data["python"]),
            numpy=_parse_lib_rng_state(data["numpy"]),
            torch=_parse_lib_rng_state(data["torch"]),
            accelerator=None if accelerator is None else _parse_lib_rng_state(accelerator),
        )


def _parse_lib_rng_state(data: dict[str, Any]) -> LibRngState:
    """Rebuild one entry, restoring the tuple that JSON and YAML turn into a list."""
    version = data.get("version")
    return LibRngState(
        version=None if version is None else (int(version[0]), int(version[1])),
        state=data.get("state"),
    )


def _get_python_version() -> tuple[int, int]:
    return sys.version_info[0:2]


def _get_numpy_version() -> tuple[int, int]:
    version = parse_version(np.version.short_version)
    return (version.major, version.minor)


def _get_torch_version() -> tuple[int, int]:
    version = parse_version(torch.__version__)
    return (version.major, version.minor)
