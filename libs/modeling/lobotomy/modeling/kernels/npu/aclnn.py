"""Load and expose the optional C++/ACLNN extension.

The native extension is built on an Ascend host with ``python tools/build_aclnn.py`` and
placed under ``build/aclnn`` in a development checkout. Set ``LOBOTOMY_ACLNN_LIBRARY``
to load a different build.
"""

from __future__ import annotations

import importlib.util
import os
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

    import torch

__all__ = [
    "aclnn_add_f32",
    "aclnn_extension_path",
    "has_aclnn_extension",
    "load_aclnn_extension",
]

_EXTENSION_NAME = "_lobotomy_aclnn"
_EXTENSION_FILENAME = f"{_EXTENSION_NAME}.so"


def _repository_root() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "libs").is_dir():
            return parent
    return None


def aclnn_extension_path() -> Path | None:
    """Return the built extension path, or ``None`` when it has not been built."""
    candidates: list[Path] = []
    override = os.environ.get("LOBOTOMY_ACLNN_LIBRARY")
    if override:
        candidates.append(Path(override).expanduser())
    root = _repository_root()
    if root is not None:
        candidates.append(root / "build" / "aclnn" / _EXTENSION_FILENAME)
    candidates.append(Path(__file__).resolve().with_name(_EXTENSION_FILENAME))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def has_aclnn_extension() -> bool:
    """Whether a compiled ACLNN extension is available on this host."""
    return aclnn_extension_path() is not None


@cache
def load_aclnn_extension() -> ModuleType:
    """Import the compiled extension, raising with build instructions if it is absent."""
    path = aclnn_extension_path()
    if path is None:
        raise ImportError(
            "The ACLNN extension is not built. Run `python tools/build_aclnn.py` on an "
            "Ascend host with CANN and torch-npu installed."
        )
    spec = importlib.util.spec_from_file_location(_EXTENSION_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load ACLNN extension from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aclnn_add_f32(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Example ACLNN kernel call used to validate the build and launch infrastructure."""
    return load_aclnn_extension().add_f32(self, other)
