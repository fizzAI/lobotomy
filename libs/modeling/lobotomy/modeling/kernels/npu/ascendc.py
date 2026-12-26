"""Load and expose the optional Ascend C kernel library.

Ascend C sources live under ``libs/modeling/csrc/ascendc`` and are compiled on the host
with ``python tools/build_ascendc.py``. Set ``LOBOTOMY_ASCENDC_LIBRARY`` to load a
different build.
"""

from __future__ import annotations

import ctypes
import os
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from lobotomy.runtime.accelerator import resolve

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "ascendc_add_f32",
    "ascendc_library_path",
    "has_ascendc_kernels",
    "load_ascendc_kernels",
]

_LIBRARY_FILENAME = "_lobotomy_ascendc.so"


def _repository_root() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "libs").is_dir():
            return parent
    return None


def ascendc_library_path() -> Path | None:
    """Return the built Ascend C library path, or ``None`` when it is absent."""
    candidates: list[Path] = []
    override = os.environ.get("LOBOTOMY_ASCENDC_LIBRARY")
    if override:
        candidates.append(Path(override).expanduser())
    root = _repository_root()
    if root is not None:
        candidates.append(root / "build" / "ascendc" / _LIBRARY_FILENAME)
    candidates.append(Path(__file__).resolve().with_name(_LIBRARY_FILENAME))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def has_ascendc_kernels() -> bool:
    """Whether the compiled Ascend C kernel library is available."""
    return ascendc_library_path() is not None


@cache
def load_ascendc_kernels() -> ctypes.CDLL:
    """Load the Ascend C kernel shared library, raising with build instructions if absent."""
    path = ascendc_library_path()
    if path is None:
        raise ImportError(
            "The Ascend C kernel library is not built. Run `python tools/build_ascendc.py` "
            "on an Ascend host with CANN installed."
        )
    return ctypes.CDLL(str(path))


@cache
def _add_launcher() -> Callable[..., None]:
    library = load_ascendc_kernels()
    function = library.launch_ascendc_add
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


def ascendc_add_f32(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Example Ascend C kernel call used to validate the build and launch path."""
    if self.device.type != "npu" or other.device.type != "npu":
        raise ValueError("ascendc_add_f32 expects NPU tensors")
    if self.device != other.device:
        raise ValueError("ascendc_add_f32 expects tensors on the same NPU")
    if self.dtype != torch.float32 or other.dtype != torch.float32:
        raise ValueError("ascendc_add_f32 expects float32 tensors")
    if self.shape != other.shape:
        raise ValueError("ascendc_add_f32 expects tensors with the same shape")
    if not self.is_contiguous() or not other.is_contiguous():
        raise ValueError("ascendc_add_f32 expects contiguous tensors")
    out = torch.empty_like(self)
    stream = int(resolve("npu").module.current_stream(self.device).npu_stream)
    _add_launcher()(
        self.data_ptr(),
        other.data_ptr(),
        out.data_ptr(),
        self.numel(),
        1,
        ctypes.c_void_p(stream),
    )
    return out
