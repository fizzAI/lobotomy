"""Whether Triton can run the hand-written Ascend kernels in this process.

A device that expects these kernels but cannot run them takes the native torch path,
which is several times slower. That fallback is legitimate (a missing ``triton-ascend``,
or a Triton built only for another device), so the dispatch sites do not fail; they ask
:func:`npu_triton_ready` instead of :func:`has_npu_triton` so the fallback is logged once
per kernel rather than happening silently.
"""

import logging
from functools import cache

import torch

from lobotomy.runtime.logging import log_once

log = logging.getLogger(__name__)

__all__ = ["has_npu_triton", "npu_triton_ready"]


@torch.compiler.assume_constant_result
def has_npu_triton() -> bool:
    """Whether Triton can select an Ascend target in this process."""
    return _probe_npu_triton()


@torch.compiler.assume_constant_result
def npu_triton_ready(kernel: str) -> bool:
    """Whether ``kernel`` can launch under Triton here, logging once when it cannot.

    ``kernel`` names the fused path in the log message, e.g. ``"the fused RMS norm"``.
    Dispatch sites fall back to the native torch path when this is ``False``; they call
    this rather than :func:`has_npu_triton` so that an install that lost its Ascend Triton
    backend shows up in the logs once per kernel instead of only as a slower step time.
    """
    if _probe_npu_triton():
        return True
    log_once(
        log,
        "Triton has no Ascend NPU backend in this process, so %s falls back to the "
        "native torch path",
        kernel,
        level=logging.WARNING,
    )
    return False


@cache
def _probe_npu_triton() -> bool:
    try:
        from triton.runtime import driver

        return driver.active.get_current_target().backend == "npu"
    except (ImportError, AttributeError, OSError, RuntimeError):
        # PyPI Triton can import on a host where it has no active driver, or only a
        # driver for another device. Ascend's driver also needs a working CANN install.
        return False
