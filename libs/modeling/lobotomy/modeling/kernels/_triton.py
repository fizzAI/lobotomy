from functools import cache

import torch


@torch.compiler.assume_constant_result
def has_npu_triton() -> bool:
    """Whether Triton can select an Ascend target in this process."""
    return _probe_npu_triton()


@cache
def _probe_npu_triton() -> bool:
    try:
        from triton.runtime import driver

        return driver.active.get_current_target().backend == "npu"
    except (ImportError, AttributeError, OSError, RuntimeError):
        # PyPI Triton can import on a host where it has no active driver, or only a
        # driver for another device. Ascend's driver also needs a working CANN install.
        return False
