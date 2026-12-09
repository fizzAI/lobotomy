"""Device selection and process-wide device operations.

Device-specific behaviour lives in :mod:`lobotomy.runtime.accelerator`. This module is the
entry point the rest of the workspace imports: which device to use, and the handful of
operations that act on the process rather than on one tensor.
"""

import gc

import torch
import torch.distributed as dist

from .accelerator import resolve


def get_default_device() -> torch.device:
    """
    Get the default device.

    In a distributed run the backend decides, because the process group can only exchange
    tensors of the type it was built for. Otherwise the best available accelerator wins,
    falling back to the CPU.
    """

    from .distributed import dist_backend_device_type, is_distributed

    if is_distributed():
        device_type = dist_backend_device_type(dist.get_backend())
        if device_type is None:
            raise NotImplementedError(dist.get_backend())
        return torch.device(device_type)
    return resolve().default_device()


def has_compute_capability(major: int, minor: int) -> bool:
    """Whether the default device is at least as new as the given architecture version."""
    return resolve().has_compute_capability(major, minor)


def release_memory():
    """
    Run garbage collection, including emptying the accelerator's memory cache.

    The garbage collection runs first so that unreachable tensors stop holding device
    blocks before the cache is emptied; otherwise those blocks stay reserved.
    """
    gc.collect()
    resolve().empty_cache()


def synchronize():
    """Block until the work queued on the default accelerator has finished."""
    resolve().synchronize()


def sync_debug_mode(debug_mode: int | str):
    """
    A context manager for temporarily setting the device's sync debug mode.

    Only devices that can detect unsynchronized access have a mode to set; on the others
    this does nothing.
    """
    return resolve().sync_debug_mode(debug_mode)


def set_sync_debug_mode(debug_mode: int | str) -> None:
    """
    Set the device's sync debug mode until it is set again.

    Only devices that can detect unsynchronized access have a mode to set; on the others
    this does nothing.
    """
    resolve().set_sync_debug_mode(debug_mode)
