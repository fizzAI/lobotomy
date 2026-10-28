import gc
from contextlib import contextmanager
from typing import Dict, Optional, Union, cast

import torch
import torch.distributed as dist


def get_default_device() -> torch.device:
    """
    Get the default device.
    """

    from .distributed import (
        backend_supports_cpu,
        backend_supports_cuda,
        is_distributed,
    )

    if is_distributed():
        backend = dist.get_backend()
        if backend_supports_cuda(backend):
            return torch.device("cuda")
        elif backend_supports_cpu(backend):
            return torch.device("cpu")
        else:
            raise NotImplementedError(backend)
    elif torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def has_compute_capability(major: int, minor: int) -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (
        major,
        minor,
    )


def gc_cuda():
    """
    Run garbage collection, including emptying the CUDA cache.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def cuda_sync_debug_mode(debug_mode: Union[int, str]):
    """
    A context manager for temporarily setting the CUDA sync debug mode.
    """
    current_mode: Optional[int] = None

    try:
        if torch.cuda.is_available():
            current_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode(debug_mode)
        yield
    finally:
        if current_mode is not None:
            torch.cuda.set_sync_debug_mode(current_mode)


_CUDA_STREAMS: Dict[str, torch.cuda.Stream] = {}


def get_or_init_stream(id: str, priority: int = 0) -> torch.cuda.Stream:
    # NOTE: pri_idx = std::clamp(-priority, 0, max_stream_priorities - 1)
    # pytorch/c10/cuda/CUDAStream.cpp
    # it turns out priority>=0 is the same as default priority=0
    global _CUDA_STREAMS
    if id in _CUDA_STREAMS:
        return _CUDA_STREAMS[id]
    else:
        stream = cast(torch.cuda.Stream, torch.cuda.Stream(priority=priority))
        _CUDA_STREAMS[id] = stream
        return stream
