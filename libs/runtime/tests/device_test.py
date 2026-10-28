import torch

from lobotomy.runtime.device import cuda_sync_debug_mode, get_default_device


def test_get_default_device_returns_available_device():
    device = get_default_device()
    assert device.type in ("cpu", "cuda", "mps")


def test_cuda_sync_debug_mode_restores_previous_mode():
    if not torch.cuda.is_available():
        before = None
    else:
        before = torch.cuda.get_sync_debug_mode()

    with cuda_sync_debug_mode("warn"):
        pass

    if before is not None:
        assert torch.cuda.get_sync_debug_mode() == before


def test_cuda_sync_debug_mode_restores_mode_on_exception():
    if not torch.cuda.is_available():
        before = None
    else:
        before = torch.cuda.get_sync_debug_mode()

    try:
        with cuda_sync_debug_mode(0):
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    if before is not None:
        assert torch.cuda.get_sync_debug_mode() == before
