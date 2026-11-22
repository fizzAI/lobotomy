import pytest
import torch

from lobotomy.runtime.device import cuda_sync_debug_mode, get_default_device


def test_get_default_device_returns_available_device():
    device = get_default_device()
    assert device.type in ("cpu", "cuda", "mps")


@pytest.mark.parametrize(
    "cuda_available, mps_available, expected",
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_get_default_device_prefers_cuda_then_mps_then_cpu(
    monkeypatch, cuda_available, mps_available, expected
):
    """Pin the fallback order, which single-device callers rely on instead of repeating it."""
    monkeypatch.setattr("lobotomy.runtime.distributed.is_distributed", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.mps, "is_available", lambda: mps_available)
    assert get_default_device().type == expected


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
