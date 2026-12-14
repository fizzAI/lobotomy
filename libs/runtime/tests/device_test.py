import pytest
import torch

from lobotomy.runtime.accelerator import registered, resolve
from lobotomy.runtime.device import get_default_device, release_memory, sync_debug_mode


def test_get_default_device_matches_the_resolved_accelerator():
    assert get_default_device() == resolve().default_device()


def test_get_default_device_returns_a_usable_device():
    assert get_default_device().type in registered()


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("nccl", "cuda"), ("gloo", "cpu"), ("cuda:nccl,cpu:gloo", "cuda")],
)
def test_get_default_device_follows_the_distributed_backend(monkeypatch, backend, expected):
    """A process group can only exchange the tensor type it was built for."""
    monkeypatch.setattr("lobotomy.runtime.distributed.is_distributed", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda *args, **kwargs: backend)

    assert get_default_device().type == expected


def test_get_default_device_rejects_an_unknown_backend(monkeypatch):
    monkeypatch.setattr("lobotomy.runtime.distributed.is_distributed", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda *args, **kwargs: "mystery")

    with pytest.raises(NotImplementedError):
        get_default_device()


def test_release_memory_collects_garbage_and_empties_the_cache(monkeypatch):
    emptied: list[bool] = []
    monkeypatch.setattr(
        "lobotomy.runtime.accelerator.Accelerator.empty_cache",
        lambda self: emptied.append(True),
    )

    release_memory()

    assert emptied == [True]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_sync_debug_mode_restores_the_previous_mode():
    before = torch.cuda.get_sync_debug_mode()

    with sync_debug_mode("warn"):
        pass

    assert torch.cuda.get_sync_debug_mode() == before


def test_sync_debug_mode_restores_the_previous_mode_on_exception():
    before = get_sync_debug_mode_or_none()

    with pytest.raises(RuntimeError), sync_debug_mode(0):
        raise RuntimeError("boom")

    if before is not None:
        assert torch.cuda.get_sync_debug_mode() == before


def get_sync_debug_mode_or_none():
    return torch.cuda.get_sync_debug_mode() if torch.cuda.is_available() else None
