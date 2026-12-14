import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

from lobotomy.modeling.kernels._triton import _probe_npu_triton, has_npu_triton
from lobotomy.modeling.nn import layer_norm
from lobotomy.modeling.nn.hyper_connection import connection

_ce_module = importlib.import_module("lobotomy.modeling.nn.functional.cross_entropy_loss")


@pytest.fixture
def triton_driver(monkeypatch):
    _probe_npu_triton.cache_clear()
    active = SimpleNamespace()
    monkeypatch.setitem(
        sys.modules, "triton.runtime", SimpleNamespace(driver=SimpleNamespace(active=active))
    )
    yield active
    _probe_npu_triton.cache_clear()


@pytest.mark.parametrize("backend", ["npu", "cuda", "hip"])
def test_npu_triton_requires_an_active_ascend_target(triton_driver, backend):
    triton_driver.get_current_target = lambda: SimpleNamespace(backend=backend)
    assert has_npu_triton() == (backend == "npu")


def test_npu_triton_declines_when_the_driver_cannot_start(triton_driver):
    def unavailable():
        raise RuntimeError("no active Triton driver")

    triton_driver.get_current_target = unavailable
    assert not has_npu_triton()


def test_npu_triton_probe_is_traceable(triton_driver):
    triton_driver.get_current_target = lambda: SimpleNamespace(backend="npu")

    @torch.compile(backend="eager", fullgraph=True)
    def run(x):
        return x + 1 if has_npu_triton() else x

    x = torch.zeros(4)
    torch.testing.assert_close(run(x), torch.ones_like(x))


def test_npu_loss_and_norms_keep_native_path_with_non_ascend_triton(monkeypatch, triton_driver):
    triton_driver.get_current_target = lambda: SimpleNamespace(backend="cuda")
    accelerated = SimpleNamespace(prefers_fused_ce_loss=True, prefers_fused_rms_norm=True)
    for module in (_ce_module, layer_norm, connection):
        monkeypatch.setattr(module, "resolve", lambda _: accelerated)

    # The imported kernel modules would fail if used with the wrong Triton backend.
    def unexpected_kernel(*args, **kwargs):
        pytest.fail("Triton kernel called without an Ascend driver")

    monkeypatch.setitem(
        sys.modules,
        "lobotomy.modeling.kernels.npu.cross_entropy",
        SimpleNamespace(cross_entropy_sums=unexpected_kernel),
    )
    monkeypatch.setitem(
        sys.modules,
        "lobotomy.modeling.kernels.npu.rms_norm",
        SimpleNamespace(fused_rms_norm=unexpected_kernel),
    )

    x = torch.randn(4, 8)
    labels = torch.arange(4)
    assert not _ce_module.fused_cross_entropy_supported(x.dtype, x.device, labels)
    ce, _ = _ce_module.cross_entropy_loss(x, labels)
    torch.testing.assert_close(ce, torch.nn.functional.cross_entropy(x, labels))
    assert layer_norm.RMSNorm(size=8, bias=False)._fused_forward(x) is None
    assert connection._fused_full_state_rms(x, 8, 1e-5) is None
