import pytest
import torch

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.nn.hyper_connection import fusion
from lobotomy.modeling.testing import requires_npu

pytestmark = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")


@requires_npu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width", [128, 768, 896, 1024, 2048])
def test_scalar_read_matches_torch(monkeypatch, dtype, width):
    from lobotomy.modeling.kernels import ascend_hyper_mix

    torch.manual_seed(0)
    x = torch.randn(3, 29, 4, width, device="npu", dtype=dtype, requires_grad=True)
    gate = torch.randn(3, 29, 4, 1, device="npu", requires_grad=True)
    grad = torch.randn(width, 3, 29, device="npu").movedim(0, -1)
    kernel = ascend_hyper_mix.scalar_read
    calls = []

    def record(values, gate):
        calls.append(True)
        return kernel(values, gate)

    monkeypatch.setattr(ascend_hyper_mix, "scalar_read", record)
    with torch.autocast("npu", dtype=torch.bfloat16):
        actual = fusion.read_streams(x, gate, streams=4, reduction="sum", kernel_backend="auto")
        expected = (x * gate).sum(-2)
    assert calls == [True]
    dx, dg = torch.autograd.grad(actual, (x, gate), grad)
    dx_ref, dg_ref = torch.autograd.grad(expected, (x, gate), grad)

    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(dx, dx_ref, atol=0, rtol=0)
    torch.testing.assert_close(dg, dg_ref, atol=5e-5, rtol=1e-5)


@requires_npu
@pytest.mark.parametrize("fallback", ["backend", "dtype", "layout", "shape", "triton"])
def test_scalar_read_falls_back(monkeypatch, fallback):
    from lobotomy.modeling.kernels import ascend_hyper_mix

    def unexpected(*args):
        pytest.fail("The Ascend kernel should not run")

    monkeypatch.setattr(ascend_hyper_mix, "scalar_read", unexpected)
    width = 129 if fallback == "shape" else 128
    x = torch.randn(33, 4, width, device="npu", dtype=torch.bfloat16)
    gate_dtype = torch.bfloat16 if fallback == "dtype" else torch.float32
    gate = torch.randn(33, 4, 1, device="npu", dtype=gate_dtype)
    if fallback == "layout":
        x = x.transpose(0, 1).contiguous().transpose(0, 1)
    if fallback == "triton":
        monkeypatch.setattr(fusion, "has_npu_triton", lambda: False)
    backend = "torch" if fallback == "backend" else "auto"
    actual = fusion.read_streams(x, gate, streams=4, reduction="mean", kernel_backend=backend)
    torch.testing.assert_close(actual, (x * gate).sum(-2) / 4, atol=0, rtol=0)


@requires_npu
def test_scalar_read_higher_order_gradients():
    x = torch.randn(81, 4, 128, device="npu", requires_grad=True)
    gate = torch.randn(81, 4, 1, device="npu", requires_grad=True)
    actual = fusion.read_streams(x, gate, streams=4, reduction="sum", kernel_backend="auto")
    dx, dg = torch.autograd.grad(actual.sum(), (x, gate), create_graph=True)
    dx2, dg2 = torch.autograd.grad(dx.sum() + dg.sum(), (x, gate))
    torch.testing.assert_close(dx2, torch.ones_like(x))
    torch.testing.assert_close(dg2, torch.full_like(gate, x.shape[-1]))
