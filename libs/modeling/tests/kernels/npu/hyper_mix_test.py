import pytest
import torch

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.nn.hyper_connection import fusion
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.accelerator import resolve

pytestmark = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")
_DTYPES = [
    (torch.float32, torch.float32),
    (torch.bfloat16, torch.float32),
    (torch.bfloat16, torch.bfloat16),
]


@requires_npu
@pytest.mark.parametrize(("dtype", "gate_dtype"), _DTYPES)
@pytest.mark.parametrize("width", [128, 768, 896, 1024, 2048])
def test_scalar_read_matches_torch(monkeypatch, dtype, gate_dtype, width):
    from lobotomy.modeling.kernels.npu import hyper_mix

    torch.manual_seed(0)
    x = torch.randn(3, 29, 4, width, device="npu", dtype=dtype, requires_grad=True)
    gate = torch.randn(3, 29, 4, 1, device="npu", dtype=gate_dtype, requires_grad=True)
    grad = torch.randn(width, 3, 29, device="npu", dtype=gate_dtype).movedim(0, -1)
    kernel = hyper_mix.scalar_read
    calls = []

    def record(values, gate):
        calls.append(True)
        return kernel(values, gate)

    monkeypatch.setattr(hyper_mix, "scalar_read", record)
    with torch.autocast("npu", dtype=torch.bfloat16, enabled=gate_dtype == torch.float32):
        actual = fusion.read_streams(x, gate, streams=4, reduction="sum", kernel_backend="auto")
        expected = (x * gate).sum(-2)
    assert calls == [True]
    dx, dg = torch.autograd.grad(actual, (x, gate), grad)
    dx_ref, dg_ref = torch.autograd.grad(expected, (x, gate), grad)

    dgate_rtol = 8e-3 if gate_dtype == torch.bfloat16 else 1e-5
    output_rtol = 8e-3 if gate_dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=output_rtol)
    torch.testing.assert_close(dx, dx_ref, atol=0, rtol=0)
    torch.testing.assert_close(dg, dg_ref, atol=5e-5, rtol=dgate_rtol)


@requires_npu
@pytest.mark.parametrize("fallback", ["backend", "dtype", "layout", "shape", "triton", "autocast"])
def test_scalar_read_falls_back(monkeypatch, fallback):
    from lobotomy.modeling.kernels.npu import hyper_mix

    def unexpected(*args):
        pytest.fail("The Ascend kernel should not run")

    monkeypatch.setattr(hyper_mix, "scalar_read", unexpected)
    width = 129 if fallback == "shape" else 128
    dtype = torch.float32 if fallback == "dtype" else torch.bfloat16
    x = torch.randn(33, 4, width, device="npu", dtype=dtype)
    gate_dtype = torch.bfloat16 if fallback in ("dtype", "autocast") else torch.float32
    gate = torch.randn(33, 4, 1, device="npu", dtype=gate_dtype)
    if fallback == "layout":
        x = x.transpose(0, 1).contiguous().transpose(0, 1)
    if fallback == "triton":
        monkeypatch.setattr(fusion, "npu_triton_ready", lambda _kernel: False)
    backend = "torch" if fallback == "backend" else "auto"
    with torch.autocast("npu", dtype=torch.bfloat16, enabled=fallback == "autocast"):
        actual = fusion.read_streams(x, gate, streams=4, reduction="mean", kernel_backend=backend)
        expected = (x * gate).sum(-2) / 4
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_npu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scalar_read_higher_order_gradients(dtype):
    x = torch.randn(81, 4, 128, device="npu", dtype=dtype, requires_grad=True)
    gate = torch.randn(81, 4, 1, device="npu", dtype=dtype, requires_grad=True)
    actual = fusion.read_streams(x, gate, streams=4, reduction="sum", kernel_backend="auto")
    dx, dg = torch.autograd.grad(actual.sum(), (x, gate), create_graph=True)
    dx2, dg2 = torch.autograd.grad(dx.sum() + dg.sum(), (x, gate))
    torch.testing.assert_close(dx2, torch.ones_like(x))
    torch.testing.assert_close(dg2, torch.full_like(gate, x.shape[-1]))


@requires_npu
@pytest.mark.parametrize(("residual_dtype", "gate_dtype"), _DTYPES)
@pytest.mark.parametrize("width", [128, 768, 1024, 2048])
def test_stream_update_matches_torch(monkeypatch, residual_dtype, gate_dtype, width):
    from lobotomy.modeling.kernels.npu import hyper_mix

    torch.manual_seed(16)
    x = torch.randn(3, 27, 4 * width, device="npu", dtype=residual_dtype, requires_grad=True)
    output = torch.randn(3, 27, width, device="npu", dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(3, 27, 4, 1, device="npu", dtype=gate_dtype, requires_grad=True)
    grad = torch.randn(4 * width, 3, 27, device="npu", dtype=residual_dtype).movedim(0, -1)
    kernel = hyper_mix.stream_update
    calls = []

    def record(*args):
        calls.append(True)
        return kernel(*args)

    monkeypatch.setattr(hyper_mix, "stream_update", record)
    with torch.autocast("npu", dtype=torch.bfloat16):
        actual = fusion.update_streams(x, output, gate, None, streams=4, kernel_backend="auto")
        expected = fusion.update_streams(x, output, gate, None, streams=4, kernel_backend="torch")
    assert calls == [True]
    inputs = (x, output, gate)
    dx, dv, dg = torch.autograd.grad(actual, inputs, grad)
    dx_ref, dv_ref, dg_ref = torch.autograd.grad(expected, inputs, grad)

    # In particular, the BF16 path must round the product before adding it to the state.
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(dx, dx_ref, atol=0, rtol=0)
    torch.testing.assert_close(dv, dv_ref, atol=1e-5, rtol=8e-3)
    dgate_rtol = 8e-3 if gate_dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(dg, dg_ref, atol=5e-5, rtol=dgate_rtol)


@requires_npu
def test_compiled_stream_update_matches_dvm():
    torch.manual_seed(42)
    x = torch.randn(3, 27, 4096, device="npu", dtype=torch.bfloat16, requires_grad=True)
    output = torch.randn(3, 27, 1024, device=x.device, dtype=x.dtype, requires_grad=True)
    gate = torch.randn(3, 27, 4, 1, device=x.device, dtype=x.dtype, requires_grad=True)
    grad = torch.randn(27, 3, 4096, device=x.device, dtype=x.dtype).transpose(0, 1)
    inputs = (x, output, gate)
    resolve(x.device).configure_compile()

    def run(backend):
        def update(x, output, gate):
            return fusion.update_streams(x, output, gate, None, streams=4, kernel_backend=backend)

        result = torch.compile(update, fullgraph=True)(*inputs)
        return result, *torch.autograd.grad(result, inputs, grad)

    torch.testing.assert_close(run("auto"), run("torch"), atol=0, rtol=0)


@requires_npu
@pytest.mark.parametrize("fallback", ["broadcast", "layout", "matrix"])
def test_stream_update_falls_back(monkeypatch, fallback):
    from lobotomy.modeling.kernels.npu import hyper_mix

    def unexpected(*args):
        pytest.fail("The Ascend kernel should not run")

    monkeypatch.setattr(hyper_mix, "stream_update", unexpected)
    x = torch.randn(2, 19, 512, device="npu")
    output = torch.randn(2, 19, 128, device="npu")
    gate = torch.randn(2, 19, 4, 1, device="npu")
    matrix = torch.randn(4, 4, device="npu") if fallback == "matrix" else None
    if fallback == "broadcast":
        output = output[0]
    if fallback == "layout":
        output = output.transpose(0, 1).contiguous().transpose(0, 1)
    actual = fusion.update_streams(x, output, gate, matrix, streams=4, kernel_backend="auto")
    expected = fusion.update_streams(x, output, gate, matrix, streams=4, kernel_backend="torch")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_npu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stream_update_higher_order_gradients(dtype):
    x = torch.randn(81, 512, device="npu", dtype=dtype, requires_grad=True)
    output = torch.randn(81, 128, device="npu", dtype=dtype, requires_grad=True)
    gate = torch.randn(81, 4, 1, device="npu", dtype=dtype, requires_grad=True)
    actual = fusion.update_streams(x, output, gate, None, streams=4, kernel_backend="auto")
    dv, dg = torch.autograd.grad(actual.sum(), (output, gate), create_graph=True)
    dv2, dg2 = torch.autograd.grad(dv.sum() + dg.sum(), (output, gate))
    torch.testing.assert_close(dv2, torch.full_like(output, 4))
    torch.testing.assert_close(dg2, torch.full_like(gate, output.shape[-1]))
