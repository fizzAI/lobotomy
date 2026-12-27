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
    width = 63 if fallback == "shape" else 128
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


@requires_npu
@pytest.mark.parametrize(
    ("state_dtype", "projection_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize(("width", "streams"), [(384, 4), (896, 3), (448, 4)])
def test_identity_read_matches_torch(monkeypatch, state_dtype, projection_dtype, width, streams):
    from lobotomy.modeling.kernels.npu import hyper_mix

    torch.manual_seed(19)
    x = torch.randn(2, 7, streams * width, device="npu", dtype=state_dtype, requires_grad=True)
    projections = torch.randn(
        2, 7, 2 * streams, device="npu", dtype=projection_dtype, requires_grad=True
    )
    read_base = torch.randn(streams, 1, device="npu", dtype=state_dtype, requires_grad=True)
    write_base = torch.randn_like(read_base, requires_grad=True)
    read_scale = torch.full((1,), 0.3, device="npu", dtype=state_dtype, requires_grad=True)
    write_scale = torch.full((1,), 0.2, device="npu", dtype=state_dtype, requires_grad=True)
    inputs = (x, projections, read_base, write_base, read_scale, write_scale)
    calls = []
    kernel = hyper_mix.identity_read

    def record(*args):
        calls.append(True)
        return kernel(*args)

    monkeypatch.setattr(hyper_mix, "identity_read", record)
    actual = hyper_mix.identity_read(*inputs)
    assert calls == [True]

    read_proj, write_proj = projections.split(streams, dim=-1)
    gate = (read_proj.unflatten(-1, (streams, 1)) * read_scale + read_base).sigmoid()
    write = 2 * (write_proj.unflatten(-1, (streams, 1)) * write_scale + write_base).sigmoid()
    expected = ((x.unflatten(-1, (streams, width)) * gate).sum(-2), write)

    grad = tuple(torch.randn_like(t) for t in actual)
    actual_grads = torch.autograd.grad(actual, inputs, grad, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    low_precision = torch.bfloat16 in (state_dtype, projection_dtype)
    os_tol = 4e-2 if low_precision else 2e-5
    for got, want in zip(actual + actual_grads, expected + expected_grads, strict=False):
        torch.testing.assert_close(got, want, atol=os_tol, rtol=8e-2 if low_precision else 2e-5)


@requires_npu
def test_identity_read_higher_order_gradients():
    from lobotomy.modeling.kernels.npu.hyper_mix import identity_read

    torch.manual_seed(20)
    x = torch.randn(2, 5, 4 * 128, device="npu", dtype=torch.float32, requires_grad=True)
    projections = torch.randn(2, 5, 8, device="npu", dtype=torch.float32, requires_grad=True)
    read_base = torch.randn(4, 1, device="npu", dtype=torch.float32, requires_grad=True)
    write_base = torch.randn_like(read_base, requires_grad=True)
    read_scale = torch.full((1,), 0.3, device="npu", dtype=torch.float32, requires_grad=True)
    write_scale = torch.full((1,), 0.2, device="npu", dtype=torch.float32, requires_grad=True)
    inputs = (x, projections, read_base, write_base, read_scale, write_scale)

    actual = identity_read(*inputs)
    loss = actual[0].square().sum() + actual[1].square().sum()
    first = torch.autograd.grad(loss, inputs, create_graph=True)
    second = torch.autograd.grad(sum(t.sum() for t in first), inputs)

    read_proj, write_proj = projections.split(4, dim=-1)
    gate = (read_proj.unflatten(-1, (4, 1)) * read_scale + read_base).sigmoid()
    write = 2 * (write_proj.unflatten(-1, (4, 1)) * write_scale + write_base).sigmoid()
    expected = ((x.unflatten(-1, (4, 128)) * gate).sum(-2), write)
    expected_loss = expected[0].square().sum() + expected[1].square().sum()
    expected_first = torch.autograd.grad(expected_loss, inputs, create_graph=True)
    expected_second = torch.autograd.grad(sum(t.sum() for t in expected_first), inputs)

    for got, want in zip(second, expected_second, strict=True):
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@requires_npu
@pytest.mark.parametrize(
    ("dtype", "autocast"),
    [(torch.bfloat16, False), (torch.float32, False), (torch.float32, True)],
)
@pytest.mark.parametrize("width", [192, 448, 1024])
def test_identity_hyperconnection_uses_fused_read(monkeypatch, dtype, autocast, width):
    import contextlib

    from lobotomy.modeling.kernels.npu import hyper_mix
    from lobotomy.modeling.nn.hyper_connection import (
        HyperConnection,
        HyperConnectionConfig,
        fusion,
    )

    torch.manual_seed(21)
    config = HyperConnectionConfig.preset("identity_hc")
    module = HyperConnection(width, config, index=0, init_device="npu", dtype=dtype)
    with torch.no_grad():
        module.read_gate.base.normal_(std=0.2)
        module.write_gate.base.normal_(std=0.2)
        module.read_gate.scale.fill_(0.2)
        module.write_gate.scale.fill_(0.2)
    reference = HyperConnection(width, config, index=0, init_device="npu", dtype=dtype)
    reference.load_state_dict(module.state_dict())
    residual = torch.randn(2, 9, 4 * width, device="npu", dtype=dtype, requires_grad=True)
    output = torch.randn(2, 9, width, device="npu", dtype=dtype, requires_grad=True)
    ref_residual = residual.detach().clone().requires_grad_()
    ref_output = output.detach().clone().requires_grad_()
    params = list(module.parameters())
    ref_params = list(reference.parameters())
    context = torch.autocast("npu", dtype=torch.bfloat16) if autocast else contextlib.nullcontext()

    calls = []
    kernel = hyper_mix.identity_read

    def record(*args):
        calls.append(True)
        return kernel(*args)

    monkeypatch.setattr(hyper_mix, "identity_read", record)
    with context:
        mixed, handle = module.read(residual)
        updated = module.update(residual, output, handle)
        grad_mixed, grad_updated = torch.randn_like(mixed), torch.randn_like(updated)
        actual = torch.autograd.grad(
            (mixed, updated),
            (residual, output, *params),
            (grad_mixed, grad_updated),
            allow_unused=True,
        )
    assert calls == [True]
    assert handle.residual is None

    with monkeypatch.context() as patch:
        patch.setattr(fusion, "run_identity_read", lambda *args, **kwargs: None)
        with context:
            ref_mixed, ref_handle = reference.read(ref_residual)
            ref_updated = reference.update(ref_residual, ref_output, ref_handle)
            expected = torch.autograd.grad(
                (ref_mixed, ref_updated),
                (ref_residual, ref_output, *ref_params),
                (grad_mixed, grad_updated),
                allow_unused=True,
            )
    tolerance = 8e-2 if dtype == torch.bfloat16 else (4e-2 if autocast else 1e-4)
    names = [
        "mixed",
        "updated",
        "grad_residual",
        "grad_output",
        *(name for name, _ in module.named_parameters()),
    ]
    for name, got, want in zip(
        names,
        (mixed, updated, *actual),
        (ref_mixed, ref_updated, *expected),
        strict=True,
    ):
        if got is None or want is None:
            assert got is None
            assert want is None
            continue
        if name.endswith("projection.weight") and dtype == torch.bfloat16:
            error = (got.float() - want.float()).square().mean().sqrt()
            scale = want.float().square().mean().sqrt()
            assert error <= 0.05 * scale
            continue
        torch.testing.assert_close(got, want, atol=tolerance, rtol=tolerance)


@requires_npu
@pytest.mark.parametrize("width", [72, 192, 448])
def test_generic_training_widths_use_kernels(monkeypatch, width):
    from lobotomy.modeling.kernels.npu import hyper_mix

    torch.manual_seed(22)
    values = torch.randn(2, 19, 4, width, device="npu", dtype=torch.bfloat16)
    gate = torch.randn(2, 19, 4, 1, device="npu", dtype=torch.bfloat16)
    calls = []
    scalar = hyper_mix.scalar_read
    update = hyper_mix.stream_update

    def record_scalar(*args):
        calls.append("read")
        return scalar(*args)

    def record_update(*args):
        calls.append("update")
        return update(*args)

    monkeypatch.setattr(hyper_mix, "scalar_read", record_scalar)
    monkeypatch.setattr(hyper_mix, "stream_update", record_update)
    mixed = fusion.read_streams(values, gate, streams=4, reduction="sum", kernel_backend="auto")
    expected = (values * gate).sum(-2)
    torch.testing.assert_close(mixed, expected, atol=2e-2, rtol=2e-2)

    state = torch.randn(2, 19, 4 * width, device="npu", dtype=torch.bfloat16)
    output = torch.randn(2, 19, width, device="npu", dtype=torch.bfloat16)
    updated = fusion.update_streams(state, output, gate, None, streams=4, kernel_backend="auto")
    expected_updated = (
        state.unflatten(-1, (4, width)) + (gate * output.unsqueeze(-2)).to(state.dtype)
    ).flatten(-2)
    torch.testing.assert_close(updated, expected_updated, atol=0, rtol=0)
    assert calls == ["read", "update"]
