"""Build/load test for the optional Ascend C kernel infrastructure."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lobotomy.modeling.kernels.npu import ascendc
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.accelerator import resolve

ROOT = Path(__file__).resolve().parents[5]


def _ensure_kernels() -> None:
    if ascendc.has_ascendc_kernels():
        return
    build_script = ROOT / "tools" / "build_ascendc.py"
    result = subprocess.run(
        [sys.executable, str(build_script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(
            f"Ascend C kernel build failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )


@requires_npu
def test_ascendc_kernel_adds_tensors():
    _ensure_kernels()
    torch.manual_seed(0)
    self = torch.randn(32, 32, device="npu", dtype=torch.float32)
    other = torch.randn(32, 32, device="npu", dtype=torch.float32)
    output = ascendc.ascendc_add_f32(self, other)
    resolve("npu").synchronize()
    assert output.device == self.device
    torch.testing.assert_close(output, self + other, atol=1e-5, rtol=1e-5)


@requires_npu
def test_ascendc_kernel_validates_inputs():
    _ensure_kernels()
    self = torch.randn(8, 8, device="npu", dtype=torch.float32)
    with pytest.raises(ValueError, match="same shape"):
        ascendc.ascendc_add_f32(self, torch.randn(4, 4, device="npu", dtype=torch.float32))
    with pytest.raises(ValueError, match="float32"):
        ascendc.ascendc_add_f32(self, self.to(torch.float16))


@requires_npu
def test_ascendc_eigh_fused_solver_validates_inputs():
    _ensure_kernels()
    matrix = torch.zeros((32, 32), device="npu", dtype=torch.float32)
    vt = torch.zeros_like(matrix)
    rotations = torch.empty((1, 32, 32), device="npu", dtype=torch.float32)
    rotations_t = torch.empty_like(rotations)
    scratch_g = torch.empty_like(rotations)
    scratch_gn = torch.empty_like(rotations)
    with pytest.raises(ValueError, match="even"):
        ascendc.ascendc_eigh_fused(
            torch.zeros((16, 16), device="npu", dtype=torch.float32),
            torch.zeros((16, 16), device="npu", dtype=torch.float32),
            torch.empty((0, 32, 32), device="npu", dtype=torch.float32),
            torch.empty((0, 32, 32), device="npu", dtype=torch.float32),
            torch.empty((0, 32, 32), device="npu", dtype=torch.float32),
            torch.empty((0, 32, 32), device="npu", dtype=torch.float32),
            16,
            1,
            16,
            16,
            1,
            1,
        )
    with pytest.raises(ValueError, match="same shape"):
        ascendc.ascendc_eigh_fused(
            matrix,
            torch.zeros((16, 16), device="npu", dtype=torch.float32),
            rotations,
            rotations_t,
            scratch_g,
            scratch_gn,
            32,
            2,
            32,
            32,
            1,
            1,
        )
    with pytest.raises(ValueError, match="tile"):
        ascendc.ascendc_eigh_fused(
            matrix, vt, rotations, rotations_t, scratch_g, scratch_gn, 32, 2, 24, 32, 1, 1
        )
    with pytest.raises(ValueError, match="sweeps"):
        ascendc.ascendc_eigh_fused(
            matrix, vt, rotations, rotations_t, scratch_g, scratch_gn, 32, 2, 32, 32, 1, 0
        )


@requires_npu
def test_ascendc_eigh_kernel_matches_torch():
    _ensure_kernels()
    from lobotomy.modeling.kernels.npu.eigh import blocked_jacobi_eigh

    torch.manual_seed(0)
    n = 128
    g = torch.randn(n, n, device="npu", dtype=torch.float32)
    matrix = g @ g.T / n + 1e-3 * torch.eye(n, device="npu", dtype=torch.float32)
    values, vectors = blocked_jacobi_eigh(matrix)
    expected = torch.linalg.eigh(matrix.cpu().double())[0]
    values_cpu = values.cpu().double()
    vectors_cpu = vectors.cpu().double()
    matrix_cpu = matrix.cpu().double()
    torch.testing.assert_close(values_cpu, expected, atol=2e-3, rtol=2e-3)
    assert float(torch.diff(values_cpu).min().item()) >= 0.0
    residual = matrix_cpu @ vectors_cpu - vectors_cpu * values_cpu
    assert float(residual.abs().max().item()) < 2e-3
    orthogonality = vectors_cpu.T @ vectors_cpu - torch.eye(n, dtype=torch.float64)
    assert float(orthogonality.abs().max().item()) < 2e-3


def _assert_rms_close(actual, expected, *, rtol, atol):
    error = (actual.float() - expected.float()).square().mean().sqrt().item()
    scale = expected.float().square().mean().sqrt().item()
    assert error <= rtol * scale + atol, f"rms error {error} exceeds {rtol} * {scale} + {atol}"


@requires_npu
def test_ascendc_ihc_forward_backward_matches_reference():
    _ensure_kernels()
    import torch.nn.functional as F

    torch.manual_seed(11)
    for dtype in (torch.bfloat16, torch.float32):
        for rows, width in ((16, 192), (64, 448)):
            k = 4 * width
            x = torch.randn(rows, k, device="npu", dtype=dtype)
            weights = torch.randn(8, k, device="npu", dtype=dtype) * 0.02
            read_base = torch.randn(4, 1, device="npu", dtype=dtype) * 0.2
            write_base = torch.randn(4, 1, device="npu", dtype=dtype) * 0.2
            read_scale = torch.full((1,), 0.3, device="npu", dtype=dtype)
            write_scale = torch.full((1,), 0.2, device="npu", dtype=dtype)
            eps = 1e-6
            mixed, write, raw, inv = ascendc.ascendc_ihc_forward(
                x, weights, read_base, write_base, read_scale, write_scale, eps
            )
            reference_normalized = F.rms_norm(x.float(), (k,), eps=eps).to(dtype)
            projections = F.linear(reference_normalized, weights)
            read_proj, write_proj = projections.split(4, dim=-1)
            gate = (read_proj.unflatten(-1, (4, 1)) * read_scale + read_base).sigmoid()
            expected_write = (
                2 * (write_proj.unflatten(-1, (4, 1)) * write_scale + write_base).sigmoid()
            )
            expected_mixed = (x.unflatten(-1, (4, width)) * gate).sum(-2)
            fwd_tol = 4e-2 if dtype == torch.bfloat16 else 2e-5
            torch.testing.assert_close(mixed, expected_mixed, atol=fwd_tol, rtol=fwd_tol)
            torch.testing.assert_close(write, expected_write, atol=fwd_tol, rtol=fwd_tol)
            assert raw.shape == (rows, 16)
            assert inv.shape == (rows,)

            grad_mixed = torch.randn_like(mixed)
            grad_write = torch.randn_like(write)
            actual_grads = ascendc.ascendc_ihc_backward(
                x,
                weights,
                raw,
                inv,
                read_base,
                write_base,
                read_scale,
                write_scale,
                grad_mixed,
                grad_write,
            )
            xr = x.detach().clone().requires_grad_()
            wr = weights.detach().clone().requires_grad_()
            rbr = read_base.detach().clone().requires_grad_()
            wbr = write_base.detach().clone().requires_grad_()
            rsr = read_scale.detach().clone().requires_grad_()
            wsr = write_scale.detach().clone().requires_grad_()
            normalized = F.rms_norm(xr.float(), (k,), eps=eps).to(dtype)
            proj = F.linear(normalized, wr)
            rp, wp = proj.split(4, dim=-1)
            gate_r = (rp.unflatten(-1, (4, 1)) * rsr + rbr).sigmoid()
            write_r = 2 * (wp.unflatten(-1, (4, 1)) * wsr + wbr).sigmoid()
            mixed_r = (xr.unflatten(-1, (4, width)) * gate_r).sum(-2)
            expected_grads = torch.autograd.grad(
                (mixed_r, write_r),
                (xr, wr, rbr, wbr, rsr, wsr),
                (grad_mixed, grad_write),
            )
            for got, want in zip(actual_grads, expected_grads, strict=True):
                if dtype == torch.bfloat16:
                    _assert_rms_close(got, want, rtol=0.08, atol=2e-2)
                else:
                    _assert_rms_close(got, want, rtol=2e-4, atol=1e-4)


@requires_npu
@pytest.mark.parametrize(
    ("dtype", "autocast"),
    [(torch.bfloat16, False), (torch.float32, False), (torch.float32, True)],
)
def test_ascendc_identity_hyperconnection_uses_fused_kernel(monkeypatch, dtype, autocast):
    import contextlib

    _ensure_kernels()
    from lobotomy.modeling.kernels.npu import hyper_mix
    from lobotomy.modeling.nn.hyper_connection import (
        HyperConnection,
        HyperConnectionConfig,
        fusion,
    )

    torch.manual_seed(21)
    width = 192
    config = HyperConnectionConfig.preset("identity_hc")
    module = HyperConnection(width, config, index=0, init_device="npu", dtype=dtype)
    with torch.no_grad():
        module.read_gate.base.normal_(std=0.2)
        module.write_gate.base.normal_(std=0.2)
        module.read_gate.scale.fill_(0.2)
        module.write_gate.scale.fill_(0.2)
    reference = HyperConnection(width, config, index=0, init_device="npu", dtype=dtype)
    reference.load_state_dict(module.state_dict())
    residual = torch.randn(2, 8, 4 * width, device="npu", dtype=dtype, requires_grad=True)
    output = torch.randn(2, 8, width, device="npu", dtype=dtype, requires_grad=True)
    ref_residual = residual.detach().clone().requires_grad_()
    ref_output = output.detach().clone().requires_grad_()
    params = list(module.parameters())
    ref_params = list(reference.parameters())
    context = torch.autocast("npu", dtype=torch.bfloat16) if autocast else contextlib.nullcontext()
    calls = []
    kernel = hyper_mix.identity_mix_ascend

    def record(*args, **kwargs):
        calls.append(True)
        return kernel(*args, **kwargs)

    monkeypatch.setattr(hyper_mix, "identity_mix_ascend", record)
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
    assert calls == ([] if autocast else [True])
    assert (handle.residual is None) if autocast else (handle.residual is not None)
    with monkeypatch.context() as patch:
        patch.setattr(fusion, "run_identity_mix", lambda *args, **kwargs: None)
        with context:
            ref_mixed, ref_handle = reference.read(ref_residual)
            ref_updated = reference.update(ref_residual, ref_output, ref_handle)
            expected = torch.autograd.grad(
                (ref_mixed, ref_updated),
                (ref_residual, ref_output, *ref_params),
                (grad_mixed, grad_updated),
                allow_unused=True,
            )
    tolerance = 8e-2 if (dtype == torch.bfloat16 or autocast) else 1e-4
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
        if name.endswith(("projection.weight", "base", "scale")):
            _assert_rms_close(got, want, rtol=tolerance, atol=0.5 * tolerance)
            continue
        torch.testing.assert_close(got, want, atol=tolerance, rtol=tolerance)


@requires_npu
def test_ascendc_ihc_compiled_matches_eager():
    _ensure_kernels()
    from lobotomy.runtime.accelerator import resolve

    torch.manual_seed(31)
    width = 192
    k = 4 * width
    residual = torch.randn(2, 8, k, device="npu", dtype=torch.bfloat16)
    weights = torch.randn(8, k, device="npu", dtype=torch.bfloat16) * 0.02
    read_base = torch.randn(4, 1, device="npu", dtype=torch.bfloat16) * 0.2
    write_base = torch.randn(4, 1, device="npu", dtype=torch.bfloat16) * 0.2
    read_scale = torch.full((1,), 0.3, device="npu", dtype=torch.bfloat16)
    write_scale = torch.full((1,), 0.2, device="npu", dtype=torch.bfloat16)
    eps = 1e-6
    resolve("npu").configure_compile()

    def run(fn):
        inputs = [
            tensor.detach().clone().requires_grad_()
            for tensor in (residual, weights, read_base, write_base, read_scale, write_scale)
        ]
        mixed, write = fn(*inputs, eps)
        loss = mixed.float().square().sum() + write.float().square().sum()
        return (mixed, write, *torch.autograd.grad(loss, inputs))

    from lobotomy.modeling.kernels.npu.hyper_mix import identity_mix_ascend

    eager = run(identity_mix_ascend)
    compiled = run(torch.compile(identity_mix_ascend, fullgraph=False))
    for got, want in zip(compiled, eager, strict=True):
        torch.testing.assert_close(got, want, atol=4e-2, rtol=4e-2)


@requires_npu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ascendc_relu2_matches_reference(dtype):
    _ensure_kernels()
    import torch.nn.functional as F

    from lobotomy.modeling.kernels.npu.relu2 import relu2

    torch.manual_seed(41)
    x = torch.randn(8, 128, device="npu", dtype=dtype)
    dy = torch.randn_like(x)
    actual_input = x.detach().clone().requires_grad_()
    reference_input = x.detach().clone().requires_grad_()
    actual = relu2(actual_input)
    expected = F.relu(reference_input).square()
    actual_grad = torch.autograd.grad(actual, actual_input, dy)[0]
    expected_grad = torch.autograd.grad(expected, reference_input, dy)[0]
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected.detach(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)
    else:
        _assert_rms_close(actual, expected.detach(), rtol=2e-2, atol=1e-3)
        _assert_rms_close(actual_grad, expected_grad, rtol=2e-2, atol=1e-3)


@requires_npu
def test_ascendc_ihc_and_relu2_validate_inputs():
    _ensure_kernels()
    x = torch.randn(16, 256, device="npu", dtype=torch.bfloat16)
    w = torch.randn(8, 256, device="npu", dtype=torch.bfloat16)
    rb = torch.zeros(4, 1, device="npu", dtype=torch.bfloat16)
    wb = torch.zeros(4, 1, device="npu", dtype=torch.bfloat16)
    rs = torch.zeros(1, device="npu", dtype=torch.bfloat16)
    ws = torch.zeros(1, device="npu", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="multiple of 256"):
        ascendc.ascendc_ihc_forward(
            torch.randn(16, 128, device="npu", dtype=torch.bfloat16),
            torch.randn(8, 128, device="npu", dtype=torch.bfloat16),
            rb,
            wb,
            rs,
            ws,
            1e-6,
        )
    with pytest.raises(ValueError, match="multiple of 16"):
        ascendc.ascendc_ihc_forward(
            torch.randn(10, 256, device="npu", dtype=torch.bfloat16), w, rb, wb, rs, ws, 1e-6
        )
    with pytest.raises(ValueError, match="weights with shape"):
        ascendc.ascendc_ihc_forward(
            x, torch.randn(4, 256, device="npu", dtype=torch.bfloat16), rb, wb, rs, ws, 1e-6
        )
    with pytest.raises(ValueError, match="raw with shape"):
        ascendc.ascendc_ihc_backward(
            x,
            w,
            torch.empty(16, 8, device="npu", dtype=torch.bfloat16),
            torch.empty(16, device="npu", dtype=torch.float32),
            rb,
            wb,
            rs,
            ws,
            torch.empty(16, 64, device="npu", dtype=torch.bfloat16),
            torch.empty(16, 4, 1, device="npu", dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="multiple of 16"):
        ascendc.ascendc_relu2_forward(torch.randn(10, device="npu", dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="multiple of 16"):
        ascendc.ascendc_relu2_backward(
            torch.randn(10, device="npu", dtype=torch.bfloat16),
            torch.randn(10, device="npu", dtype=torch.bfloat16),
        )


@requires_npu
def test_relu2_fallbacks_and_mixed_grad_dtype():
    _ensure_kernels()
    import torch.nn.functional as F

    from lobotomy.modeling.kernels.npu.relu2 import relu2

    # Non-multiple-of-16, empty, and non-contiguous inputs fall back cleanly.
    for tensor in (
        torch.randn(10, device="npu", dtype=torch.float32),
        torch.empty(0, device="npu", dtype=torch.bfloat16),
        torch.randn(8, 16, device="npu", dtype=torch.float32).t(),
    ):
        got = relu2(tensor)
        torch.testing.assert_close(got, F.relu(tensor).square())

    # Mixed upstream gradient dtype casts to input dtype in backward.
    x = torch.randn(4, 32, device="npu", dtype=torch.bfloat16, requires_grad=True)
    y = relu2(x)
    dy = torch.randn_like(y, dtype=torch.float32)
    (grad,) = torch.autograd.grad(y, x, dy)
    assert grad.dtype == x.dtype
    ref_x = x.detach().clone().requires_grad_()
    (ref_grad,) = torch.autograd.grad(F.relu(ref_x).square(), ref_x, dy.to(x.dtype))
    _assert_rms_close(grad, ref_grad, rtol=2e-2, atol=1e-3)


@requires_npu
@pytest.mark.parametrize("has_weight", [True, False])
def test_ascendc_rms_norm_matches_reference(has_weight):
    _ensure_kernels()
    import torch.nn.functional as F

    torch.manual_seed(51)
    x = torch.randn(64, 768, device="npu", dtype=torch.bfloat16)
    w = torch.randn(768, device="npu", dtype=torch.bfloat16) if has_weight else None
    dy = torch.randn_like(x)
    y, inv = ascendc.ascendc_rms_norm_forward(x, 768, 1e-6, w)
    dx, dw = ascendc.ascendc_rms_norm_backward(x, w, dy, inv, 768)
    xr = x.detach().clone().requires_grad_()
    wr = w.detach().clone().requires_grad_() if w is not None else None
    y_ref = F.rms_norm(xr.float(), (768,), wr.float() if wr is not None else None, 1e-6).to(
        torch.bfloat16
    )
    if wr is not None:
        dx_ref, dw_ref = torch.autograd.grad(y_ref, (xr, wr), dy)
        assert dw is not None
        _assert_rms_close(dw, dw_ref, rtol=2e-2, atol=1e-3)
    else:
        (dx_ref,) = torch.autograd.grad(y_ref, (xr,), dy)
        assert dw is None
    _assert_rms_close(y, y_ref, rtol=2e-2, atol=1e-3)
    _assert_rms_close(dx, dx_ref, rtol=2e-2, atol=1e-3)
