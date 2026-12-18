"""The blocked fused RMS norm: sizing on any host, numerics on an NPU."""

import pytest

pytest.importorskip("triton")

import torch
import triton

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.kernels.npu.rms_norm import _block_sizes, fused_rms_norm
from lobotomy.modeling.testing import requires_npu

requires_npu_triton = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")


@pytest.mark.parametrize("width", [48, 192, 768, 896, 2048])
def test_block_sizes_are_positive_and_shrink_with_width(width):
    forward, backward = _block_sizes(width)
    assert forward >= 1
    assert backward >= 1
    # Wider rows leave less of the unified buffer for tokens, so the block shrinks.
    wide_forward, wide_backward = _block_sizes(width * 4)
    assert wide_forward <= forward
    assert wide_backward <= backward
    # The fp32 working tile stays within the ~192 KB unified buffer with room to spare.
    assert forward * triton.next_power_of_2(width) * 4 <= 128 * 1024


def test_rejects_multi_dimensional_normalized_shape():
    x = torch.randn(4, 8)
    with pytest.raises(ValueError, match="single trailing"):
        fused_rms_norm(x, (2, 4), 1e-6)


def test_rejects_mismatched_width():
    x = torch.randn(4, 8)
    with pytest.raises(ValueError, match="does not match"):
        fused_rms_norm(x, (16,), 1e-6)


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width", [192, 768])
def test_matches_native_rms_norm(dtype, width):
    torch.manual_seed(0)
    x = torch.randn(64, 3, width, device="npu", dtype=dtype) * 0.5
    grad = torch.randn_like(x)
    eps = 1e-6

    actual = fused_rms_norm(x, (width,), eps)
    expected = torch.nn.functional.rms_norm(x.float(), (width,), eps=eps).to(dtype)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

    x_a = x.detach().requires_grad_(True)
    x_e = x.detach().float().requires_grad_(True)
    fused_rms_norm(x_a, (width,), eps).backward(grad)
    torch.nn.functional.rms_norm(x_e, (width,), eps=eps).backward(grad.float())
    torch.testing.assert_close(x_a.grad, x_e.grad.to(dtype), atol=tol, rtol=tol)


def test_gate_norm_keeps_native_path_on_a_device_that_does_not_prefer_fused():
    from lobotomy.modeling.nn.hyper_connection import connection

    state = torch.randn(8, 4, 192)
    # The CPU accelerator does not prefer the fused kernel, so the helper declines and
    # the caller keeps the native fp32 RMS norm.
    assert connection._fused_full_state_rms(state, 4 * 192, 1e-6) is None


@requires_npu
@requires_npu_triton
def test_hyperconnection_read_matches_native_with_the_fused_gate_norm(monkeypatch):
    from lobotomy.modeling.nn.hyper_connection import (
        HyperConnection,
        HyperConnectionConfig,
        connection,
        fusion,
    )

    torch.manual_seed(0)
    d_model = 192
    config = HyperConnectionConfig.preset("identity_hc")
    hc = HyperConnection(d_model, config, index=0, init_device="npu", dtype=torch.bfloat16)
    residual = torch.randn(2, 64, config.streams * d_model, device="npu", dtype=torch.bfloat16)
    output = torch.randn(2, 64, d_model, device="npu", dtype=torch.bfloat16)

    mixed_fused, handle_fused = hc.read(residual)
    updated_fused = hc.update(residual, output, handle_fused)

    monkeypatch.setattr(connection, "_fused_full_state_rms", lambda *a, **k: None)
    monkeypatch.setattr(fusion, "gate_projection_fused_ready", lambda *a, **k: False)
    mixed_native, handle_native = hc.read(residual)
    updated_native = hc.update(residual, output, handle_native)

    torch.testing.assert_close(mixed_fused, mixed_native, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(handle_fused.gate, handle_native.gate, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(updated_fused, updated_native, atol=2e-2, rtol=2e-2)


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width", [64, 192, 384])
def test_weighted_kernel_matches_native_rms_norm(dtype, width):
    torch.manual_seed(0)
    x = torch.randn(96, width, device="npu", dtype=dtype) * 0.5
    weight = torch.randn(width, device="npu", dtype=torch.float32)
    grad = torch.randn_like(x)
    eps = 1e-5

    x_a = x.detach().requires_grad_()
    w_a = weight.detach().requires_grad_()
    actual = fused_rms_norm(x_a, (width,), eps, w_a)
    dx_a, dw_a = torch.autograd.grad(actual, (x_a, w_a), grad)

    x_e = x.detach().requires_grad_()
    w_e = weight.detach().requires_grad_()
    expected = torch.nn.functional.rms_norm(x_e.float(), (width,), w_e, eps=eps).to(dtype)
    dx_e, dw_e = torch.autograd.grad(expected, (x_e, w_e), grad)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(dx_a, dx_e, atol=tol, rtol=tol)
    torch.testing.assert_close(dw_a, dw_e, atol=1e-3, rtol=1e-3)


@requires_npu
@requires_npu_triton
def test_rmsnorm_module_uses_the_fused_path_and_matches_native(monkeypatch):
    from lobotomy.modeling.kernels.npu import rms_norm
    from lobotomy.modeling.nn.layer_norm import RMSNorm

    torch.manual_seed(0)
    module = RMSNorm(size=192, bias=False, init_device="npu")
    x = torch.randn(8, 64, 192, device="npu", dtype=torch.bfloat16)
    grad = torch.randn_like(x)
    calls = []

    def record(*args):
        calls.append(1)
        return fused_rms_norm(*args)

    monkeypatch.setattr(rms_norm, "fused_rms_norm", record)

    def run():
        inputs = x.detach().requires_grad_()
        output = module(inputs)
        dx, dw = torch.autograd.grad(output, (inputs, module.weight), grad)
        return output, dx, dw

    fused, dx_fused, dw_fused = run()
    assert len(calls) == 1
    monkeypatch.setattr(module, "_fused_forward", lambda x: None)
    native, dx_native, dw_native = run()
    assert len(calls) == 1
    torch.testing.assert_close(fused, native, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dx_fused, dx_native, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dw_fused, dw_native, atol=1e-3, rtol=1e-3)


def test_rmsnorm_keeps_native_path_on_a_device_that_does_not_prefer_fused():
    from lobotomy.modeling.nn.layer_norm import RMSNorm

    module = RMSNorm(size=192, bias=False)
    assert module._fused_forward(torch.randn(4, 192)) is None


@requires_npu
@requires_npu_triton
def test_backward_is_deterministic():
    torch.manual_seed(0)
    x = torch.randn(128, 768, device="npu", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(128, 768, device="npu", dtype=torch.bfloat16)
    fused_rms_norm(x, (768,), 1e-6).backward(grad)
    first = x.grad.clone()
    x.grad = None
    fused_rms_norm(x, (768,), 1e-6).backward(grad)
    torch.testing.assert_close(x.grad, first, atol=0, rtol=0)
