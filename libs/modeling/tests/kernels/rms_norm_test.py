"""The blocked fused RMS norm: sizing on any host, numerics on an NPU."""

import pytest

pytest.importorskip("triton")

import torch
import triton

from lobotomy.modeling.kernels.rms_norm import _block_sizes, fused_rms_norm
from lobotomy.modeling.testing import requires_npu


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
def test_hyperconnection_read_matches_native_with_the_fused_gate_norm(monkeypatch):
    from lobotomy.modeling.nn.hyper_connection import (
        HyperConnection,
        HyperConnectionConfig,
        connection,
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
    mixed_native, handle_native = hc.read(residual)
    updated_native = hc.update(residual, output, handle_native)

    torch.testing.assert_close(mixed_fused, mixed_native, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(handle_fused.gate, handle_native.gate, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(updated_fused, updated_native, atol=2e-2, rtol=2e-2)


@requires_npu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width", [64, 192, 384])
def test_weighted_matches_rmsnorm_module(dtype, width):
    from lobotomy.modeling.nn.layer_norm import RMSNorm

    torch.manual_seed(0)
    module = RMSNorm(size=width, full_precision=True, dtype=torch.float32, init_device="npu")
    x = torch.randn(96, width, device="npu", dtype=dtype) * 0.5
    grad = torch.randn_like(x)

    actual = fused_rms_norm(x, (width,), module.eps, module.weight)
    expected = module(x)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

    x_a = x.detach().requires_grad_(True)
    w_a = module.weight.detach().clone().requires_grad_(True)
    fused_rms_norm(x_a, (width,), module.eps, w_a).backward(grad)
    x_e = x.detach().requires_grad_(True)
    module.zero_grad(set_to_none=True)
    module(x_e).backward(grad)
    torch.testing.assert_close(x_a.grad, x_e.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(w_a.grad, module.weight.grad, atol=1e-3, rtol=1e-3)


@requires_npu
def test_rmsnorm_module_uses_the_fused_path_and_matches_native(monkeypatch):
    from lobotomy.modeling.nn import layer_norm as ln

    torch.manual_seed(0)
    module = ln.RMSNorm(size=192, full_precision=True, dtype=torch.float32, init_device="npu")
    x = torch.randn(8, 64, 192, device="npu", dtype=torch.bfloat16)
    grad = torch.randn_like(x)

    fused = module(x)
    monkeypatch.setattr(ln.RMSNorm, "_fused_forward", lambda self, x: None)
    native = module(x)
    torch.testing.assert_close(fused, native, atol=2e-2, rtol=2e-2)

    x_a = x.detach().requires_grad_(True)
    module(x_a).backward(grad)
    fused_grad = x_a.grad.clone()
    x_e = x.detach().requires_grad_(True)
    module(x_e).backward(grad)
    torch.testing.assert_close(fused_grad, x_e.grad, atol=2e-2, rtol=2e-2)


def test_rmsnorm_keeps_native_path_on_a_device_that_does_not_prefer_fused():
    from lobotomy.modeling.nn.layer_norm import RMSNorm

    module = RMSNorm(size=192, full_precision=True, dtype=torch.float32, init_device="cpu")
    assert module._fused_forward(torch.randn(4, 192)) is None


@requires_npu
def test_backward_is_deterministic():
    torch.manual_seed(0)
    x = torch.randn(128, 768, device="npu", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(128, 768, device="npu", dtype=torch.bfloat16)
    fused_rms_norm(x, (768,), 1e-6).backward(grad)
    first = x.grad.clone()
    x.grad = None
    fused_rms_norm(x, (768,), 1e-6).backward(grad)
    torch.testing.assert_close(x.grad, first, atol=0, rtol=0)
