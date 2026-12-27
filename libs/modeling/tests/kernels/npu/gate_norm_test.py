"""The fused full-state RMSNorm and small gate projection: numerics on an NPU."""

import pytest

pytest.importorskip("triton")

import torch
import triton

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.kernels.npu.gate_norm import _block_sizes, fused_rms_norm_linear
from lobotomy.modeling.testing import requires_npu

requires_npu_triton = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")


@pytest.mark.parametrize("width", [192, 768, 1792, 4096])
def test_block_sizes_fit_the_unified_buffer(width):
    forward, backward = _block_sizes(width)
    assert forward >= 1
    assert backward >= 1
    power = triton.next_power_of_2(width)
    # The state tile is fp32; the backward kernel holds state and projection grad.
    assert forward * power * 4 <= 128 * 1024
    assert backward * power * 4 * 2 <= 128 * 1024


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("width", [768, 1792])
def test_matches_rms_norm_then_linear(width):
    torch.manual_seed(0)
    state = torch.randn(96, width, device="npu", dtype=torch.bfloat16) * 0.5
    weights = torch.randn(8, width, device="npu", dtype=torch.bfloat16) * 0.02
    grad = torch.randn(96, 8, device="npu", dtype=torch.bfloat16)
    eps = 1e-6

    state_a = state.detach().requires_grad_()
    weights_a = weights.detach().requires_grad_()
    actual = fused_rms_norm_linear(state_a, weights_a, eps)
    dstate_a, dweights_a = torch.autograd.grad(actual, (state_a, weights_a), grad)

    state_e = state.detach().requires_grad_()
    weights_e = weights.detach().requires_grad_()
    normalized = torch.nn.functional.rms_norm(state_e.float(), (width,), eps=eps).to(state_e.dtype)
    expected = torch.nn.functional.linear(normalized, weights_e)
    dstate_e, dweights_e = torch.autograd.grad(expected, (state_e, weights_e), grad)

    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dstate_a, dstate_e, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dweights_a, dweights_e, atol=2e-1, rtol=2e-1)


@requires_npu
@requires_npu_triton
def test_hyperconnection_uses_the_fused_gate_projection(monkeypatch):
    from lobotomy.modeling.nn.hyper_connection import HyperConnection, HyperConnectionConfig, fusion

    torch.manual_seed(0)
    d_model = 192
    config = HyperConnectionConfig.preset("identity_hc")
    hc = HyperConnection(d_model, config, index=0, init_device="npu", dtype=torch.bfloat16)
    residual = torch.randn(2, 64, config.streams * d_model, device="npu", dtype=torch.bfloat16)
    output = torch.randn(2, 64, d_model, device="npu", dtype=torch.bfloat16)

    mixed_fused, handle_fused = hc.read(residual)
    updated_fused = hc.update(residual, output, handle_fused)

    monkeypatch.setattr(fusion, "gate_projection_fused_ready", lambda *a, **k: False)
    mixed_fallback, handle_fallback = hc.read(residual)
    updated_fallback = hc.update(residual, output, handle_fallback)

    torch.testing.assert_close(mixed_fused, mixed_fallback, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(handle_fused.gate, handle_fallback.gate, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(updated_fused, updated_fallback, atol=2e-2, rtol=2e-2)
