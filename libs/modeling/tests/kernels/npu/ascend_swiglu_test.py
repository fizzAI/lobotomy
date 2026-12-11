import pytest
import torch
import torch.nn.functional as F

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.nn.feed_forward import ActivationFunction, FeedForward
from lobotomy.modeling.testing import requires_npu

pytestmark = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")


@requires_npu
def test_fused_swiglu_matches_pytorch(monkeypatch):
    from lobotomy.modeling.kernels.npu import ascend_swiglu

    torch.manual_seed(0)
    module = FeedForward(d_model=32, hidden_size=256, init_device="npu")
    gate = torch.randn(2, 23, 256, dtype=torch.bfloat16, device="npu", requires_grad=True)
    linear = torch.randn_like(gate, requires_grad=True)
    grad = torch.randn(23, 2, 256, dtype=gate.dtype, device=gate.device).transpose(0, 1)
    kernel = ascend_swiglu.fused_swiglu
    calls = []

    def record(*args):
        calls.append(True)
        return kernel(*args)

    monkeypatch.setattr(ascend_swiglu, "fused_swiglu", record)
    with torch.autocast("npu", dtype=torch.bfloat16):
        actual = module._gated_activation(gate, linear)
        expected = F.silu(gate) * linear
    assert calls == [True]
    actual_grads = torch.autograd.grad(actual, (gate, linear), grad)
    expected_grads = torch.autograd.grad(expected, (gate, linear), grad)
    for a, b in zip((actual, *actual_grads), (expected, *expected_grads), strict=True):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=8e-3)


@requires_npu
@pytest.mark.parametrize("fallback", ["clamp", "activation", "layout", "dtype"])
def test_fused_swiglu_keeps_pytorch_path(monkeypatch, fallback):
    from lobotomy.modeling.kernels.npu import ascend_swiglu

    def unexpected(*args):
        pytest.fail("The Ascend kernel should not run")

    monkeypatch.setattr(ascend_swiglu, "fused_swiglu", unexpected)
    limit = 1.0 if fallback == "clamp" else None
    activation = (
        ActivationFunction.gelu_tanh if fallback == "activation" else ActivationFunction.silu
    )
    module = FeedForward(
        d_model=32, hidden_size=256, activation=activation, swiglu_limit=limit, init_device="npu"
    )
    dtype = torch.float32 if fallback == "dtype" else torch.bfloat16
    gate = torch.randn(33, 256, dtype=dtype, device="npu")
    linear = torch.randn_like(gate)
    if fallback == "layout":
        linear = linear.T.contiguous().T
    actual = module._gated_activation(gate, linear)
    if limit is not None:
        gate = gate.clamp(max=limit)
        linear = linear.clamp(min=-limit, max=limit)
    torch.testing.assert_close(actual, activation.build()(gate) * linear, atol=0, rtol=0)


@requires_npu
def test_fused_swiglu_supports_higher_order_gradients():
    from lobotomy.modeling.kernels.npu.ascend_swiglu import fused_swiglu

    torch.manual_seed(0)
    gate = torch.randn(33, 256, dtype=torch.bfloat16, device="npu", requires_grad=True)
    linear = torch.randn_like(gate, requires_grad=True)
    x, y = (z.detach().clone().requires_grad_() for z in (gate, linear))

    def grad2(out, inputs):
        dg, dlinear = torch.autograd.grad(out.sum(), inputs, create_graph=True)
        return torch.autograd.grad(dg.sum() + dlinear.sum(), inputs)

    actual = grad2(fused_swiglu(gate, linear), (gate, linear))
    # Torch's Ascend SiLU backward has no derivative, so express SiLU in torch ops.
    expected = grad2((x.float() * x.float().sigmoid()).to(x.dtype) * y, (x, y))
    # Second derivatives can subtract nearly equal BF16 terms.
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=2e-3, rtol=8e-3)
