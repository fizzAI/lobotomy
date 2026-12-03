import pytest
import torch

from lobotomy.modeling.nn.layer_norm import (
    CuTeRMSNorm,
    FusedRMSNorm,
    LayerNormConfig,
    LayerNormType,
    RMSNorm,
)
from lobotomy.modeling.testing import requires_flash_attn_2, requires_gpu, requires_quack


def test_dyt_matches_formula():
    size = 5
    config = LayerNormConfig(name=LayerNormType.dyt, alpha=0.3)
    norm = config.build(size)
    assert config.num_params(size) == 2 * size + 1

    with torch.no_grad():
        norm.weight.copy_(torch.randn(size))
        norm.bias.copy_(torch.randn(size))

    x = torch.randn(3, size)
    expected = norm.weight * torch.tanh(0.3 * x) + norm.bias
    torch.testing.assert_close(norm(x), expected)


def test_dyt_ignores_shared_epsilon():
    """Model presets set eps on every layer norm, so dyt must tolerate it."""
    size = 5
    config = LayerNormConfig(name=LayerNormType.dyt, eps=1e-6, bias=False)
    norm = config.build(size)
    assert config.num_params(size) == size + 1

    with torch.no_grad():
        norm.weight.copy_(torch.randn(size))

    x = torch.randn(3, size)
    expected = norm.weight * torch.tanh(norm.alpha * x)
    torch.testing.assert_close(norm(x), expected)


@requires_gpu
@requires_flash_attn_2
@pytest.mark.parametrize("bias", [pytest.param(True, id="bias"), pytest.param(False, id="no-bias")])
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float32, id="fp32"), pytest.param(torch.bfloat16, id="bf16")]
)
def test_fused_rms_norm(bias, dtype):
    dim = 64
    norm = RMSNorm(size=dim, bias=bias, init_device="cuda")
    norm_fused = FusedRMSNorm(size=dim, bias=bias, init_device="cuda")

    x = torch.randn(4, dim, device="cuda", dtype=dtype)
    y1 = norm(x)
    y2 = norm_fused(x)
    torch.testing.assert_close(y1, y2)


@requires_gpu
@requires_quack
@pytest.mark.cpu_intensive
def test_cute_rms_norm():
    dim = 64
    norm = CuTeRMSNorm(size=dim, init_device="cuda")
    norm.compile()
    ref_norm = RMSNorm(size=dim, init_device="cuda")

    x = torch.randn(4, dim, requires_grad=True, device="cuda", dtype=torch.bfloat16)
    x_ref = x.detach().clone().requires_grad_(True)
    y = norm(x)
    y_ref = ref_norm(x_ref)
    torch.testing.assert_close(y, y_ref)

    y.sum().backward()
    y_ref.sum().backward()
    assert x.grad is not None
    assert x_ref.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad)
