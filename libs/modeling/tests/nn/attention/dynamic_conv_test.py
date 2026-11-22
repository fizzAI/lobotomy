import copy

import pytest
import torch

from lobotomy.modeling.nn.attention import AttentionConfig, AttentionType, DynamicConvConfig
from lobotomy.modeling.nn.attention.dynamic_conv import DynamicShortConv
from lobotomy.modeling.testing import GPU_MARKS


@pytest.mark.parametrize("name", [AttentionType.default, AttentionType.virtual])
def test_dynamic_convolution_attention_config(name):
    config = AttentionConfig(name=name, n_heads=8, n_kv_heads=2, dynamic_conv=DynamicConvConfig())
    attention = config.build(32, layer_idx=0, n_layers=1)
    assert config.num_params(32) == sum(param.numel() for param in attention.parameters())
    x = torch.randn(2, 8, 32, requires_grad=True)
    attention(x).square().mean().backward()
    for conv in (attention.dynamic_conv_q, attention.dynamic_conv_k, attention.dynamic_conv_v):
        assert conv.proj_out.grad is not None
        assert torch.isfinite(conv.proj_out.grad).all()


def test_dynamic_convolution_packed_documents():
    torch.manual_seed(4)
    conv = DynamicShortConv(
        8, 4, DynamicConvConfig(width=4, rank=3), dtype=torch.float32, init_device="cpu"
    )
    values = torch.randn(1, 9, 4)
    context = torch.randn(1, 9, 8)
    boundaries = torch.tensor([0, 2, 6, 9])
    actual = conv(values, context, boundaries)
    expected = torch.cat(
        [
            conv(values[:, start:end], context[:, start:end])
            for start, end in ((0, 2), (2, 6), (6, 9))
        ],
        dim=1,
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("name", [AttentionType.default, AttentionType.virtual])
def test_dynamic_convolution_cached_decode(name):
    config = AttentionConfig(name=name, n_heads=4, n_kv_heads=2, dynamic_conv=DynamicConvConfig())
    attention = config.build(16, layer_idx=0, n_layers=1).eval()
    x = torch.randn(2, 7, 16)
    expected = attention(x)
    attention.init_kv_cache_manager(batch_size=2, max_seq_len=7)
    actual = torch.cat([attention(x[:, :3]), attention(x[:, 3:5]), attention(x[:, 5:])], dim=1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=GPU_MARKS)])
def test_dynamic_convolution_triton_gradients(device):
    torch.manual_seed(7)
    actual = DynamicShortConv(
        32, 32, DynamicConvConfig(width=4, rank=16), dtype=torch.float32, init_device=device
    )
    with torch.no_grad():
        actual.proj_out.normal_(std=0.02)
    reference = copy.deepcopy(actual)
    x = torch.randn(2, 37, 32, device=device, requires_grad=True)
    context = torch.randn(2, 37, 32, device=device, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    ref_context = context.detach().clone().requires_grad_()
    y = actual(x, context)
    ref_y = reference._reference(ref_x, reference.proj_in(ref_context), None)
    torch.testing.assert_close(y, ref_y, rtol=1e-4, atol=1e-5)
    y.square().sum().backward()
    ref_y.square().sum().backward()
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(context.grad, ref_context.grad, rtol=2e-4, atol=2e-5)
    for param, ref_param in zip(actual.parameters(), reference.parameters(), strict=False):
        torch.testing.assert_close(param.grad, ref_param.grad, rtol=3e-4, atol=3e-5)
