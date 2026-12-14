import copy

import pytest
import torch
import torch.nn.functional as F

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention import (
    AttentionConfig,
    AttentionType,
    VirtualHeadAttention,
)
from lobotomy.modeling.nn.attention.attention import _dense_postmix, _head_mix_operators
from lobotomy.modeling.nn.layer_norm import LayerNormConfig
from lobotomy.modeling.nn.transformer.init import InitMethod
from lobotomy.modeling.testing import GPU_MARKS, requires_npu
from lobotomy.modeling.testing.flex import flex_math_backend  # noqa: F401


@pytest.mark.parametrize(("heads", "kv_heads", "expansion"), [(8, 2, 2), (12, 3, 4), (4, 1, 1)])
def test_virtual_attention_reference_and_gradients(heads, kv_heads, expansion):
    torch.manual_seed(42)
    config = AttentionConfig(
        name=AttentionType.virtual,
        n_heads=heads,
        n_kv_heads=kv_heads,
        virtual_expansion=expansion,
        head_dim=4,
        bias=True,
        postmix_rank=3,
    )
    attn = config.build(24, layer_idx=0, n_layers=1)
    with torch.no_grad():
        attn.postmix_b.normal_()
    reference = copy.deepcopy(attn)
    x = torch.randn(2, 5, 24, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    actual = attn(x)

    physical = reference.w_q(ref_x).reshape(2, 5, heads // expansion, 4)
    queries = torch.stack([physical @ matrix for matrix in reference.premix], dim=2)
    queries = queries.reshape(2, 5, heads, 4).transpose(1, 2)
    keys = reference.w_k(ref_x).reshape(2, 5, kv_heads, 4).transpose(1, 2)
    values = reference.w_v(ref_x).reshape(2, 5, kv_heads, 4).transpose(1, 2)
    outputs = F.scaled_dot_product_attention(
        queries,
        keys.repeat_interleave(heads // kv_heads, 1),
        values.repeat_interleave(heads // kv_heads, 1),
        is_causal=True,
    ).transpose(1, 2)
    mixing = torch.eye(heads) + reference.postmix_b @ reference.postmix_a.T
    expected = reference.w_out((mixing @ outputs).reshape(2, 5, -1))
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(x.grad, ref_x.grad)
    for (name, param), (ref_name, ref_param) in zip(
        attn.named_parameters(), reference.named_parameters(), strict=False
    ):
        assert name == ref_name
        torch.testing.assert_close(param.grad, ref_param.grad, rtol=2e-5, atol=2e-6)
    assert config.num_params(24) == sum(p.numel() for p in attn.parameters())


@pytest.mark.parametrize("kernel_backend", ["auto", "torch"])
def test_cpu_virtual_postmix_does_not_build_dense_operators(monkeypatch, kernel_backend):
    from lobotomy.modeling.nn.attention import attention

    def unexpected(*args):
        pytest.fail("CPU postmix built dense operators")

    monkeypatch.setattr(attention, "_head_mix_operators", unexpected)
    module = VirtualHeadAttention(d_model=64, n_heads=4, virtual_kernel_backend=kernel_backend)
    att = torch.randn(2, 8, 4, 16)
    torch.testing.assert_close(module._mix_attention(att), att)


def test_dense_head_mix_gradients_match_kronecker_products():
    head_dim = 8
    to_rank = torch.randn(4, 3, requires_grad=True)
    to_heads = torch.randn(4, 3, requires_grad=True)
    identity = torch.eye(head_dim)
    weights = (to_rank, to_heads)
    actual = _head_mix_operators(*weights, head_dim)
    expected = (torch.kron(to_rank, identity), torch.kron(to_heads.T.contiguous(), identity))
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    grads = tuple(torch.randn_like(x) for x in actual)
    actual_grads = torch.autograd.grad(actual, weights, grads)
    expected_grads = torch.autograd.grad(expected, weights, grads)
    for a, b in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(a, b)


def test_grouped_postmix_keeps_channels_independent():
    torch.manual_seed(42)
    att = torch.randn(2, 5, 8, 4).transpose(-1, -2).requires_grad_()
    a, b = (torch.randn(4, 3, requires_grad=True) for _ in range(2))
    actual = _dense_postmix(att, a, b, width=2)
    expected = att + b @ (a.T @ att)
    grad = torch.randn_like(actual)
    inputs = (att, a, b)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)
    )


@requires_npu
def test_npu_grouped_postmix_preserves_bf16_gradients():
    torch.manual_seed(42)
    module = VirtualHeadAttention(
        d_model=1024, n_heads=16, n_kv_heads=2, head_dim=128, virtual_expansion=2
    ).to(device="npu", dtype=torch.bfloat16)
    with torch.no_grad():
        module.postmix_b.normal_(std=0.02)
    att = torch.randn(2, 512, 16, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
    inputs = (att, module.postmix_a, module.postmix_b)
    grad = torch.randn_like(att)
    actual = module._mix_attention(att)
    expected = _dense_postmix(*inputs, width=128)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
        atol=0,
        rtol=0,
    )
    grouped_flops = module.num_flops_per_token(512)
    module.virtual_kernel_backend = "torch"
    postmix_flops = 12 * module.n_heads * module.postmix_rank * module.head_dim
    assert grouped_flops - module.num_flops_per_token(512) == postmix_flops * (16 - 1)


@requires_npu
def test_npu_virtual_query_groups_match_torch():
    torch.manual_seed(42)
    module = VirtualHeadAttention(
        d_model=1024,
        n_heads=16,
        n_kv_heads=2,
        head_dim=128,
        virtual_expansion=2,
    ).to(device="npu", dtype=torch.bfloat16)
    q = torch.randn(2, 512, 1024, device="npu", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(2, 512, 2048, device=q.device, dtype=q.dtype)
    inputs = (q, module.premix)
    actual = module._expand_queries(q, 2, 512)
    actual_grads = torch.autograd.grad(actual, inputs, grad)

    module.virtual_kernel_backend = "torch"
    expected = module._expand_queries(q, 2, 512)
    expected_grads = torch.autograd.grad(expected, inputs, grad)

    torch.testing.assert_close(actual, expected, rtol=8e-3, atol=8e-3)
    # Separate matmuls round each group's query gradient before adding the two.
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        reference = expected_grad.float()
        relative_error = (actual_grad.float() - reference).norm() / reference.norm()
        assert relative_error.item() < 0.01


@requires_npu
def test_npu_virtual_postmix_matches_torch_and_counts_dense_flops():
    torch.manual_seed(0)
    module = VirtualHeadAttention(d_model=64, n_heads=4, postmix_rank=3).to("npu")
    with torch.no_grad():
        module.postmix_b.normal_()
    att = torch.randn(2, 8, 4, 16, device="npu", requires_grad=True)
    grad = torch.randn_like(att)
    inputs = (att, module.postmix_a, module.postmix_b)
    actual = module._mix_attention(att)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    dense_flops = module.num_flops_per_token(8)

    module.virtual_kernel_backend = "torch"
    expected = module._mix_attention(att)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-5)
    postmix_flops = 12 * module.n_heads * module.postmix_rank * module.head_dim
    assert dense_flops - module.num_flops_per_token(8) == postmix_flops * (module.head_dim - 1)


@pytest.mark.parametrize("head_norm", [False, True])
def test_virtual_meta_initialization_and_norm(head_norm):
    config = AttentionConfig(
        name=AttentionType.virtual,
        n_heads=8,
        n_kv_heads=2,
        qk_norm=LayerNormConfig(),
        use_head_qk_norm=head_norm,
    )
    attn = config.build(32, layer_idx=0, n_layers=1, init_device="meta")
    attn.to_empty(device="cpu")
    for module in attn.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    attn.init_weights(
        init_method=InitMethod.normal,
        d_model=32,
        block_idx=0,
        num_blocks=1,
        generator=torch.Generator().manual_seed(1),
    )
    assert torch.count_nonzero(attn.postmix_b) == 0
    assert (attn.premix - torch.eye(4)).abs().max() < 0.02
    assert config.num_params(32) == sum(p.numel() for p in attn.parameters())
    attn(torch.randn(2, 5, 32)).square().mean().backward()
    assert torch.isfinite(attn.premix.grad).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_heads": 8, "n_kv_heads": 3},
        {"n_heads": 8, "n_kv_heads": 2, "virtual_expansion": 3},
        {"n_heads": 8, "n_kv_heads": 2, "virtual_expansion": 0},
        {"n_heads": 8, "n_kv_heads": 2, "postmix_rank": 0},
    ],
)
def test_virtual_invalid_config(kwargs):
    with pytest.raises(OLMoConfigurationError):
        AttentionConfig(name=AttentionType.virtual, **kwargs).build(32, layer_idx=0, n_layers=1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=GPU_MARKS)])
def test_virtual_flex_gradients(device, request):
    if device == "cpu":
        request.getfixturevalue("flex_math_backend")
    from lobotomy.modeling.nn.attention import FlexAttentionBackend

    torch.manual_seed(3)
    attn = VirtualHeadAttention(
        d_model=256,
        n_heads=8,
        n_kv_heads=2,
        virtual_expansion=4,
        bias=False,
        init_device=device,
    )
    reference = copy.deepcopy(attn)
    with torch.no_grad():
        attn.postmix_b.normal_()
        reference.postmix_b.copy_(attn.postmix_b)
    attn.backend = FlexAttentionBackend(head_dim=32, n_heads=8, n_kv_heads=2)
    x = torch.randn(2, 8, 256, device=device, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    actual, expected = attn(x), reference(ref_x)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=2e-4, atol=2e-5)
    for param, ref_param in zip(attn.parameters(), reference.parameters(), strict=False):
        torch.testing.assert_close(param.grad, ref_param.grad, rtol=2e-4, atol=2e-5)
