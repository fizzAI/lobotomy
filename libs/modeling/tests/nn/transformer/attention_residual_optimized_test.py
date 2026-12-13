"""AttnRes fusion semantics, source-cache lifetime, and CUDA kernel parity."""

from copy import deepcopy

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention_residual import AttentionResidual, AttentionResidualConfig
from lobotomy.modeling.nn.layer_norm import LayerNorm, RMSNorm
from lobotomy.modeling.nn.transformer import (
    TransformerActivationCheckpointingMode,
    TransformerConfig,
)
from lobotomy.modeling.testing import requires_gpu
from lobotomy.runtime.dtypes import DType

from .attention_residual_test import make_config


@pytest.mark.parametrize("field", ["fla_fuse_norm", "fla_reuse_rms"])
@pytest.mark.parametrize("value", [True, 1, "true"])
def test_optimized_config_rejects_invalid_options(field, value):
    with pytest.raises(OLMoConfigurationError):
        AttentionResidualConfig(**{field: value})
    if value is not True:
        with pytest.raises(OLMoConfigurationError):
            AttentionResidualConfig(backend="fla", **{field: value})


@pytest.mark.parametrize(("fuse_norm", "reuse_rms"), [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("block_name", ["default", "reordered_norm"])
def test_optimized_config_checkpoint_and_cpu_fallback(fuse_norm, reuse_rms, block_name):
    torch.manual_seed(123)
    config = make_config(3, block_name)
    reference = config.build()
    reference.init_weights()
    config.attention_residual = AttentionResidualConfig(
        block_size=3,
        backend="fla",
        fla_fuse_norm=fuse_norm,
        fla_reuse_rms=reuse_rms,
    )
    restored = TransformerConfig.from_dict(config.as_config_dict())
    assert restored.attention_residual == config.attention_residual
    model = restored.build()
    model.load_state_dict(reference.state_dict(), strict=True)
    model.apply_activation_checkpointing(mode=TransformerActivationCheckpointingMode.full)
    for batch, length in [(2, 5), (3, 7)]:
        inputs = torch.randint(0, config.vocab_size, (batch, length))
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        actual, expected = model(inputs), reference(inputs)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        expected.square().mean().backward()
        for param, reference_param in zip(model.parameters(), reference.parameters(), strict=False):
            torch.testing.assert_close(param.grad, reference_param.grad)


@pytest.mark.parametrize("norm_type", [RMSNorm, LayerNorm])
@pytest.mark.parametrize("full_precision", [False, True])
def test_optimized_norm_fallback(norm_type, full_precision):
    torch.manual_seed(123)
    module = AttentionResidual(7, backend="fla", fla_fuse_norm=True, fla_reuse_rms=True)
    norm = norm_type(size=7, full_precision=full_precision)
    reference = deepcopy(module)
    reference.backend = "torch"
    expected_norm = deepcopy(norm)
    values = torch.randn(3, 2, 5, 7, requires_grad=True)
    with torch.no_grad():
        module.query.normal_(std=0.2)
        reference.load_state_dict(module.state_dict())
    actual, cache = module(tuple(values.unbind()), norm=norm, return_rms=True)
    expected = expected_norm(reference(values))
    assert cache is None
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(
        actual.square().sum(), (values, *module.parameters(), *norm.parameters())
    )
    expected_grads = torch.autograd.grad(
        expected.square().sum(), (values, *reference.parameters(), *expected_norm.parameters())
    )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=False):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("block_size", [1, 3, 8])
@pytest.mark.parametrize("block_name", ["default", "reordered_norm"])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_rms_cache_lifetime_with_reference_operator(
    monkeypatch, block_size, block_name, checkpoint
):
    """Exercise cache scheduling against independently recomputed source statistics.

    The CPU reference replaces only the CUDA operator; this verifies cache
    invalidation and checkpoint boundaries, not the Triton implementation.
    """
    import lobotomy.modeling.nn.attention_residual as module_impl

    cache_depths = []

    def reference_operator(
        values,
        query,
        key_scale,
        eps,
        checkpoint_level,
        *,
        cached_rms=None,
        output_weight=None,
        output_bias=None,
        norm_eps=None,
    ):
        del checkpoint_level
        work = torch.stack(values).float()
        rstd = torch.rsqrt(work.square().mean(-1) + eps)
        if cached_rms is not None:
            torch.testing.assert_close(cached_rms, rstd[: cached_rms.shape[0]])
            assert not cached_rms.requires_grad
        cache_depths.append(0 if cached_rms is None else cached_rms.shape[0])
        logits = (work * (key_scale.float() * query.float())).sum(-1) * rstd
        output = (logits.softmax(0).unsqueeze(-1) * work).sum(0).to(values[0].dtype)
        if norm_eps is not None:
            normed = output.float()
            normed = normed * torch.rsqrt(normed.square().mean(-1, keepdim=True) + norm_eps)
            if output_weight is not None:
                normed = output_weight.float() * normed
            if output_bias is not None:
                normed = normed + output_bias.float()
            output = normed.to(output.dtype)
        return output, rstd.detach()

    monkeypatch.setattr(module_impl, "attention_residual_fla_optimized", reference_operator)
    monkeypatch.setattr(
        AttentionResidual,
        "_can_use_fla_sources",
        lambda self, sources: self.fla_fuse_norm or self.fla_reuse_rms,
    )
    torch.manual_seed(123)
    config = make_config(block_size, block_name)
    config.residual_dtype = DType.bfloat16
    config.attention_residual.backend = "fla"
    reference = config.build()
    reference.init_weights()
    with torch.no_grad():
        for module in reference.modules():
            if isinstance(module, AttentionResidual):
                module.query.normal_(std=0.2)
                module.key_scale.uniform_(0.5, 1.5)
    config.attention_residual = AttentionResidualConfig(
        block_size=block_size,
        backend="fla",
        fla_fuse_norm=True,
        fla_reuse_rms=True,
    )
    model = config.build()
    model.load_state_dict(reference.state_dict())
    if checkpoint:
        model.apply_activation_checkpointing(mode=TransformerActivationCheckpointingMode.full)
    for batch, length in [(2, 5), (3, 7)]:
        cache_depths.clear()
        inputs = torch.randint(0, config.vocab_size, (batch, length))
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual, expected = model(inputs), reference(inputs)
        torch.testing.assert_close(actual, expected)
        assert cache_depths[0] == 0
        assert max(cache_depths) > 0
        actual.float().square().mean().backward()
        expected.float().square().mean().backward()
        for param, reference_param in zip(model.parameters(), reference.parameters(), strict=False):
            torch.testing.assert_close(param.grad, reference_param.grad)


@pytest.mark.parametrize("checkpoint_level", [0, 1])
@pytest.mark.parametrize("fuse_norm", [False, True])
def test_optimized_symbolic_autograd(checkpoint_level, fuse_norm):
    from torch.fx.experimental.proxy_tensor import make_fx

    from lobotomy.modeling.nn._attention_residual_fla import attention_residual_fla_optimized

    def forward_backward(a, b, query, scale, weight, bias):
        output, cache = attention_residual_fla_optimized(
            (a, b),
            query,
            scale,
            1e-6,
            checkpoint_level,
            output_weight=weight if fuse_norm else None,
            output_bias=bias if fuse_norm else None,
            norm_eps=1e-5 if fuse_norm else None,
        )
        second, _ = attention_residual_fla_optimized(
            (a, b),
            query,
            scale,
            1e-6,
            checkpoint_level,
            cached_rms=cache,
        )
        params = (a, b, query, scale, weight, bias) if fuse_norm else (a, b, query, scale)
        return output, second, *torch.autograd.grad((output + second).sum(), params)

    source = torch.empty(2, 3, 193, dtype=torch.bfloat16, requires_grad=True)
    param = torch.empty(193, requires_grad=True)
    graph = make_fx(forward_backward, tracing_mode="symbolic")(
        source,
        torch.empty_like(source, requires_grad=True),
        param,
        torch.empty_like(param, requires_grad=True),
        torch.empty_like(param, requires_grad=True),
        torch.empty_like(param, requires_grad=True),
    )
    targets = [node.target for node in graph.graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.lobotomy.attention_residual_fla_optimized_forward.default) == 2
    assert targets.count(torch.ops.lobotomy.attention_residual_fla_optimized_backward.default) == 2


@pytest.fixture
def fixed_kernel_configs(monkeypatch):
    """Check kernel math without benchmarking every production tuning configuration."""
    pytest.importorskip("fla.ops.attnres.fused")
    from lobotomy.modeling.kernels.cuda import attention_residual

    for kernel in (
        attention_residual.attnres_fused_norm_fwd_kernel,
        attention_residual.attnres_fused_norm_bwd_kernel,
        attention_residual.attnres_fused_norm_reduce_kernel,
    ):
        monkeypatch.setattr(kernel, "configs", kernel.configs[:1])


@requires_gpu
@pytest.mark.parametrize(
    ("dtype", "parameter_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
        pytest.param(torch.bfloat16, torch.bfloat16, id="native_bf16"),
    ],
)
@pytest.mark.parametrize(("depth", "width"), [(1, 128), (5, 193)])
@pytest.mark.parametrize("checkpoint_level", [0, 1])
@pytest.mark.parametrize(("affine", "bias"), [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize("reuse_rms", [False, True])
def test_optimized_cuda_outputs_and_gradients(
    fixed_kernel_configs,
    dtype,
    parameter_dtype,
    depth,
    width,
    checkpoint_level,
    affine,
    bias,
    reuse_rms,
):
    pytest.importorskip("fla.ops.attnres.fused")
    from lobotomy.modeling.nn._attention_residual_fla import attention_residual_fla_optimized

    torch.manual_seed(123)
    module = AttentionResidual(width, backend="fla", dtype=parameter_dtype).cuda()
    norm = RMSNorm(
        size=width, eps=3e-4, elementwise_affine=affine, bias=bias, dtype=parameter_dtype
    ).cuda()
    with torch.no_grad():
        module.query.normal_(std=0.2)
        module.key_scale.uniform_(0.5, 1.5)
        if affine:
            norm.weight.uniform_(0.5, 1.5)
        if bias:
            norm.bias.normal_(std=0.1)
    reference = deepcopy(module)
    reference.backend = "torch"
    reference_norm = deepcopy(norm)
    values = torch.randn(depth, 1, 3, width, device="cuda", dtype=dtype)
    values[:, 0, 0] *= 1e-5
    values.requires_grad_()
    sources = tuple(values.unbind())
    cache = None
    if reuse_rms:
        _, cache = attention_residual_fla_optimized(
            sources[:3], module.query, module.key_scale, module.eps, checkpoint_level
        )
    actual, rstd = attention_residual_fla_optimized(
        sources,
        module.query,
        module.key_scale,
        module.eps,
        checkpoint_level,
        cached_rms=cache,
        output_weight=norm.weight,
        output_bias=norm.bias,
        norm_eps=norm.eps,
    )
    expected = reference_norm(reference(values))
    torch.testing.assert_close(rstd, torch.rsqrt(values.float().square().mean(-1) + module.eps))
    assert not rstd.requires_grad
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(
        actual, (values, *module.parameters(), *norm.parameters()), grad
    )
    expected_grads = torch.autograd.grad(
        expected, (values, *reference.parameters(), *reference_norm.parameters()), grad
    )
    tolerance = (
        {"atol": 4e-4, "rtol": 4e-4} if dtype == torch.float32 else {"atol": 0.03, "rtol": 0.03}
    )
    torch.testing.assert_close(actual, expected, **tolerance)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=False):
        torch.testing.assert_close(actual_grad, expected_grad, **tolerance)


@requires_gpu
@pytest.mark.parametrize("checkpoint_level", [0, 1])
def test_optimized_cuda_registration(fixed_kernel_configs, checkpoint_level):
    pytest.importorskip("fla.ops.attnres.fused")
    from lobotomy.modeling.nn._attention_residual_fla import _optimized_forward

    values = [
        torch.randn(1, 3, 193, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(5)
    ]
    query = torch.randn(193, device="cuda", requires_grad=True)
    scale = torch.ones_like(query, requires_grad=True)
    weight = torch.randn_like(query, requires_grad=True)
    bias = torch.randn_like(query, requires_grad=True)
    cache = torch.empty((0, 1, 3), device="cuda", dtype=torch.float32)
    torch.library.opcheck(
        _optimized_forward,
        (values, query, scale, cache, weight, bias, 1e-6, 1e-5, checkpoint_level),
    )
