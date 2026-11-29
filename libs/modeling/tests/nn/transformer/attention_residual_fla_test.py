"""FLA backend configuration, abstract tracing, and CUDA numerical parity."""

from copy import deepcopy

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention_residual import AttentionResidual, AttentionResidualConfig
from lobotomy.modeling.nn.transformer import (
    TransformerActivationCheckpointingMode,
    TransformerConfig,
)
from lobotomy.modeling.testing import requires_gpu
from lobotomy.runtime.dtypes import DType

from .attention_residual_test import make_config


@pytest.mark.parametrize(
    "overrides",
    [
        {"backend": "unknown"},
        {"fla_checkpoint_level": -1},
        {"fla_checkpoint_level": 2},
        {"fla_checkpoint_level": True},
        {"fla_checkpoint_level": 1.0},
    ],
)
def test_invalid_fla_config(overrides):
    with pytest.raises(OLMoConfigurationError):
        AttentionResidualConfig(**overrides)


@pytest.mark.parametrize("checkpoint_level", [0, 1])
def test_fla_config_and_checkpoint_compatibility(checkpoint_level):
    config = make_config(3)
    reference = config.build()
    reference.init_weights()
    config = config.merge(
        [
            "attention_residual.backend=fla",
            f"attention_residual.fla_checkpoint_level={checkpoint_level}",
        ]
    )
    restored = TransformerConfig.from_dict(config.as_config_dict())
    assert restored.attention_residual == config.attention_residual
    model = restored.build()
    model.load_state_dict(reference.state_dict(), strict=True)
    for module in model.modules():
        if isinstance(module, AttentionResidual):
            assert module.backend == "fla"
            assert module.fla_checkpoint_level == checkpoint_level
    inputs = torch.randint(0, config.vocab_size, (2, 5))
    # CPU models work without importing the optional CUDA dependency.
    torch.testing.assert_close(model(inputs), reference(inputs))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_fla_cpu_fallback(dtype):
    module = AttentionResidual(7, backend="fla")
    if dtype == torch.float64:
        module.double()
    with torch.no_grad():
        module.query.normal_(std=0.2)
    values = torch.randn(3, 2, 5, 7, dtype=dtype, requires_grad=True)
    reference = deepcopy(module)
    reference.backend = "torch"
    actual, expected = module(values), reference(values)
    differentiable = (values, module.query, module.key_scale)
    actual_grads = torch.autograd.grad(actual.sum(), differentiable)
    expected_grads = torch.autograd.grad(
        expected.sum(), (values, reference.query, reference.key_scale)
    )
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=False):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("checkpoint_level", [0, 1])
def test_fla_symbolic_forward_backward(checkpoint_level):
    """Trace dynamic metadata and autograd without installing or executing FLA."""
    from torch.fx.experimental.proxy_tensor import make_fx

    from lobotomy.modeling.nn._attention_residual_fla import attention_residual_fla

    def forward_backward(values, query, scale):
        output = attention_residual_fla(values, query, scale, 1e-6, checkpoint_level)
        return (output, *torch.autograd.grad(output.sum(), (values, query, scale)))

    values = torch.empty(5, 2, 3, 193, dtype=torch.bfloat16, requires_grad=True)
    query = torch.empty(193, requires_grad=True)
    scale = torch.empty_like(query, requires_grad=True)
    graph = make_fx(forward_backward, tracing_mode="symbolic")(values, query, scale)
    targets = {node.target for node in graph.graph.nodes if node.op == "call_function"}
    assert torch.ops.lobotomy.modeling.attention_residual_fla_forward.default in targets
    assert torch.ops.lobotomy.modeling.attention_residual_fla_backward.default in targets
    forward_node = next(
        node
        for node in graph.graph.nodes
        if node.target == torch.ops.lobotomy.modeling.attention_residual_fla_forward.default
    )
    assert forward_node.meta["val"][1].dtype == (
        torch.float32 if checkpoint_level == 0 else values.dtype
    )
    output_node = next(node for node in graph.graph.nodes if node.op == "output")
    shapes = [node.meta["val"].shape for node in output_node.args[0]]
    assert shapes == [values.shape[1:], values.shape, query.shape, scale.shape]


def test_fla_rejects_mismatched_inputs():
    """Reject unsafe kernel inputs before importing FLA or dereferencing pointers."""
    from lobotomy.modeling.nn._attention_residual_fla import attention_residual_fla

    values = torch.empty(3, 1, 2, 7)
    with pytest.raises(ValueError, match="hidden size"):
        attention_residual_fla(values, torch.empty(8), torch.empty(8), 1e-6, 1)
    with pytest.raises(ValueError, match="same device"):
        attention_residual_fla(values, torch.empty(7, device="meta"), torch.empty(7), 1e-6, 1)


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
@pytest.mark.parametrize("zero_query", [False, True])
@pytest.mark.parametrize("separate_sources", [False, True])
def test_fla_cuda_outputs_and_gradients(
    dtype, parameter_dtype, depth, width, checkpoint_level, zero_query, separate_sources
):
    pytest.importorskip("fla.ops.attnres.fused")
    torch.manual_seed(123)
    module = AttentionResidual(
        width, backend="fla", fla_checkpoint_level=checkpoint_level, dtype=parameter_dtype
    ).cuda()
    with torch.no_grad():
        if not zero_query:
            module.query.normal_(std=0.2)
        module.key_scale.uniform_(0.5, 1.5)
    reference = deepcopy(module)
    reference.backend = "torch"
    # Odd dimensions and token counts exercise unaligned depth-slice pointers.
    values = torch.randn(depth, 1, 3, width, device="cuda", dtype=dtype)
    values[:, 0, 0] *= 1e-5
    values.requires_grad_()
    actual = module(tuple(values.unbind(0)) if separate_sources else values)
    expected = reference(values)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (values, module.query, module.key_scale), grad)
    expected_grads = torch.autograd.grad(
        expected, (values, reference.query, reference.key_scale), grad
    )
    tolerance = (
        {"atol": 3e-4, "rtol": 3e-4}
        if dtype == torch.float32
        else {
            "atol": 0.02,
            "rtol": 0.02,
        }
    )
    torch.testing.assert_close(actual, expected, **tolerance)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=False):
        grad_tolerance = (
            {"atol": 3e-4, "rtol": 3e-4} if actual_grad.dtype == torch.float32 else tolerance
        )
        torch.testing.assert_close(actual_grad, expected_grad, **grad_tolerance)


@requires_gpu
@pytest.mark.parametrize("checkpoint_level", [0, 1])
def test_fla_cuda_custom_op_registration(checkpoint_level):
    pytest.importorskip("fla.ops.attnres.fused")
    from lobotomy.modeling.nn._attention_residual_fla import _forward

    values = torch.randn(5, 1, 3, 193, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    query = torch.randn(193, device="cuda", requires_grad=True)
    scale = torch.ones_like(query, requires_grad=True)
    torch.library.opcheck(_forward, (values, query, scale, 1e-6, checkpoint_level))


@requires_gpu
@pytest.mark.parametrize("checkpoint_level", [0, 1])
def test_fla_cuda_separate_sources_registration(checkpoint_level):
    pytest.importorskip("fla.ops.attnres.fused")
    from lobotomy.modeling.nn._attention_residual_fla import _sources_forward

    values = [
        torch.randn(1, 3, 193, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(5)
    ]
    query = torch.randn(193, device="cuda", requires_grad=True)
    scale = torch.ones_like(query, requires_grad=True)
    torch.library.opcheck(_sources_forward, (values, query, scale, 1e-6, checkpoint_level))


@requires_gpu
def test_fla_cuda_fp64_fallback():
    module = AttentionResidual(3, backend="fla").cuda().double()
    values = torch.randn(2, 1, 2, 3, device="cuda", dtype=torch.float64, requires_grad=True)
    # The fallback retains higher-order derivatives and requires no FLA installation.
    assert torch.autograd.gradcheck(module, (values,))


@requires_gpu
@pytest.mark.parametrize("checkpoint_level", [0, 1])
@pytest.mark.cpu_intensive
def test_fla_cuda_compile_dynamic_depth(checkpoint_level):
    pytest.importorskip("fla.ops.attnres.fused")
    torch.manual_seed(123)
    module = AttentionResidual(193, backend="fla", fla_checkpoint_level=checkpoint_level).cuda()
    with torch.no_grad():
        module.query.normal_(std=0.2)
    compiled = torch.compile(module, fullgraph=True, dynamic=True)
    try:
        for depth, batch in [(2, 2), (5, 3), (9, 2)]:
            values = torch.randn(
                depth, batch, 7, 193, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            actual, expected = compiled(values), module(values)
            torch.testing.assert_close(actual, expected)
            grad = torch.randn_like(actual)
            params = (values, module.query, module.key_scale)
            for actual_grad, expected_grad in zip(
                torch.autograd.grad(actual, params, grad),
                torch.autograd.grad(expected, params, grad),
                strict=False,
            ):
                torch.testing.assert_close(actual_grad, expected_grad)
    finally:
        torch.compiler.reset()


@requires_gpu
@pytest.mark.parametrize("block_size", [1, 3])
@pytest.mark.parametrize("block_name", ["default", "reordered_norm"])
@pytest.mark.parametrize(
    "compile_model", [False, pytest.param(True, marks=pytest.mark.cpu_intensive)]
)
@pytest.mark.parametrize("dtype", [DType.float32, DType.bfloat16])
@pytest.mark.parametrize(
    "optimized", [pytest.param(False, id="baseline"), pytest.param(True, id="optimized")]
)
def test_fla_cuda_model_checkpointing(block_size, block_name, compile_model, dtype, optimized):
    """Compare gradient RMS, including BF16 bias reductions that cancel near zero."""
    pytest.importorskip("fla.ops.attnres.fused")
    torch.manual_seed(123)
    config = make_config(block_size, block_name)
    config.residual_dtype = dtype
    reference = config.build(init_device="meta")
    reference.init_weights(device=torch.device("cuda"))
    with torch.no_grad():
        for module in reference.modules():
            if isinstance(module, AttentionResidual):
                module.query.normal_(std=0.2)
    config.attention_residual.backend = "fla"
    config.attention_residual.fla_fuse_norm = optimized
    config.attention_residual.fla_reuse_rms = optimized
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cuda"))
    model.load_state_dict(reference.state_dict())
    model.apply_activation_checkpointing(mode=TransformerActivationCheckpointingMode.full)
    if compile_model:
        model.apply_compile()
        reference.apply_compile()
    try:
        for batch, seq_len in [(2, 5), (3, 7)]:
            inputs = torch.randint(0, config.vocab_size, (batch, seq_len), device="cuda")
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == DType.bfloat16):
                actual, expected = model(inputs), reference(inputs)
            tolerance = (
                {"atol": 0.01, "rtol": 0.02}
                if dtype == DType.bfloat16
                else {"atol": 3e-5, "rtol": 3e-4}
            )
            torch.testing.assert_close(actual, expected, **tolerance)
            actual.float().square().mean().backward()
            expected.float().square().mean().backward()
            for (name, param), reference_param in zip(
                model.named_parameters(), reference.parameters(), strict=False
            ):
                assert param.grad is not None
                assert torch.isfinite(param.grad).all()
                grad_rms_error = (
                    (param.grad.float() - reference_param.grad.float()).square().mean().sqrt()
                )
                reference_rms = reference_param.grad.float().square().mean().sqrt()
                abs_tol, rel_tol = (1e-6, 0.04) if dtype == DType.bfloat16 else (1e-7, 3e-4)
                torch.testing.assert_close(
                    grad_rms_error,
                    torch.zeros_like(grad_rms_error),
                    atol=abs_tol + rel_tol * reference_rms.item(),
                    rtol=0,
                    msg=lambda message, name=name, batch=batch, seq_len=seq_len: (
                        f"{name}, shape=({batch}, {seq_len}):\n{message}"
                    ),
                )
    finally:
        if compile_model:
            torch.compiler.reset()
