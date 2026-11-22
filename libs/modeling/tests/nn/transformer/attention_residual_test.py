from copy import deepcopy

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention import AttentionConfig
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.layer_norm import LayerNormConfig, LayerNormType
from lobotomy.modeling.nn.lm_head import LMHeadConfig
from lobotomy.modeling.nn.transformer import (
    AttentionResidual,
    AttentionResidualConfig,
    TransformerActivationCheckpointingMode,
    TransformerBlockConfig,
    TransformerConfig,
)
from lobotomy.modeling.testing import GPU_MARKS, requires_gpu
from lobotomy.runtime.dtypes import DType


def make_config(block_size, block_name="default"):
    return TransformerConfig(
        d_model=16,
        vocab_size=32,
        n_layers=3,
        block=TransformerBlockConfig(
            name=block_name,
            sequence_mixer=AttentionConfig(n_heads=2),
            feed_forward=FeedForwardConfig(hidden_size=32),
            layer_norm=LayerNormConfig(name=LayerNormType.rms),
        ),
        lm_head=LMHeadConfig(layer_norm=LayerNormConfig(name=LayerNormType.rms)),
        attention_residual=AttentionResidualConfig(block_size=block_size),
    )


def reference_mix(module, sources):
    dtype = torch.stack(sources).dtype
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    sources = [v.to(work_dtype) for v in sources]
    scores = torch.stack(
        [
            (
                (v / (v.square().mean(-1, keepdim=True) + module.eps).sqrt())
                * module.key_scale
                * module.query
            ).sum(-1)
            for v in sources
        ]
    )
    weights = scores.softmax(0)
    return sum(w.unsqueeze(-1) * v for w, v in zip(weights, sources, strict=False)).to(dtype)


def reference_forward(model, inputs, block_size, block_name):
    sources = [model.embeddings(inputs)]
    if model.residual_dtype is not None:
        sources = [v.to(model.residual_dtype) for v in sources]
    for i, block in enumerate(model.blocks.values()):
        for j, mix, norm, res in (
            (0, block.attention, block.attention_norm, block.attention_residual),
            (1, block.feed_forward, block.feed_forward_norm, block.feed_forward_residual),
        ):
            h = reference_mix(res, sources)
            output = norm(mix(h)) if block_name == "reordered_norm" else mix(norm(h))
            if model.residual_dtype is not None:
                output = output.to(model.residual_dtype)
            if (2 * i + j) % block_size == 0:
                sources.append(output)
            else:
                sources[-1] = sources[-1] + output
            # The history has a common promoted dtype, including the active block.
            sources = list(torch.stack(sources).unbind())
    return model.lm_head(reference_mix(model.final_attention_residual, sources))


@pytest.mark.parametrize("block_size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("block_name", ["default", "reordered_norm"])
def test_model_reference_and_checkpoint(block_size, block_name):
    torch.manual_seed(123)
    config = make_config(block_size, block_name)
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    assert (
        config.num_params == config.num_active_params == sum(p.numel() for p in model.parameters())
    )
    for module in model.modules():
        if isinstance(module, AttentionResidual):
            assert torch.count_nonzero(module.query) == 0
            with torch.no_grad():
                module.query.normal_(std=0.2)
    inputs = torch.randint(0, 32, (2, 5))
    expected = reference_forward(model, inputs, block_size, block_name)
    actual = model(inputs)
    torch.testing.assert_close(actual, expected)
    expected_grads = torch.autograd.grad(expected.square().mean(), tuple(model.parameters()))
    checkpointed = deepcopy(model)
    checkpointed.apply_activation_checkpointing(mode=TransformerActivationCheckpointingMode.full)
    actual.square().mean().backward()
    other = checkpointed(inputs)
    other.square().mean().backward()
    torch.testing.assert_close(actual, other)
    for p, q, expected_grad in zip(
        model.parameters(), checkpointed.parameters(), expected_grads, strict=False
    ):
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        torch.testing.assert_close(p.grad, q.grad)
        torch.testing.assert_close(p.grad, expected_grad, atol=5e-5, rtol=1e-4)
    torch.testing.assert_close(model(inputs), actual)
    restored = config.build()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(inputs), actual)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_uniform_and_normalized_keys(dtype):
    module = AttentionResidual(4)
    sources = tuple(torch.randn(2, 3, 4, dtype=dtype) for _ in range(3))
    torch.testing.assert_close(module(sources), torch.stack(sources).float().mean(0).to(dtype))
    with torch.no_grad():
        module.query.fill_(0.4)
    torch.testing.assert_close(
        module(sources).float(),
        reference_mix(module, tuple(v.float() for v in sources)),
        atol=0.01,
        rtol=0.01,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=GPU_MARKS)])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(("depth", "width"), [(1, 7), (5, 193)])
def test_mix_outputs_and_all_gradients(device, dtype, depth, width):
    """Factoring preserves the normalized-key attention equation and its derivatives."""
    torch.manual_seed(123)
    module = AttentionResidual(width).to(device=device)
    if dtype == torch.float64:
        module = module.double()
    with torch.no_grad():
        module.query.normal_(std=0.2)
        module.key_scale.uniform_(0.5, 1.5)
    values = torch.randn(depth, 2, 3, width, device=device, dtype=dtype)
    # Exercise epsilon-dominated normalization as well as ordinary sources.
    values[:, 0, 0] *= 1e-5
    values.requires_grad_()
    differentiable = (values, module.query, module.key_scale)
    actual = module(values)

    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    expected = reference_mix(module, [v.to(work_dtype) for v in values.unbind()]).to(dtype)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, differentiable, grad)
    expected_grads = torch.autograd.grad(expected, differentiable, grad)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=False):
        # The FP32 parameter gradients sum over tokens and hidden dimensions;
        # factoring changes their reduction order. Keep low-precision and FP64
        # comparisons at their dtype defaults.
        tolerance = {"atol": 5e-5, "rtol": 3e-5} if actual_grad.dtype == torch.float32 else {}
        torch.testing.assert_close(actual_grad, expected_grad, **tolerance)


def test_mix_gradcheck_including_parameters():
    module = AttentionResidual(3).double()
    values = torch.randn(2, 1, 2, 3, dtype=torch.float64, requires_grad=True)
    query = torch.randn(3, dtype=torch.float64, requires_grad=True)
    scale = torch.randn(3, dtype=torch.float64, requires_grad=True)

    def mix(values, query, scale):
        return torch.func.functional_call(
            module,
            {"query": query, "key_scale": scale},
            (values,),
        )

    assert torch.autograd.gradcheck(mix, (values, query, scale))


@requires_gpu
@pytest.mark.cpu_intensive
def test_inductor_mix_dynamic_depth_and_gradients():
    """Exercise generated CUDA forward/backward kernels across source depths."""
    torch.manual_seed(123)
    module = AttentionResidual(193).cuda()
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
            differentiable = (values, module.query, module.key_scale)
            actual_grads = torch.autograd.grad(actual, differentiable, grad)
            expected_grads = torch.autograd.grad(expected, differentiable, grad)
            for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=False):
                tolerance = (
                    {"atol": 2e-4, "rtol": 1e-4} if actual_grad.dtype == torch.float32 else {}
                )
                torch.testing.assert_close(actual_grad, expected_grad, **tolerance)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("block_size", [1, 3, 4, 8])
@pytest.mark.parametrize("block_name", ["default", "reordered_norm"])
@pytest.mark.parametrize("residual_dtype", [None, DType.bfloat16])
def test_autocast_preserves_residual_precision(block_size, block_name, residual_dtype):
    torch.manual_seed(123)
    config = make_config(block_size, block_name)
    config.residual_dtype = residual_dtype
    model = config.build()
    model.init_weights()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, AttentionResidual):
                module.query.normal_(std=0.2)
    inputs = torch.randint(0, 32, (2, 5))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = reference_forward(model, inputs, block_size, block_name)
        actual = model(inputs)
    # BF16 rounding at each branch can amplify small FP32 reduction differences.
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=0.016)
    expected_grads = torch.autograd.grad(
        expected.float().square().mean(), tuple(model.parameters())
    )
    actual_grads = torch.autograd.grad(actual.float().square().mean(), tuple(model.parameters()))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=False):
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-5, rtol=0.02)


@pytest.mark.parametrize("block_size", [0, -1, 1.5, True])
def test_invalid_block_size(block_size):
    with pytest.raises(OLMoConfigurationError):
        AttentionResidualConfig(block_size=block_size)


def test_config_roundtrip_and_parallel_guards():
    config = make_config(3)
    restored = TransformerConfig.from_dict(config.as_config_dict())
    assert restored.attention_residual == config.attention_residual
    model = restored.build()
    with pytest.raises(NotImplementedError, match="pipeline"):
        model.apply_pp(None)
    with pytest.raises(NotImplementedError, match="tensor"):
        model.apply_tp(None)


@pytest.mark.parametrize("name", ["peri_norm", "default_scaled"])
def test_unsupported_blocks(name):
    config = make_config(2)
    config.block.name = name
    with pytest.raises(OLMoConfigurationError, match="pre-norm"):
        config.build()


def test_gradcheck():
    module = AttentionResidual(3).double()
    with torch.no_grad():
        module.query.normal_()
    sources = tuple(torch.randn(1, 2, 3, dtype=torch.float64, requires_grad=True) for _ in range(3))
    assert torch.autograd.gradcheck(lambda *args: module(args), sources)


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("block_name", ["default", "reordered_norm"])
def test_training_loss_with_dropout(checkpoint, block_name):
    config = make_config(3, block_name)
    config.block.dropout = 0.1
    model = config.build()
    model.init_weights()
    if checkpoint:
        model.apply_activation_checkpointing(mode=TransformerActivationCheckpointingMode.full)
    inputs = torch.randint(0, 32, (2, 5))
    output = model(inputs, labels=inputs)
    output.loss.backward()
    assert torch.isfinite(output.loss)
    assert model.final_attention_residual.query.grad.abs().sum() > 0


@pytest.mark.parametrize("block_name", ["default", "reordered_norm"])
def test_compiled_block(block_name):
    model = make_config(3, block_name).build()
    model.init_weights()
    inputs = torch.randint(0, 32, (2, 5))
    expected = model(inputs)
    for block in model.blocks.values():
        block.compile(backend="eager", fullgraph=True)
    actual = model(inputs)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()


def test_disabled_matches_standard_blocks():
    config = make_config(1)
    config.attention_residual = None
    model = config.build()
    model.init_weights()
    inputs = torch.randint(0, 32, (2, 5))
    h = model.embeddings(inputs)
    for block in model.blocks.values():
        h = h + block.attention(block.attention_norm(h))
        h = h + block.feed_forward(block.feed_forward_norm(h))
    torch.testing.assert_close(model(inputs), model.lm_head(h))
    assert not any("attention_residual" in name for name in model.state_dict())


@pytest.mark.parametrize("block_size", [1, 3, 4])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_compiled_depth_reuses_graphs(monkeypatch, block_size, checkpoint):
    # A shallow model never exceeded Dynamo's per-code-object cache limit, so it
    # missed the tuple-length specialization that disabled compilation at depth.
    torch.compiler.reset()
    config = make_config(block_size, "reordered_norm")
    config.n_layers = 24
    model = config.build()
    model.init_weights()
    reference = deepcopy(model)
    graphs = []
    compile_fn = torch.compile

    def backend(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    def compile_for_test(fn, **kwargs):
        kwargs.pop("mode", None)
        return compile_fn(fn, backend=backend, **kwargs)

    monkeypatch.setattr(torch, "compile", compile_for_test)
    if checkpoint:
        model.apply_activation_checkpointing(mode=TransformerActivationCheckpointingMode.full)
    try:
        with torch._dynamo.config.patch(fail_on_recompile_limit_hit=True):
            model.apply_compile()
            warm_graphs = None
            for batch, sequence in [(2, 5), (3, 7), (2, 5)]:
                model.zero_grad(set_to_none=True)
                reference.zero_grad(set_to_none=True)
                inputs = torch.randint(0, 32, (batch, sequence))
                actual, expected = model(inputs), reference(inputs)
                torch.testing.assert_close(actual, expected)
                actual.square().mean().backward()
                expected.square().mean().backward()
                for p, q in zip(model.parameters(), reference.parameters(), strict=False):
                    torch.testing.assert_close(p.grad, q.grad)
                if warm_graphs is None:
                    warm_graphs = len(graphs)
                else:
                    assert len(graphs) == warm_graphs
            # Singleton depth and residual block boundaries need a few variants,
            # but graph count must not grow with transformer depth.
            assert len(graphs) < 8
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("backend", ["torch", "fla"])
def test_native_bf16_model_gradients(backend):
    """Keep native parameters and gradients in BF16, including depth attention."""
    config = make_config(3)
    config = config.merge(
        [
            f"{path}=bfloat16"
            for path in (
                "dtype",
                "block.sequence_mixer.dtype",
                "block.feed_forward.dtype",
                "block.layer_norm.dtype",
                "lm_head.dtype",
                "lm_head.layer_norm.dtype",
            )
        ]
    )
    config.attention_residual.backend = backend
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    inputs = torch.randint(0, config.vocab_size, (2, 5))
    loss = model(inputs).float().square().mean()
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert parameter.grad.dtype == torch.bfloat16
        assert torch.isfinite(parameter.grad).all()
