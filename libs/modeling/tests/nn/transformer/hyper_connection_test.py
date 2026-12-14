from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.feed_forward import (
    ActivationFunction,
    FeedForwardConfig,
    FeedForwardType,
)
from lobotomy.modeling.nn.hyper_connection import (
    HyperConnection,
    HyperConnectionConfig,
    HyperGateConfig,
    HyperMixerConfig,
    StreamRead,
)
from lobotomy.modeling.nn.hyper_connection.gate import HyperGate
from lobotomy.modeling.nn.transformer import (
    LoopConfig,
    SigmoidResidualGateConfig,
    TransformerConfig,
    TransformerType,
)
from lobotomy.modeling.testing import requires_gpu, requires_npu
from lobotomy.runtime.accelerator import resolve


@requires_npu
@pytest.mark.parametrize("activation", ["sigmoid", "sigmoid_x2"])
def test_compiled_npu_scalar_gate_matches_eager(activation):
    torch.manual_seed(42)
    gate = HyperGate(
        1024,
        4,
        HyperGateConfig(activation=activation),
        role="write",
        index=0,
        device="npu",
        dtype=torch.bfloat16,
    )
    # A projection shared by the read and write gates gives each gate a strided view.
    logits = torch.randn(2, 2048, 8, device="npu", dtype=torch.bfloat16)[..., :4].unsqueeze(-1)
    logits.requires_grad_()
    dout = torch.randn_like(logits)
    expected = gate._activate(logits)
    (expected_grad,) = torch.autograd.grad(expected, logits, dout)

    resolve(logits.device).configure_compile()
    actual = torch.compile(gate._activate, fullgraph=True)(logits)
    (actual_grad,) = torch.autograd.grad(actual, logits, dout)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=1e-2)


def residual_connection_parameters(model):
    """The parameters that a block's hyperconnections and the final read own."""
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if ".attention_residual_stream." in name
        or ".feed_forward_residual_stream." in name
        or name.startswith("final_stream_read.")
    }


@pytest.mark.parametrize(
    ("read_granularity", "write_granularity"),
    [("scalar", "elementwise"), ("elementwise", "scalar")],
)
@pytest.mark.parametrize(
    ("generator", "context"),
    [("static", "all_streams"), ("linear", "per_stream"), ("low_rank_mlp", "all_streams")],
)
@pytest.mark.parametrize(
    ("mixer", "mixer_context"),
    [
        ("identity", "all_streams"),
        ("unconstrained", "per_stream"),
        ("unconstrained", "all_streams"),
    ],
)
def test_composition_forward_backward(
    read_granularity, write_granularity, generator, context, mixer, mixer_context
):
    config = HyperConnectionConfig(
        streams=3,
        read=HyperGateConfig(granularity=read_granularity, generator=generator, context=context),
        write=HyperGateConfig(
            granularity=write_granularity,
            generator=generator,
            context=context,
            activation="sigmoid_x2",
        ),
        mixer=HyperMixerConfig(kind=mixer, context=mixer_context),
    )
    module = HyperConnection(8, config)
    assert config.num_params(8) == sum(p.numel() for p in module.parameters())
    x = torch.randn(2, 4, 24, requires_grad=True)
    output = torch.randn(2, 4, 8, requires_grad=True)
    mixed, handle = module.read(x)
    actual = module.update(x, output, handle)
    streams = x.unflatten(-1, (3, 8))
    normed = F.rms_norm(x, (24,), eps=config.eps).unflatten(-1, (3, 8))
    expected_read = torch.stack(
        [module.read_gate(normed)[..., i, :] * streams[..., i, :] for i in range(3)], -2
    ).sum(-2)
    torch.testing.assert_close(mixed, expected_read)
    expected_state = (
        streams
        if handle.matrix is None
        else torch.einsum("...ij,...id->...jd", handle.matrix.expand(2, 4, 3, 3), streams)
    )
    expected = (expected_state + handle.gate * output.unsqueeze(-2)).flatten(-2)
    torch.testing.assert_close(actual, expected)
    (mixed.square().mean() + actual.square().mean()).backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(output.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


@pytest.mark.parametrize("preset", ["hc", "dhc", "identity_hc"])
def test_model_training_resume_and_parameter_count(preset):
    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        hyper_connection=HyperConnectionConfig.preset(preset),
    )
    model = config.build()
    model.init_weights()
    assert config.num_params == sum(p.numel() for p in model.parameters())
    ids = torch.randint(0, 32, (2, 8))
    logits = model(ids, patch_size=2)
    assert logits.shape == (2, 4, 32)
    logits.square().mean().backward()
    assert all(p.grad is not None for p in residual_connection_parameters(model).values())
    restored = config.build(init_device="meta")
    restored.init_weights(device=torch.device("cpu"))
    restored.load_state_dict(deepcopy(model.state_dict()))
    torch.testing.assert_close(model(ids), restored(ids))


def _looped_hyper_connection_config(preset, *, loop_counts=(1, 2), residual_gate=None):
    return TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=4,
        n_heads=2,
        n_kv_heads=1,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        name=TransformerType.looped,
        loop=LoopConfig(
            loop_counts=list(loop_counts),
            num_prelude_blocks=1,
            num_loop_blocks=2,
            num_coda_blocks=1,
            residual_gate=residual_gate,
        ),
        hyper_connection=HyperConnectionConfig.preset(preset),
    )


@pytest.mark.parametrize("preset", ["hc", "dhc", "identity_hc"])
def test_looped_transformer_reuses_hyper_connections_across_iterations(preset):
    """An ungated loop keeps the streams and each unique block's gates across iterations."""
    config = _looped_hyper_connection_config(preset)
    model = config.build()
    model.init_weights(max_seq_len=8)
    assert config.num_params == sum(p.numel() for p in model.parameters())

    ids = torch.randint(0, 32, (2, 8))
    model(ids, labels=ids, num_loops=2).loss.backward()
    assert all(p.grad is not None for p in residual_connection_parameters(model).values())

    # A single loop is structurally identical to a plain transformer over the unique blocks.
    plain = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=4,
        n_heads=2,
        n_kv_heads=1,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        hyper_connection=HyperConnectionConfig.preset(preset),
    ).build()
    plain.init_weights(max_seq_len=8)
    plain.load_state_dict(model.state_dict())
    torch.testing.assert_close(model(ids, num_loops=1), plain(ids))


def test_hyper_connections_reject_loop_residual_gate():
    """The residual gate expects one residual width, so it cannot combine with streams."""
    with pytest.raises(OLMoConfigurationError, match="loop residual gate"):
        _looped_hyper_connection_config("hc", residual_gate=SigmoidResidualGateConfig())


def _hyper_connection_config(preset: str, feed_forward: FeedForwardConfig):
    return TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        hyper_connection=HyperConnectionConfig.preset(preset),
        feed_forward=feed_forward,
    )


@pytest.mark.parametrize("preset", ["gated_residual", "identity_hc"])
def test_ungated_feed_forward_with_hyper_connections(preset):
    """An ungated MLP needs no post-step treatment, so hyperconnections accept it."""
    config = _hyper_connection_config(
        preset,
        FeedForwardConfig(
            hidden_size=32,
            bias=False,
            name=FeedForwardType.ungated,
            activation=ActivationFunction.relu2,
        ),
    )
    model = config.build()
    model.init_weights()
    assert config.num_params == sum(p.numel() for p in model.parameters())
    assert not hasattr(model.blocks["0"].feed_forward, "w3")

    logits = model(torch.randint(0, 32, (2, 8)))
    logits.square().mean().backward()
    feed_forward_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("blocks.0.feed_forward.")
    ]
    assert feed_forward_parameters
    assert all(parameter.grad is not None for parameter in feed_forward_parameters)


def test_doubly_stochastic_rejected():
    with pytest.raises(OLMoConfigurationError, match="not implemented"):
        HyperConnectionConfig(mixer=HyperMixerConfig(kind="doubly_stochastic"))


def test_dhc_matches_original_equations():
    config = HyperConnectionConfig.preset("dhc")
    hc = HyperConnection(8, config, index=2)
    with torch.no_grad():
        for projection in (hc.read_gate.projection, hc.write_gate.projection, hc.mixer_projection):
            projection.weight.normal_()
        hc.read_gate.scale.fill_(0.3)
        hc.write_gate.scale.fill_(0.2)
    residual = torch.randn(2, 4, 32)
    state = residual.unflatten(-1, (4, 8))
    normalized = F.layer_norm(
        state, (8,), hc.gate_layer_norm.weight, hc.gate_layer_norm.bias, config.eps
    )
    read = (
        hc.read_gate.base
        + hc.read_gate.scale * F.linear(normalized, hc.read_gate.projection.weight).tanh()
    )
    write = (
        hc.write_gate.base
        + hc.write_gate.scale * F.linear(normalized, hc.write_gate.projection.weight).tanh()
    )
    matrix = (
        hc.mixer_base + hc.read_gate.scale * F.linear(normalized, hc.mixer_projection.weight).tanh()
    )
    expected_read = (state * read).sum(-2)
    actual_read, handle = hc.read(residual)
    torch.testing.assert_close(actual_read, expected_read)
    torch.testing.assert_close(handle.gate, write)
    torch.testing.assert_close(handle.matrix, matrix)
    output = torch.randn(2, 4, 8)
    expected = (matrix.transpose(-1, -2) @ state + write * output.unsqueeze(-2)).flatten(-2)
    torch.testing.assert_close(hc.update(residual, output, handle), expected)


def test_fp8_exclusions_and_checkpointing():
    from lobotomy.modeling.float8 import AOFloat8LinearRecipe, Float8Config
    from lobotomy.modeling.nn.transformer import TransformerActivationCheckpointingMode

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        hyper_connection=HyperConnectionConfig.preset("dhc"),
    )
    model = config.build()
    model.init_weights()

    class RecordingFloat8Config(Float8Config):
        def apply_float8_linear(self, model, *, modules_to_ignore=None):
            self.ignored = modules_to_ignore

    float8 = RecordingFloat8Config(ao_recipe=AOFloat8LinearRecipe.tensorwise)
    model.apply_fp8(float8)
    for name, module in model.named_modules():
        if isinstance(module, HyperConnection):
            for subname, child in module.named_modules():
                if isinstance(child, torch.nn.Linear):
                    assert f"{name}.{subname}" in float8.ignored
    model.apply_activation_checkpointing(TransformerActivationCheckpointingMode.full)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(torch.randint(0, 32, (2, 8))).float().square().mean()
    loss.backward()
    assert all(p.grad is not None for p in residual_connection_parameters(model).values())


@pytest.mark.parametrize("context", ["per_stream", "all_streams"])
def test_gate_context_controls_cross_stream_influence(context):
    config = HyperConnectionConfig(
        streams=3, read=HyperGateConfig(context=context), gate_norm="per_stream_rms"
    )
    hc = HyperConnection(4, config)
    with torch.no_grad():
        hc.read_gate.projection.weight.fill_(1)
        hc.read_gate.scale.fill_(1)
    state = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
    changed = state.clone()
    changed[:, 1] = torch.tensor([0.0, 1.0, 1.0, 1.0])
    first = hc.read_gate(F.rms_norm(state, (4,), eps=config.eps))
    second = hc.read_gate(F.rms_norm(changed, (4,), eps=config.eps))
    if context == "per_stream":
        torch.testing.assert_close(first[:, 0], second[:, 0])
    else:
        assert not torch.allclose(first[:, 0], second[:, 0])


def test_low_rank_base_plus_tanh_can_learn():
    config = HyperConnectionConfig(
        read=HyperGateConfig(generator="low_rank_mlp", activation="base_plus_tanh")
    )
    hc = HyperConnection(8, config)
    x = torch.randn(2, 4, 32)
    hc.read(x)[0].square().mean().backward()
    assert hc.read_gate.projection.weight.grad.abs().sum() > 0


def test_autocast_preserves_residual_dtype_with_mixing():
    hc = HyperConnection(8, HyperConnectionConfig.preset("dhc"))
    x = torch.randn(2, 4, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed, handle = hc.read(x)
        result = hc.update(x, torch.randn_like(mixed), handle)
    assert result.dtype == x.dtype


@pytest.mark.parametrize("context", ["per_stream", "all_streams"])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize(
    ("read_granularity", "write_granularity"), [("scalar", "scalar"), ("elementwise", "scalar")]
)
def test_combined_projection_matches_separate_forward_and_backward(
    context, autocast, read_granularity, write_granularity
):
    config = HyperConnectionConfig(
        streams=3,
        read=HyperGateConfig(granularity=read_granularity, context=context),
        write=HyperGateConfig(
            granularity=write_granularity, context=context, activation="sigmoid_x2"
        ),
    )
    actual = HyperConnection(8, config)
    with torch.no_grad():
        actual.read_gate.projection.weight.normal_(std=0.3)
        actual.write_gate.projection.weight.normal_(std=0.3)
        actual.read_gate.scale.fill_(0.7)
        actual.write_gate.scale.fill_(0.7)
        actual.read_gate.base.normal_(std=0.2)
        actual.write_gate.base.normal_(std=0.2)
    reference = deepcopy(actual)
    hooks = []
    reference.read_gate.projection.register_forward_hook(lambda *args: hooks.append("read"))
    reference.write_gate.projection.register_forward_hook(lambda *args: hooks.append("write"))
    x = torch.randn(2, 5, 24, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    output = torch.randn(2, 5, 8, requires_grad=True)
    reference_output = output.detach().clone().requires_grad_()

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        mixed, handle = actual.read(x)
        mixed_ref, handle_ref = reference.read(reference_x)
        updated = actual.update(x, output, handle)
        updated_ref = reference.update(reference_x, reference_output, handle_ref)
        (mixed.float().square().mean() + updated.float().square().mean()).backward()
        (mixed_ref.float().square().mean() + updated_ref.float().square().mean()).backward()

    tolerance = {"rtol": 0.03, "atol": 0.001} if autocast else {"rtol": 1e-5, "atol": 1e-6}
    torch.testing.assert_close(mixed, mixed_ref, **tolerance)
    torch.testing.assert_close(handle.gate, handle_ref.gate, **tolerance)
    torch.testing.assert_close(updated, updated_ref, **tolerance)
    torch.testing.assert_close(x.grad, reference_x.grad, **tolerance)
    torch.testing.assert_close(output.grad, reference_output.grad, **tolerance)
    for parameter, reference_parameter in zip(
        actual.parameters(), reference.parameters(), strict=False
    ):
        torch.testing.assert_close(parameter.grad, reference_parameter.grad, **tolerance)
    assert hooks == ["read", "write"]


@pytest.mark.parametrize("autocast", [False, True])
def test_combined_projection_casts_bf16_input_only_without_bf16_autocast(monkeypatch, autocast):
    torch.manual_seed(0)
    hc = HyperConnection(16, HyperConnectionConfig.preset("identity_hc"))
    residual = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    normalized = residual.unflatten(-1, (4, 16)).requires_grad_()
    inputs = (normalized, *hc.parameters())
    linear = F.linear
    input_dtypes = []

    def record(gate_input, weight):
        input_dtypes.append(gate_input.dtype)
        return linear(gate_input, weight)

    monkeypatch.setattr(F, "linear", record)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        actual = hc._read_and_write_gates(residual, normalized)[:2]
        expected = hc._read_and_write_gates(residual, normalized.float())[:2]
    assert input_dtypes == [torch.bfloat16 if autocast else torch.float32, torch.float32]
    grad = tuple(torch.randn_like(gate) for gate in expected)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    for a, b in zip((*actual, *actual_grads), (*expected, *expected_grads), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_static_generators_skip_gate_normalization(monkeypatch):
    config = HyperConnectionConfig.preset("hc")
    module = HyperConnection(8, config)

    def unexpected_normalization(*args, **kwargs):
        raise AssertionError("Static gates do not use normalized inputs")

    monkeypatch.setattr(F, "rms_norm", unexpected_normalization)
    mixed, handle = module.read(torch.randn(2, 5, 32))
    assert mixed.shape == (2, 5, 8)
    assert handle.gate.shape == (4, 1)
    assert handle.matrix.shape == (4, 4)


@pytest.mark.parametrize(
    ("preset", "expected", "expected_without_write"),
    [
        ("hc", {"read_gate.base", "write_gate.base", "mixer_base"}, {"read_gate.base"}),
        (
            "identity_hc",
            {
                "read_gate.base",
                "read_gate.scale",
                "read_gate.projection.weight",
                "write_gate.base",
                "write_gate.scale",
                "write_gate.projection.weight",
            },
            {"read_gate.base", "read_gate.scale", "read_gate.projection.weight"},
        ),
        (
            "dhc",
            {
                "read_gate.base",
                "read_gate.projection.weight",
                "write_gate.base",
                "write_gate.scale",
                "write_gate.projection.weight",
                "mixer_base",
                "mixer_scale",
                "mixer_projection.weight",
                "gate_layer_norm.weight",
                "gate_layer_norm.bias",
            },
            {
                "read_gate.base",
                "read_gate.scale",
                "read_gate.projection.weight",
                "gate_layer_norm.weight",
                "gate_layer_norm.bias",
            },
        ),
        (
            "gated_residual",
            {
                "read_gate.down.weight",
                "read_gate.projection.weight",
                "write_gate.projection.weight",
                "stream_weight",
            },
            {"read_gate.down.weight", "read_gate.projection.weight", "stream_weight"},
        ),
    ],
)
def test_parameter_names_are_stable(preset, expected, expected_without_write):
    """Checkpoint keys are part of the on-disk interface for these presets."""
    config = HyperConnectionConfig.preset(preset)
    names = {name for name, _ in HyperConnection(8, config).named_parameters()}
    assert names == expected
    read_only_names = {name for name, _ in StreamRead(8, config).named_parameters()}
    assert read_only_names == expected_without_write


@requires_gpu
def test_fused_read_alias_only_replaces_the_state_it_read():
    """A handle from one state must not rewrite an update against a different one."""
    torch.manual_seed(17)
    module = HyperConnection(
        8,
        HyperConnectionConfig.preset("identity_hc"),
        init_device="cuda",
        dtype=torch.bfloat16,
    )
    read_from = torch.randn(2, 5, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    other = torch.randn(2, 5, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output = torch.randn(2, 5, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    _, handle = module.read(read_from)
    assert handle.residual is not None
    assert handle.residual.data_ptr() == read_from.data_ptr()

    updated = module.update(other, output, handle)
    expected = (
        other.unflatten(-1, (4, 8)) + (handle.gate * output.unsqueeze(-2)).to(other.dtype)
    ).flatten(-2)
    torch.testing.assert_close(updated, expected)
    updated.sum().backward()
    assert other.grad is not None


def test_legacy_key_translation():
    from lobotomy.modeling.nn.transformer.legacy import current_key, legacy_key

    assert (
        current_key("blocks.0.attention_hc.read.base")
        == "blocks.0.attention_residual_stream.read_gate.base"
    )
    assert (
        current_key("blocks.0.attention_hc.write_gate.base")
        == "blocks.0.attention_residual_stream.write_gate.base"
    )
    assert (
        current_key("final_hyper_connection.read.down.weight")
        == "final_stream_read.read_gate.down.weight"
    )
    assert (
        legacy_key("blocks.0.feed_forward_residual_stream.read_gate.scale")
        == "blocks.0.feed_forward_hc.read.scale"
    )
    assert current_key("blocks.0.attention_norm.weight") == "blocks.0.attention_norm.weight"
    assert legacy_key("embeddings.weight") == "embeddings.weight"


def test_checkpoint_from_before_the_rename_loads():
    """A checkpoint written with the old attribute names has to load and match."""
    from lobotomy.modeling.nn.transformer.legacy import legacy_key

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        hyper_connection=HyperConnectionConfig.preset("gated_residual"),
    )
    model = config.build()
    model.init_weights()
    ids = torch.randint(0, 32, (2, 8))
    expected = model(ids)

    legacy_state_dict = {legacy_key(key): value for key, value in model.state_dict().items()}
    assert "blocks.0.attention_hc.read.down.weight" in legacy_state_dict
    assert "final_hyper_connection.stream_weight" in legacy_state_dict

    restored = config.build(init_device="meta")
    restored.init_weights(device=torch.device("cpu"))
    restored.load_state_dict(deepcopy(legacy_state_dict))
    torch.testing.assert_close(restored(ids), expected)
