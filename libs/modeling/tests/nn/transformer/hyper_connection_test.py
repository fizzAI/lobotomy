from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.hyper_connection import (
    HyperConnection, HyperConnectionConfig, HyperGateConfig, HyperMixerConfig,
)
from lobotomy.modeling.nn.transformer import TransformerConfig


@pytest.mark.parametrize("read_granularity,write_granularity", [("scalar", "elementwise"), ("elementwise", "scalar")])
@pytest.mark.parametrize("generator,context", [("static", "all_streams"), ("linear", "per_stream"), ("low_rank_mlp", "all_streams")])
@pytest.mark.parametrize("mixer,mixer_context", [("identity", "all_streams"), ("unconstrained", "per_stream"), ("unconstrained", "all_streams")])
def test_composition_forward_backward(read_granularity, write_granularity, generator, context, mixer, mixer_context):
    config = HyperConnectionConfig(
        streams=3,
        read=HyperGateConfig(granularity=read_granularity, generator=generator, context=context),
        write=HyperGateConfig(granularity=write_granularity, generator=generator, context=context, activation="sigmoid_x2"),
        mixer=HyperMixerConfig(kind=mixer, context=mixer_context),
    )
    module = HyperConnection(8, config)
    assert config.num_params(8) == sum(p.numel() for p in module.parameters())
    x = torch.randn(2, 4, 24, requires_grad=True)
    output = torch.randn(2, 4, 8, requires_grad=True)
    mixed, write, matrix = module(x)
    actual = module.update(x, output, write, matrix)
    streams = x.unflatten(-1, (3, 8))
    normed = F.rms_norm(x, (24,), eps=config.eps).unflatten(-1, (3, 8))
    expected_read = torch.stack([module.read(normed)[..., i, :] * streams[..., i, :] for i in range(3)], -2).sum(-2)
    torch.testing.assert_close(mixed, expected_read)
    expected_state = streams if matrix is None else torch.einsum("...ij,...id->...jd", matrix.expand(2, 4, 3, 3), streams)
    expected = (expected_state + write * output.unsqueeze(-2)).flatten(-2)
    torch.testing.assert_close(actual, expected)
    (mixed.square().mean() + actual.square().mean()).backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(output.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


@pytest.mark.parametrize("preset", ["hc", "dhc", "identity_hc"])
def test_model_training_resume_and_parameter_count(preset):
    config = TransformerConfig.llama_like(
        d_model=16, vocab_size=32, n_layers=2, n_heads=2, n_kv_heads=1,
        hidden_size_multiple_of=16, attn_backend=AttentionBackendName.torch,
        hyper_connection=HyperConnectionConfig.preset(preset),
    )
    model = config.build()
    model.init_weights()
    assert config.num_params == sum(p.numel() for p in model.parameters())
    ids = torch.randint(0, 32, (2, 8))
    logits = model(ids, patch_size=2)
    assert logits.shape == (2, 4, 32)
    logits.square().mean().backward()
    assert all(p.grad is not None for name, p in model.named_parameters() if "_hc." in name)
    restored = config.build(init_device="meta")
    restored.init_weights(device=torch.device("cpu"))
    restored.load_state_dict(deepcopy(model.state_dict()))
    torch.testing.assert_close(model(ids), restored(ids))


def test_doubly_stochastic_rejected():
    with pytest.raises(OLMoConfigurationError, match="not implemented"):
        HyperConnectionConfig(mixer=HyperMixerConfig(kind="doubly_stochastic"))


def test_dhc_matches_original_equations():
    config = HyperConnectionConfig.preset("dhc")
    hc = HyperConnection(8, config, index=2)
    with torch.no_grad():
        for projection in (hc.read.projection, hc.write_gate.projection, hc.mixer_projection):
            projection.weight.normal_()
        hc.read.scale.fill_(0.3)
        hc.write_gate.scale.fill_(0.2)
    residual = torch.randn(2, 4, 32)
    state = residual.unflatten(-1, (4, 8))
    normalized = F.layer_norm(state, (8,), hc.gate_layer_norm.weight, hc.gate_layer_norm.bias, config.eps)
    read = hc.read.base + hc.read.scale * F.linear(normalized, hc.read.projection.weight).tanh()
    write = hc.write_gate.base + hc.write_gate.scale * F.linear(normalized, hc.write_gate.projection.weight).tanh()
    matrix = hc.mixer_base + hc.read.scale * F.linear(normalized, hc.mixer_projection.weight).tanh()
    expected_read = (state * read).sum(-2)
    actual_read, actual_write, actual_matrix = hc(residual)
    torch.testing.assert_close(actual_read, expected_read)
    torch.testing.assert_close(actual_write, write)
    torch.testing.assert_close(actual_matrix, matrix)
    output = torch.randn(2, 4, 8)
    expected = (matrix.transpose(-1, -2) @ state + write * output.unsqueeze(-2)).flatten(-2)
    torch.testing.assert_close(hc.update(residual, output, actual_write, actual_matrix), expected)


def test_fp8_exclusions_and_checkpointing():
    from lobotomy.modeling.float8 import AOFloat8LinearRecipe, Float8Config
    from lobotomy.modeling.nn.transformer import TransformerActivationCheckpointingMode
    config = TransformerConfig.llama_like(
        d_model=16, vocab_size=32, n_layers=2, n_heads=2, n_kv_heads=1,
        hidden_size_multiple_of=16, attn_backend=AttentionBackendName.torch,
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
    assert all(p.grad is not None for name, p in model.named_parameters() if "_hc." in name)


@pytest.mark.parametrize("context", ["per_stream", "all_streams"])
def test_gate_context_controls_cross_stream_influence(context):
    config = HyperConnectionConfig(
        streams=3, read=HyperGateConfig(context=context), gate_norm="per_stream_rms"
    )
    hc = HyperConnection(4, config)
    with torch.no_grad():
        hc.read.projection.weight.fill_(1)
        hc.read.scale.fill_(1)
    state = torch.tensor([[[1., 0., 0., 0.], [1., 0., 0., 0.], [1., 0., 0., 0.]]])
    changed = state.clone()
    changed[:, 1] = torch.tensor([0., 1., 1., 1.])
    first = hc.read(F.rms_norm(state, (4,), eps=config.eps))
    second = hc.read(F.rms_norm(changed, (4,), eps=config.eps))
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
    hc(x)[0].square().mean().backward()
    assert hc.read.projection.weight.grad.abs().sum() > 0


def test_autocast_preserves_residual_dtype_with_mixing():
    hc = HyperConnection(8, HyperConnectionConfig.preset("dhc"))
    x = torch.randn(2, 4, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed, write, matrix = hc(x)
        result = hc.update(x, torch.randn_like(mixed), write, matrix)
    assert result.dtype == x.dtype


@pytest.mark.parametrize("context", ["per_stream", "all_streams"])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("read_granularity,write_granularity", [("scalar", "scalar"), ("elementwise", "scalar")])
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
        actual.read.projection.weight.normal_(std=0.3)
        actual.write_gate.projection.weight.normal_(std=0.3)
        actual.read.scale.fill_(0.7)
        actual.write_gate.scale.fill_(0.7)
        actual.read.base.normal_(std=0.2)
        actual.write_gate.base.normal_(std=0.2)
    reference = deepcopy(actual)
    hooks = []
    reference.read.projection.register_forward_hook(lambda *args: hooks.append("read"))
    reference.write_gate.projection.register_forward_hook(lambda *args: hooks.append("write"))
    x = torch.randn(2, 5, 24, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    output = torch.randn(2, 5, 8, requires_grad=True)
    reference_output = output.detach().clone().requires_grad_()

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        mixed, write, matrix = actual(x)
        mixed_ref, write_ref, matrix_ref = reference(reference_x)
        updated = actual.update(x, output, write, matrix)
        updated_ref = reference.update(reference_x, reference_output, write_ref, matrix_ref)
        (mixed.float().square().mean() + updated.float().square().mean()).backward()
        (mixed_ref.float().square().mean() + updated_ref.float().square().mean()).backward()

    tolerance = {"rtol": 0.03, "atol": 0.001} if autocast else {"rtol": 1e-5, "atol": 1e-6}
    torch.testing.assert_close(mixed, mixed_ref, **tolerance)
    torch.testing.assert_close(write, write_ref, **tolerance)
    torch.testing.assert_close(updated, updated_ref, **tolerance)
    torch.testing.assert_close(x.grad, reference_x.grad, **tolerance)
    torch.testing.assert_close(output.grad, reference_output.grad, **tolerance)
    for parameter, reference_parameter in zip(actual.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, reference_parameter.grad, **tolerance)
    assert hooks == ["read", "write"]


def test_static_generators_skip_gate_normalization(monkeypatch):
    config = HyperConnectionConfig.preset("hc")
    module = HyperConnection(8, config)
    def unexpected_normalization(*args, **kwargs):
        raise AssertionError("Static gates do not use normalized inputs")
    monkeypatch.setattr(F, "rms_norm", unexpected_normalization)
    mixed, write, matrix = module(torch.randn(2, 5, 32))
    assert mixed.shape == (2, 5, 8)
    assert write.shape == (4, 1)
    assert matrix.shape == (4, 4)


@pytest.mark.parametrize(
    "preset,expected,expected_without_write",
    [
        ("hc", {"read.base", "write_gate.base", "mixer_base"}, {"read.base"}),
        (
            "identity_hc",
            {
                "read.base", "read.scale", "read.projection.weight",
                "write_gate.base", "write_gate.scale", "write_gate.projection.weight",
            },
            {"read.base", "read.scale", "read.projection.weight"},
        ),
        (
            "dhc",
            {
                "read.base", "read.projection.weight",
                "write_gate.base", "write_gate.scale", "write_gate.projection.weight",
                "mixer_base", "mixer_scale", "mixer_projection.weight",
                "gate_layer_norm.weight", "gate_layer_norm.bias",
            },
            {
                "read.base", "read.scale", "read.projection.weight",
                "gate_layer_norm.weight", "gate_layer_norm.bias",
            },
        ),
        (
            "gated_residual",
            {"read.down.weight", "read.projection.weight", "write_gate.projection.weight", "stream_weight"},
            {"read.down.weight", "read.projection.weight", "stream_weight"},
        ),
    ],
)
def test_parameter_names_are_stable(preset, expected, expected_without_write):
    """Checkpoint keys are part of the on-disk interface for these presets."""
    config = HyperConnectionConfig.preset(preset)
    names = {name for name, _ in HyperConnection(8, config).named_parameters()}
    assert names == expected
    final_read_names = {
        name for name, _ in HyperConnection(8, config, write=False).named_parameters()
    }
    assert final_read_names == expected_without_write
