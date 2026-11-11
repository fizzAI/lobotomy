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
