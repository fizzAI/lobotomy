from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.gated_residual import GatedResidual, GatedResidualConfig
from lobotomy.modeling.nn.transformer import TransformerBlockType, TransformerConfig


@pytest.mark.parametrize("streams,rank", [(1, 3), (3, 5)])
def test_read_write_values_and_gradients(streams, rank):
    torch.manual_seed(17)
    module = GatedResidual(8, GatedResidualConfig(num_streams=streams, rank=rank))
    reference = deepcopy(module)
    residual = torch.randn(2, 4, streams * 8, requires_grad=True)
    expected_residual = residual.detach().clone().requires_grad_()
    output = torch.randn(2, 4, 8, requires_grad=True)
    expected_output = output.detach().clone().requires_grad_()
    mixed, injection = module(residual)
    actual = module.write(residual, output, injection)

    branches = expected_residual.reshape(2, 4, streams, 8)
    normalized = torch.stack(
        [F.rms_norm(branches[..., i, :], (8,), eps=module.eps) for i in range(streams)],
        dim=-2,
    ).flatten(-2) * (1 + reference.weight)
    gates = torch.sigmoid(
        F.linear(
            F.silu(F.linear(normalized, reference.down.weight) / streams),
            reference.up.weight,
        )
    )
    expected_mixed = (gates * normalized).reshape(2, 4, streams, 8).sum(-2) / streams
    writes = 2 * torch.sigmoid(F.linear(normalized, reference.inject.weight) / streams)
    expected = branches + writes.unsqueeze(-1) * expected_output.unsqueeze(-2)
    torch.testing.assert_close(mixed, expected_mixed)
    torch.testing.assert_close(actual, expected.flatten(-2))
    (actual.square().sum() + mixed.square().sum()).backward()
    (expected.square().sum() + expected_mixed.square().sum()).backward()
    torch.testing.assert_close(residual.grad, expected_residual.grad)
    torch.testing.assert_close(output.grad, expected_output.grad)
    for parameter, expected_parameter in zip(module.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad)


def test_float8_conversion_excludes_all_gated_residual_projections():
    from lobotomy.modeling.float8 import AOFloat8LinearRecipe, Float8Config

    config = TransformerConfig.llama_like(
        d_model=128,
        vocab_size=256,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        block_name=TransformerBlockType.default,
        gated_residual=GatedResidualConfig(),
    )
    model = config.build()

    class RecordingFloat8Config(Float8Config):
        def apply_float8_linear(self, model, *, modules_to_ignore=None):
            self.ignored = modules_to_ignore

    float8_config = RecordingFloat8Config(
        ao_recipe=AOFloat8LinearRecipe.tensorwise,
        modules_to_ignore=["blocks.0.feed_forward.w1"],
    )
    model.apply_fp8(float8_config)

    for name, module in model.named_modules():
        if isinstance(module, GatedResidual):
            for projection in ("down", "up"):
                assert f"{name}.{projection}" in float8_config.ignored
            if module.inject is not None:
                assert f"{name}.inject" in float8_config.ignored
    assert "blocks.0.feed_forward.w1" in float8_config.ignored
    assert "blocks.1.feed_forward.w1" not in float8_config.ignored
    assert "lm_head.w_out" in float8_config.ignored


@pytest.mark.parametrize("ffn", ["default", "bottleneck_gated"])
def test_training_resume_and_parameter_accounting(ffn):
    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        block_name=TransformerBlockType.default,
        gated_residual=GatedResidualConfig(),
    )
    config.block.feed_forward.name = ffn
    if ffn == "bottleneck_gated":
        config.block.feed_forward.bottleneck_rank = 4
    model = config.build()
    model.init_weights()
    assert (
        config.num_params == config.num_active_params == sum(p.numel() for p in model.parameters())
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.01)
    ids = torch.randint(0, 32, (2, 8))

    def step(model, optim):
        optim.zero_grad()
        logits = model(ids)
        F.cross_entropy(logits[:, :-1].reshape(-1, 32), ids[:, 1:].reshape(-1)).backward()
        for name, parameter in model.named_parameters():
            if "_gr." in name or "final_gated_residual" in name:
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
                assert parameter.grad.abs().sum() > 0
        optim.step()

    step(model, optim)
    restored = config.build(init_device="meta")
    restored.init_weights(device=torch.device("cpu"))
    restored.load_state_dict(deepcopy(model.state_dict()))
    restored_optim = torch.optim.AdamW(restored.parameters(), lr=0.01)
    restored_optim.load_state_dict(deepcopy(optim.state_dict()))
    step(model, optim)
    step(restored, restored_optim)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], atol=0, rtol=0)

