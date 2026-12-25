from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention import AttentionBackendName, SlidingWindowAttentionConfig
from lobotomy.modeling.nn.attention_residual import AttentionResidualConfig
from lobotomy.modeling.nn.hyper_connection import HyperConnectionConfig
from lobotomy.modeling.nn.transformer import (
    LoopConfig,
    PerLayerEmbeddingConfig,
    PerLayerEmbeddingLayerPreset,
    TransformerActivationCheckpointingMode,
    TransformerConfig,
    TransformerType,
)
from lobotomy.train.optim import FOAMConfig, MuonConfig


def _config(
    *,
    layers: tuple[int, ...] | None = None,
    preset: PerLayerEmbeddingLayerPreset | None = None,
    rank: int = 8,
    n_layers: int = 4,
    **kwargs,
) -> TransformerConfig:
    ple = PerLayerEmbeddingConfig(rank=rank, layers=layers, preset=preset)
    return TransformerConfig.llama_like(
        d_model=32,
        vocab_size=64,
        n_layers=n_layers,
        n_heads=2,
        n_kv_heads=1,
        hidden_size_multiple_of=8,
        attn_backend=AttentionBackendName.torch,
        ple=ple,
        **kwargs,
    )


def _plain_config(*, n_layers: int = 4, **kwargs) -> TransformerConfig:
    return TransformerConfig.llama_like(
        d_model=32,
        vocab_size=64,
        n_layers=n_layers,
        n_heads=2,
        n_kv_heads=1,
        hidden_size_multiple_of=8,
        attn_backend=AttentionBackendName.torch,
        **kwargs,
    )


def test_ple_preserves_initial_forward_pass():
    plain = _plain_config()
    model = _config().build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    reference = plain.build(init_device="meta")
    reference.init_weights(device=torch.device("cpu"))

    for name, parameter in model.named_parameters():
        if "ple" in name:
            if name.endswith("ple_proj.weight"):
                assert parameter.count_nonzero() == 0
            continue
        torch.testing.assert_close(parameter, dict(reference.named_parameters())[name])

    ids = torch.randint(0, 64, (2, 5))
    torch.testing.assert_close(model(ids), reference(ids))


def test_ple_preserves_plain_weights_when_loaded():
    model = _config().build()
    model.init_weights()
    plain = _plain_config().build()
    plain.init_weights()
    model.load_state_dict(plain.state_dict(), strict=False)
    ids = torch.randint(0, 64, (2, 5))
    torch.testing.assert_close(model(ids), plain(ids))


def test_ple_presets_and_config_roundtrip():
    all_layers = _config(preset=PerLayerEmbeddingLayerPreset.all)
    assert all_layers.resolved_ple_layers == (0, 1, 2, 3)
    assert _config(preset=PerLayerEmbeddingLayerPreset.first).resolved_ple_layers == (0,)
    assert _config(preset=PerLayerEmbeddingLayerPreset.last).resolved_ple_layers == (3,)
    assert _config(layers=(0, 2)).resolved_ple_layers == (0, 2)

    swa = _config(
        preset=PerLayerEmbeddingLayerPreset.global_attention,
        sliding_window=SlidingWindowAttentionConfig(
            pattern=[8, 8, -1],
            force_full_attention_on_first_layer=False,
            force_full_attention_on_last_layer=False,
        ),
    )
    assert swa.resolved_ple_layers == (2,)

    restored = TransformerConfig.from_dict(all_layers.as_config_dict())
    assert restored.ple == all_layers.ple
    assert restored.ple is not None
    assert restored.ple.rank == 8


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rank": 0}, "positive integer"),
        ({"rank": True}, "positive integer"),
        ({"layers": ()}, "must not be empty"),
        ({"layers": (0, 0)}, "unique"),
        ({"layers": (4,)}, "exceeds"),
        ({"preset": "missing"}, "Unknown"),
        ({"layers": (0,), "preset": PerLayerEmbeddingLayerPreset.all}, "not both"),
    ],
)
def test_ple_config_validation(kwargs, match):
    with pytest.raises(OLMoConfigurationError, match=match):
        TransformerConfig.llama_like(
            d_model=32,
            vocab_size=64,
            n_layers=4,
            n_heads=2,
            hidden_size_multiple_of=8,
            ple=PerLayerEmbeddingConfig(**kwargs),
        )


def test_ple_rejects_attention_residuals():
    with pytest.raises(OLMoConfigurationError, match="attention residuals"):
        replace(_config(), attention_residual=AttentionResidualConfig())


def test_ple_exact_param_count_and_non_embedding_count():
    for layers in [None, (0,), (0, 2), (3,)]:
        config = _config(layers=layers)
        plain = _plain_config()
        model = config.build()
        expected_layers = config.resolved_ple_layers
        expected = 8 * (64 + len(expected_layers) * 32)
        assert config.num_params - plain.num_params == expected
        assert sum(p.numel() for p in model.parameters()) == config.num_params
        assert config.num_active_params == config.num_params
        assert config.num_non_embedding_params == (
            config.num_params - 32 * 64 - 8 * 64
        )
        assert model.num_non_embedding_params == config.num_non_embedding_params


def test_ple_zero_init_gradient_flow_and_table_trains_after_step():
    model = _config(layers=(0,), rank=8).build()
    model.init_weights()
    ids = torch.randint(0, 64, (2, 5))
    model(ids).square().mean().backward()
    projection = model.blocks["0"].ple_proj.weight
    table = model.ple_embeddings.weight
    assert projection.grad is not None
    assert projection.grad.count_nonzero() > 0
    assert table.grad is not None
    assert table.grad.count_nonzero() == 0

    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    optim.step()
    optim.zero_grad(set_to_none=True)
    assert projection.count_nonzero() > 0
    model(ids).square().mean().backward()
    assert table.grad is not None
    assert table.grad.count_nonzero() > 0


def test_ple_optimizer_routing_and_zero_init_dynamics():
    ids = torch.randint(0, 64, (2, 6))

    for config in [
        FOAMConfig(lr=0.01, aux_lr=0.01),
        FOAMConfig(lr=0.01, aux_lr=0.01, weight_decay_mode="hyperball"),
        MuonConfig(lr=0.01, aux_lr=0.01, weight_decay_mode="hyperball"),
    ]:
        model = _config(layers=(0,), rank=8).build()
        model.init_weights()
        optim = config.build(model)
        projection = model.blocks["0"].ple_proj.weight
        table = model.ple_embeddings.weight
        projection_group = next(
            g for g in optim.param_groups if any(p is projection for p in g["params"])
        )
        table_group = next(
            g for g in optim.param_groups if any(p is table for p in g["params"])
        )
        assert table_group.get("algorithm") == "adamw"
        if config.weight_decay_mode == "hyperball":
            assert projection_group["weight_decay_mode"] == "none"
            radius = table.norm().item()
        else:
            assert projection_group.get("weight_decay_mode", "adamw") == "adamw"

        model.zero_grad(set_to_none=True)
        model(ids).square().mean().backward()
        assert projection.grad is not None
        assert projection.grad.count_nonzero() > 0
        assert table.grad is not None
        assert table.grad.count_nonzero() == 0
        optim.step()
        assert projection.count_nonzero() > 0

        model.zero_grad(set_to_none=True)
        table_before = table.detach().clone()
        model(ids).square().mean().backward()
        optim.step()
        assert not torch.equal(table, table_before)
        if config.weight_decay_mode == "hyperball":
            torch.testing.assert_close(table.norm(), torch.tensor(radius), atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_ple_cached_decoding_matches_full_forward():
    model = _config(layers=(0, 1, 2, 3), rank=8).build()
    model.init_weights(max_seq_len=6)
    with torch.no_grad():
        for block in model.blocks.values():
            block.ple_proj.weight.normal_(std=0.02)
    model.eval()
    inputs = torch.tensor([[1, 2, 3, 4, 5, 6], [5, 6, 7, 8, 9, 10]])
    pads = [2, 0]
    inputs[0, : pads[0]] = 0
    expected = [model(row[None, pad:]) for row, pad in zip(inputs, pads, strict=False)]
    for block in model.blocks.values():
        block.attention.init_kv_cache_manager(2, 6)

    start = 0
    for width in (3, 1, 2):
        end = start + width
        actual = model(
            inputs[:, start:end],
            cache_leftpad=torch.tensor(pads, dtype=torch.int32) if start == 0 else None,
        )
        for row, pad in enumerate(pads):
            valid_start = max(start, pad)
            torch.testing.assert_close(
                actual[row : row + 1, valid_start - start :],
                expected[row][:, valid_start - pad : end - pad],
                atol=1e-6,
                rtol=1e-5,
            )
        start = end


def test_ple_patch_training_pools_ple_lookup():
    model = _config(layers=(0,), rank=8).build()
    model.init_weights()
    with torch.no_grad():
        model.blocks["0"].ple_proj.weight.normal_(std=0.02)
    ids = torch.randint(0, 64, (2, 6))
    mask = torch.tensor([[1, 1, 0, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
    expected_pooled = (
        model.ple_embeddings(ids).reshape(2, 3, 2, 8) * mask.reshape(2, 3, 2, 1)
    ).sum(2) / mask.reshape(2, 3, 2, 1).sum(2).clamp_min(1)
    torch.testing.assert_close(
        model._pool_patch_embeddings(model.ple_embeddings(ids), 2, mask), expected_pooled
    )
    logits = model(ids, patch_size=2, patch_mask=mask)
    assert logits.shape == (2, 3, 64)
    logits.square().mean().backward()
    assert model.ple_embeddings.weight.grad is not None
    assert model.ple_embeddings.weight.grad.count_nonzero() > 0


def test_ple_rejects_precomputed_input_embeddings():
    model = _config().build()
    model.init_weights()
    ids = torch.randint(0, 64, (2, 5))
    with pytest.raises(NotImplementedError, match="token IDs"):
        model(ids, input_embeddings=torch.randn(2, 5, 32))


@pytest.mark.parametrize("mode", ["full", "selected_blocks"])
def test_ple_activation_checkpointing_matches_eager(mode):
    model = _config(layers=(0, 1), rank=8).build()
    model.init_weights()
    with torch.no_grad():
        for block in model.blocks.values():
            if block.ple_proj is not None:
                block.ple_proj.weight.normal_(std=0.02)
    reference = deepcopy(model)
    model.apply_activation_checkpointing(
        TransformerActivationCheckpointingMode(mode), block_interval=1
    )
    ids = torch.randint(0, 64, (2, 5))
    expected = reference(ids)
    actual = model(ids)
    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)


def test_ple_compiled_blocks_match_eager():
    model = _config(layers=(0, 1), rank=8).build()
    model.init_weights()
    with torch.no_grad():
        for block in model.blocks.values():
            if block.ple_proj is not None:
                block.ple_proj.weight.normal_(std=0.02)
    reference = deepcopy(model)
    for key in list(model.blocks.keys()):
        model.blocks[key] = torch.compile(model.blocks[key], backend="eager", fullgraph=False)
    ids = torch.randint(0, 64, (2, 5))
    expected = reference(ids)
    actual = model(ids)
    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)


@pytest.mark.parametrize("preset", ["hc", "identity_hc", "gated_residual"])
def test_ple_with_hyperconnections_forward_backward(preset):
    config = _config(
        layers=(0, 1),
        rank=8,
        n_layers=2,
        hyper_connection=HyperConnectionConfig.preset(preset),
    )
    model = config.build()
    model.init_weights()
    assert config.num_params == sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        for block in model.blocks.values():
            block.ple_proj.weight.normal_(std=0.02)
    ids = torch.randint(0, 64, (2, 5))
    logits = model(ids)
    logits.square().mean().backward()
    assert model.ple_embeddings.weight.grad is not None
    assert model.ple_embeddings.weight.grad.count_nonzero() > 0
    for block in model.blocks.values():
        assert block.ple_proj.weight.grad is not None
        assert block.ple_proj.weight.grad.count_nonzero() > 0


def test_ple_looped_transformers():
    config = _config(
        layers=(0, 1, 2),
        rank=8,
        n_layers=3,
        name=TransformerType.looped,
        loop=LoopConfig(
            loop_counts=[2],
            num_prelude_blocks=1,
            num_loop_blocks=1,
            num_coda_blocks=1,
        ),
    )
    model = config.build()
    model.init_weights(max_seq_len=8)
    assert config.num_params == sum(p.numel() for p in model.parameters())
    ids = torch.randint(0, 64, (2, 4))
    logits = model(ids, num_loops=2)
    logits.square().mean().backward()
    assert model.ple_embeddings.weight.grad is not None
    assert model.blocks["1"].ple_proj.weight.grad is not None


def test_ple_hf_export_rejected():
    from lobotomy.modeling.nn.hf.config import get_hf_config

    model = _config(n_layers=2).build()
    with pytest.raises(NotImplementedError, match="per-layer embeddings"):
        get_hf_config(model)
