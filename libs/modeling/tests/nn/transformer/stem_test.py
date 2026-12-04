import pytest
import torch

from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.attention_residual import AttentionResidualConfig
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig, FeedForwardType
from lobotomy.modeling.nn.transformer import (
    MTPConfig,
    TransformerBlockType,
    TransformerConfig,
)
from lobotomy.runtime.dtypes import DType
from lobotomy.runtime.random import seed_all


def _stem_config(
    *,
    offload: bool = False,
    block_name: TransformerBlockType = TransformerBlockType.default,
    **kwargs,
) -> TransformerConfig:
    return TransformerConfig.llama_like(
        d_model=16,
        vocab_size=64,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        feed_forward=FeedForwardConfig(
            hidden_size=32,
            name=FeedForwardType.stem,
            bias=False,
            offload=offload,
        ),
        attn_backend=AttentionBackendName.torch,
        dtype=DType.float32,
        block_name=block_name,
        **kwargs,
    )


@pytest.mark.parametrize(
    "block_name",
    [
        TransformerBlockType.default,
        TransformerBlockType.default_scaled,
        TransformerBlockType.reordered_norm,
        TransformerBlockType.peri_norm,
    ],
)
def test_stem_model_param_count_and_forward(block_name: TransformerBlockType):
    seed_all(0)
    config = _stem_config(block_name=block_name)
    model = config.build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))

    assert config.num_params == model.num_params
    output = model(torch.randint(0, 64, (2, 8)))
    assert output.shape == (2, 8, 64)


def test_stem_table_receives_token_ids():
    seed_all(0)
    model = _stem_config().build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))

    captured = []
    table = model.blocks["0"].feed_forward.table
    table.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))

    input_ids = torch.randint(0, 64, (2, 8))
    model(input_ids)
    torch.testing.assert_close(captured[0], input_ids)


def test_attention_residual_stem_table_receives_token_ids():
    seed_all(0)
    model = _stem_config(attention_residual=AttentionResidualConfig()).build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))

    captured = []
    table = model.blocks["0"].feed_forward.table
    table.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))

    input_ids = torch.randint(0, 64, (2, 8))
    model(input_ids)
    torch.testing.assert_close(captured[0], input_ids)


def test_stem_mtp_table_receives_shifted_ids():
    seed_all(0)
    model = _stem_config(mtp=MTPConfig(num_layers=1)).build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))

    captured = []
    table = model.mtp_modules["0"].block.feed_forward.table
    table.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))

    input_ids = torch.randint(1, 64, (2, 8))
    model(input_ids, labels=input_ids.clone())
    expected = torch.zeros_like(input_ids)
    expected[:, :-1] = input_ids[:, 1:]
    torch.testing.assert_close(captured[0], expected)


def test_stem_table_is_trainable():
    seed_all(0)
    model = _stem_config().build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))

    model(torch.randint(0, 64, (2, 8))).sum().backward()
    grad = model.blocks["0"].feed_forward.table.weight.grad
    assert grad is not None
    assert grad.abs().sum() > 0


def test_stem_rejects_patch_training():
    seed_all(0)
    model = _stem_config().build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))

    with pytest.raises(NotImplementedError, match="without MTP, Engram, or STEM"):
        model(torch.randint(0, 64, (2, 8)), patch_size=2)


def test_stem_offload_is_inference_only():
    seed_all(0)
    config = _stem_config(offload=True)
    model = config.build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))
    assert model.has_offloaded_stem
    assert model.blocks["0"].feed_forward.table.weight.device.type == "cpu"

    input_ids = torch.randint(0, 64, (2, 8))
    with pytest.raises(RuntimeError, match="does not support gradients"):
        model(input_ids)

    with torch.no_grad():
        output = model(input_ids)
    assert output.shape == (2, 8, 64)


@pytest.mark.parametrize("method", ["apply_ddp", "apply_fsdp"])
def test_stem_offload_rejects_data_parallel(method: str):
    seed_all(0)
    model = _stem_config(offload=True).build(init_device="cpu")
    with pytest.raises(NotImplementedError, match="inference-only"):
        getattr(model, method)()


def test_stem_tables_are_excluded_from_non_embedding_params():
    seed_all(0)
    config = _stem_config(mtp=MTPConfig(num_layers=1))
    model = config.build(init_device="cpu")

    # Two backbone layers and one MTP depth each own a vocab-sized table.
    table_params = config.vocab_size * 32
    expected_tables = 3 * table_params
    assert config.num_stem_embedding_params == expected_tables
    assert model.num_stem_embedding_params == expected_tables

    expected_non_embedding = config.num_params - 16 * 64 - expected_tables
    assert config.num_non_embedding_params == expected_non_embedding
    assert model.num_non_embedding_params == expected_non_embedding
    assert config.num_active_non_embedding_params == expected_non_embedding
