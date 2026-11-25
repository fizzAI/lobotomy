import pytest
from transformers import Olmo2Config

from lobotomy.modeling.nn.feed_forward import (
    ActivationFunction,
    FeedForwardConfig,
    FeedForwardType,
)
from lobotomy.modeling.nn.hf.config import get_hf_config
from lobotomy.modeling.nn.rope import HoPEConfig
from lobotomy.modeling.nn.transformer.config import TransformerBlockConfig, TransformerConfig

try:
    from transformers import FlexOlmoConfig  # type: ignore
except ImportError:
    FlexOlmoConfig = None


def test_get_hf_config():
    vocab_size = 4096
    model_config = TransformerConfig.olmo2_190M(vocab_size)
    model = model_config.build()

    hf_config = get_hf_config(model)
    assert isinstance(hf_config, Olmo2Config)
    assert hf_config.hidden_size == model_config.d_model
    assert hf_config.intermediate_size == 3072
    assert hf_config.num_hidden_layers == model_config.n_layers


def test_get_hf_config_default_block():
    vocab_size = 4096
    model_config = TransformerConfig.llama2_271M(vocab_size)
    model = model_config.build(init_device="meta")

    hf_config = get_hf_config(model)
    assert hf_config.model_type == "rambley_v2"
    assert hf_config.hidden_size == model_config.d_model
    assert hf_config.num_hidden_layers == model_config.n_layers
    assert all(cfg["bottleneck_rank"] is None for cfg in hf_config.block_configs)
    assert all(cfg["gated"] is True for cfg in hf_config.block_configs)
    assert all(cfg["activation"] == "silu" for cfg in hf_config.block_configs)


def test_get_hf_config_ungated_feed_forward():
    vocab_size = 4096
    model_config = TransformerConfig.llama2_271M(vocab_size)
    model_config.block.feed_forward = FeedForwardConfig(
        hidden_size=model_config.block.feed_forward.hidden_size,
        bias=False,
        name=FeedForwardType.ungated,
        activation=ActivationFunction.relu2,
    )
    model = model_config.build(init_device="meta")

    hf_config = get_hf_config(model)
    assert hf_config.model_type == "rambley_v2"
    for cfg in hf_config.block_configs:
        assert cfg["gated"] is False
        assert cfg["activation"] == "relu2"
        assert cfg["swiglu_limit"] is None
        assert cfg["bottleneck_rank"] is None


def test_get_hf_config_bottleneck_gated():
    vocab_size = 4096
    model_config = TransformerConfig.llama2_271M(vocab_size)
    model_config.block.feed_forward = FeedForwardConfig(
        hidden_size=model_config.block.feed_forward.hidden_size,
        bias=False,
        name=FeedForwardType.bottleneck_gated,
        bottleneck_rank=8,
    )
    model = model_config.build(init_device="meta")

    hf_config = get_hf_config(model)
    assert hf_config.model_type == "rambley_v2"
    assert all(cfg["bottleneck_rank"] == 8 for cfg in hf_config.block_configs)


def test_get_hf_config_moe():
    vocab_size = 4096
    model_config = TransformerConfig.smallmoe(vocab_size)
    model = model_config.build()

    if FlexOlmoConfig is None:
        pytest.skip("The installed transformers version does not support FlexOlmo")

    hf_config = get_hf_config(model)
    assert isinstance(hf_config, FlexOlmoConfig)
    assert hf_config.hidden_size == model_config.d_model
    assert isinstance(model_config.block, TransformerBlockConfig)
    assert model_config.block.feed_forward_moe is not None
    assert hf_config.intermediate_size == model_config.block.feed_forward_moe.hidden_size
    assert hf_config.num_hidden_layers == model_config.n_layers


@pytest.mark.parametrize("sliding", [False, True])
def test_reordered_norm_hope_export_is_unsupported(sliding):
    """HoPE export requires Rambley blocks now that the separate OLMo wrappers are gone."""
    config = TransformerConfig.olmo2_190M(64)
    if sliding:
        from lobotomy.modeling.nn.attention import SlidingWindowAttentionConfig

        config.block.sequence_mixer.sliding_window = SlidingWindowAttentionConfig(pattern=[4, -1])
    config.block.sequence_mixer.rope.hope = HoPEConfig(training_sequence_length=32)
    model = config.build(init_device="meta")
    with pytest.raises(NotImplementedError, match="HoPE export requires default pre-norm"):
        get_hf_config(model)
