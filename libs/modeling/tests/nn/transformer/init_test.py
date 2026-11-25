"""
Tests for the fan_in InitMethod.
"""

import math

import pytest
import torch

from lobotomy.modeling.nn.attention import GateConfig, GateGranularity
from lobotomy.modeling.nn.attention.flash_linear_attn_api import has_fla as _has_fla
from lobotomy.modeling.nn.attention.recurrent import GatedDeltaNetConfig
from lobotomy.modeling.nn.feed_forward import (
    ActivationFunction,
    FeedForwardConfig,
    FeedForwardType,
)
from lobotomy.modeling.nn.layer_norm import LayerNormConfig, LayerNormType
from lobotomy.modeling.nn.lm_head import LMHeadConfig
from lobotomy.modeling.nn.transformer import (
    TransformerBlockConfig,
    TransformerConfig,
)
from lobotomy.modeling.nn.transformer.init import InitMethod


@pytest.mark.parametrize("d_model", [256, 512])
@pytest.mark.parametrize(
    ("init_device", "device"),
    [
        pytest.param("cpu", "cpu", id="cpu->cpu"),
        pytest.param("meta", "cpu", id="meta->cpu"),
    ],
)
def test_fan_in_init_dense(d_model, init_device, device):
    """Test that fan_in init uses correct std for embeddings, attention, feed-forward, and LM head."""
    hidden_size = d_model * 4
    config = TransformerConfig.llama_like(
        d_model=d_model,
        vocab_size=1000,
        n_layers=4,
        n_heads=d_model // 64,
        feed_forward=FeedForwardConfig(hidden_size=hidden_size, bias=False),
        init_method=InitMethod.fan_in,
    )
    model = config.build(init_device=init_device)
    model.init_weights(device=torch.device(device))

    # Embeddings should have std ~1.0
    embedding_std = model.embeddings.weight.std().item()
    assert abs(embedding_std - 1.0) < 0.1, f"Expected embedding std ~1.0, got {embedding_std}"

    expected_d = 1.0 / math.sqrt(d_model)
    expected_h = 1.0 / math.sqrt(hidden_size)
    tol_d = expected_d * 0.2
    tol_h = expected_h * 0.2

    block = model.blocks["0"]

    # Attention weights (all fan-in = d_model)
    assert hasattr(block.attention, "w_q"), "Expected non-fused attention"
    for name in ("w_q", "w_k", "w_v", "w_out"):
        actual = getattr(block.attention, name).weight.std().item()
        assert abs(actual - expected_d) < tol_d, (
            f"attention.{name} std: expected ~{expected_d:.5f}, got {actual:.5f}"
        )

    # Feed-forward weights (w1/w3 fan-in = d_model, w2 fan-in = hidden_size)
    for name, expected, tol in [
        ("w1", expected_d, tol_d),
        ("w2", expected_h, tol_h),
        ("w3", expected_d, tol_d),
    ]:
        actual = getattr(block.feed_forward, name).weight.std().item()
        assert abs(actual - expected) < tol, (
            f"feed_forward.{name} std: expected ~{expected:.5f}, got {actual:.5f}"
        )

    # LM head (fan-in = d_model)
    lm_head_std = model.lm_head.w_out.weight.std().item()
    assert abs(lm_head_std - expected_d) < tol_d, (
        f"LM head std: expected ~{expected_d:.5f}, got {lm_head_std:.5f}"
    )


@pytest.mark.parametrize("d_model", [256, 512])
@pytest.mark.parametrize(
    ("init_device", "device"),
    [
        pytest.param("cpu", "cpu", id="cpu->cpu"),
        pytest.param("meta", "cpu", id="meta->cpu"),
    ],
)
@pytest.mark.parametrize(
    "granularity",
    [
        pytest.param(GateGranularity.headwise, id="headwise"),
        pytest.param(GateGranularity.elementwise, id="elementwise"),
    ],
)
def test_fan_in_init_attention_gate(d_model, init_device, device, granularity):
    """Test that fan_in init initializes the attention gate projection."""
    config = TransformerConfig.llama_like(
        d_model=d_model,
        vocab_size=1000,
        n_layers=2,
        n_heads=d_model // 64,
        init_method=InitMethod.fan_in,
        gate=GateConfig(granularity=granularity),
    )
    model = config.build(init_device=init_device)
    model.init_weights(device=torch.device(device))

    expected_std = 1.0 / math.sqrt(d_model)

    block = model.blocks["0"]
    assert block.attention.w_g is not None, "Expected attention gate w_g to be present"

    g_std = block.attention.w_g.weight.std().item()
    tolerance = expected_std * 0.2
    assert abs(g_std - expected_std) < tolerance, f"w_g std: expected ~{expected_std}, got {g_std}"


@pytest.mark.skipif(not _has_fla(), reason="fla not installed")
def test_fan_in_init_raises_for_gdn():
    """Test that fan_in init raises NotImplementedError for GatedDeltaNet."""
    d_model = 256
    config = TransformerConfig(
        d_model=d_model,
        vocab_size=1000,
        n_layers=2,
        init_method=InitMethod.fan_in,
        block=TransformerBlockConfig(
            sequence_mixer=GatedDeltaNetConfig(n_heads=d_model // 64),
            feed_forward=FeedForwardConfig(hidden_size=d_model * 4, bias=False),
            layer_norm=LayerNormConfig(name=LayerNormType.rms, bias=False),
        ),
        lm_head=LMHeadConfig(bias=False),
    )
    model = config.build(init_device="cpu")
    with pytest.raises(NotImplementedError, match="fan_in.*not supported.*GatedDeltaNet"):
        model.init_weights(device=torch.device("cpu"))


def _build_ungated_model(init_method: InitMethod, *, d_model: int = 128, hidden_size: int = 512):
    return TransformerConfig.llama_like(
        d_model=d_model,
        vocab_size=1000,
        n_layers=2,
        n_heads=d_model // 64,
        feed_forward=FeedForwardConfig(
            hidden_size=hidden_size,
            bias=False,
            name=FeedForwardType.ungated,
            activation=ActivationFunction.relu2,
        ),
        init_method=init_method,
    ).build()


def test_fan_in_init_ungated_feed_forward():
    """An ungated MLP initializes w1 and w2 by their own fan-in and has no w3."""
    d_model, hidden_size = 128, 512
    model = _build_ungated_model(InitMethod.fan_in, d_model=d_model, hidden_size=hidden_size)
    model.init_weights(device=torch.device("cpu"))

    ff = model.blocks["0"].feed_forward
    assert not hasattr(ff, "w3")
    expected_d = 1.0 / math.sqrt(d_model)
    expected_h = 1.0 / math.sqrt(hidden_size)
    assert abs(ff.w1.weight.std().item() - expected_d) < expected_d * 0.2
    assert abs(ff.w2.weight.std().item() - expected_h) < expected_h * 0.2


def test_llama_depth_init_ungated_scales_down_projection():
    """The depth scaling that w3 receives in a gated MLP lands on w2 when there is no gate."""
    model = _build_ungated_model(InitMethod.llama_depth)
    model.init_weights(device=torch.device("cpu"))

    ff = model.blocks["1"].feed_forward
    expected_w2 = model.init_std / (2 * (1 + 1)) ** 0.5
    assert abs(ff.w2.weight.std().item() - expected_w2) < expected_w2 * 0.2
    assert abs(ff.w1.weight.std().item() - model.init_std) < model.init_std * 0.2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
