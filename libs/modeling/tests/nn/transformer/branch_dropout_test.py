from dataclasses import replace

import pytest
import torch
from torch import nn

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.attention_residual import AttentionResidualConfig
from lobotomy.modeling.nn.dropout import (
    DropoutConfig,
    DropoutType,
    VariancePreservingDropout,
)
from lobotomy.modeling.nn.hyper_connection import HyperConnectionConfig
from lobotomy.modeling.nn.transformer import TransformerBlockType, TransformerConfig
from lobotomy.modeling.nn.transformer.block import (
    LayerNormScaledTransformerBlock,
    TransformerBlock,
)
from lobotomy.modeling.nn.transformer.config import TransformerBlockConfig


def block_config(
    branch_input_dropout: DropoutConfig | None = None,
    *,
    d_model: int = 64,
    block_name: TransformerBlockType = TransformerBlockType.default,
) -> TransformerBlockConfig:
    config = TransformerConfig.llama_like(
        d_model=d_model,
        vocab_size=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        block_name=block_name,
    )
    assert not isinstance(config.block, dict)
    return replace(config.block, branch_input_dropout=branch_input_dropout)


def build_block(
    branch_input_dropout: DropoutConfig | None = None,
    *,
    d_model: int = 64,
    block_name: TransformerBlockType = TransformerBlockType.default,
) -> TransformerBlock:
    config = block_config(branch_input_dropout, d_model=d_model, block_name=block_name)
    block = config.build(d_model=d_model, block_idx=0, n_layers=1, init_device="cpu")
    assert isinstance(block, TransformerBlock)
    return block


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        pytest.param(DropoutType.standard, nn.Dropout, id="standard"),
        pytest.param(DropoutType.vpad, VariancePreservingDropout, id="vpad"),
    ],
)
def test_branch_input_dropout_builds_the_configured_mask(name, expected):
    block = build_block(DropoutConfig(name=name, p=0.1))
    assert type(block.attention_input_dropout) is expected
    assert type(block.feed_forward_input_dropout) is expected
    assert block.attention_input_dropout is not block.feed_forward_input_dropout


def test_absent_branch_input_dropout_is_a_pass_through():
    block = build_block()
    assert type(block.attention_input_dropout) is nn.Identity
    assert type(block.feed_forward_input_dropout) is nn.Identity


def test_branch_input_dropout_adds_no_checkpoint_keys():
    plain = build_block()
    masked = build_block(DropoutConfig(name=DropoutType.vpad, p=0.1))
    assert plain.state_dict().keys() == masked.state_dict().keys()


def test_branch_input_dropout_does_nothing_at_eval():
    plain = build_block()
    masked = build_block(DropoutConfig(name=DropoutType.vpad, p=0.2))
    masked.load_state_dict(plain.state_dict())
    plain.eval()
    masked.eval()
    x = torch.randn(2, 8, 64)
    torch.testing.assert_close(masked(x), plain(x))


def test_branch_input_dropout_changes_the_training_forward():
    plain = build_block()
    masked = build_block(DropoutConfig(name=DropoutType.vpad, p=0.2))
    masked.load_state_dict(plain.state_dict())
    plain.train()
    masked.train()
    x = torch.randn(2, 8, 64)
    output = masked(x)
    assert torch.isfinite(output).all()
    assert not torch.allclose(output, plain(x))


def test_branch_input_dropout_masks_the_normalized_activation():
    block = build_block(DropoutConfig(name=DropoutType.vpad, p=0.3), d_model=1024)
    block.train()
    # RMSNorm scales by the root mean square without centering, so the normalized activation
    # keeps a non-zero per-token mean. That is the case inverted dropout gets wrong.
    state = torch.randn(2, 4, 1024) * 3.0 + 4.0
    normed = block.attention_norm(state)
    masked = block.branch_input(state, block.attention_norm, block.attention_input_dropout)
    assert (normed.mean(-1).abs() > 0.2).all()
    assert not torch.allclose(masked, normed)
    torch.testing.assert_close(masked.mean(-1), normed.mean(-1), rtol=0.0, atol=0.2)
    torch.testing.assert_close(
        masked.var(-1, unbiased=False), normed.var(-1, unbiased=False), rtol=0.2, atol=0.0
    )


def test_layer_norm_scaled_block_accepts_the_mask():
    block = build_block(
        DropoutConfig(name=DropoutType.vpad, p=0.1),
        block_name=TransformerBlockType.default_scaled,
    )
    assert isinstance(block, LayerNormScaledTransformerBlock)
    block.train()
    assert torch.isfinite(block(torch.randn(2, 8, 64))).all()


@pytest.mark.parametrize(
    "block_name",
    [
        TransformerBlockType.reordered_norm,
        TransformerBlockType.peri_norm,
        TransformerBlockType.normalized,
        TransformerBlockType.moe,
        TransformerBlockType.moe_reordered_norm,
        TransformerBlockType.moe_hybrid,
        TransformerBlockType.moe_hybrid_reordered_norm,
    ],
)
def test_branch_input_dropout_needs_a_block_that_normalizes_its_branch_inputs(block_name):
    config = block_config(DropoutConfig(name=DropoutType.vpad, p=0.1), block_name=block_name)
    with pytest.raises(OLMoConfigurationError, match="supported by the default and default_scaled"):
        config.build(d_model=64, block_idx=0, n_layers=1, init_device="cpu")


def test_branch_input_dropout_needs_norms_under_a_hyperconnection():
    config = block_config(DropoutConfig(name=DropoutType.vpad, p=0.1))
    with pytest.raises(OLMoConfigurationError, match="hyperconnection branch norms"):
        config.build(
            d_model=64,
            block_idx=0,
            n_layers=1,
            init_device="cpu",
            hyper_connection=HyperConnectionConfig.preset("gated_residual"),
        )


def test_identity_hyperconnection_accepts_the_mask():
    config = block_config(DropoutConfig(name=DropoutType.vpad, p=0.1))
    block = config.build(
        d_model=64,
        block_idx=0,
        n_layers=1,
        init_device="cpu",
        hyper_connection=HyperConnectionConfig.preset("identity_hc"),
    )
    assert type(block.attention_input_dropout) is VariancePreservingDropout


def test_branch_input_dropout_is_rejected_with_attention_residuals():
    config = block_config(DropoutConfig(name=DropoutType.vpad, p=0.1))
    with pytest.raises(OLMoConfigurationError, match="attention residuals"):
        config.build(
            d_model=64,
            block_idx=0,
            n_layers=1,
            init_device="cpu",
            attention_residual=AttentionResidualConfig(),
        )
