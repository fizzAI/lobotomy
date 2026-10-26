"""Small model configuration builders and tolerances shared across test suites."""

BF16_RTOL = 1e-5
BF16_ATOL = 5e-3

from ..nn.attention import AttentionBackendName, AttentionConfig
from ..nn.engram import EngramConfig, EngramType
from ..nn.feed_forward import FeedForwardConfig
from ..nn.layer_norm import LayerNormConfig
from ..nn.lm_head import LMHeadConfig
from ..nn.transformer import TransformerBlockConfig, TransformerConfig


def tiny_engram_config() -> TransformerConfig:
    """A minimal transformer with tensorized engram layers, used by checkpoint migration tests."""
    return TransformerConfig(
        d_model=8,
        vocab_size=16,
        n_layers=2,
        block=TransformerBlockConfig(
            sequence_mixer=AttentionConfig(n_heads=2, backend=AttentionBackendName.torch),
            layer_norm=LayerNormConfig(),
            feed_forward=FeedForwardConfig(hidden_size=16),
        ),
        lm_head=LMHeadConfig(),
        engram=EngramConfig(type=EngramType.tensorized, layers=(0, 1), rank=4, max_order=3),
    )
