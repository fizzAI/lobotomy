from typing import Any

from lobotomy.modeling.nn.attention import AttentionConfig
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.layer_norm import LayerNormConfig
from lobotomy.modeling.nn.transformer.block import (
    TransformerBlock,
)


def _build_block(
    block_cls: type[TransformerBlock],
    *,
    d_model: int,
    init_device: str,
    attn_kwargs: dict[str, Any],
) -> TransformerBlock:
    attn_cfg = AttentionConfig(**attn_kwargs)
    ff_cfg = FeedForwardConfig(hidden_size=4 * d_model)
    ln_cfg = LayerNormConfig()
    return block_cls(
        d_model=d_model,
        block_idx=0,
        n_layers=1,
        sequence_mixer=attn_cfg,
        feed_forward=ff_cfg,
        layer_norm=ln_cfg,
        init_device=init_device,
    )


