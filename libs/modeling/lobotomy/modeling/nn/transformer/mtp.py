"""Sequential multi-token prediction as used during DeepSeek-V3 and MiMo pretraining."""

import torch
from torch import nn

from ..buffer_cache import BufferCache
from ..layer_norm import RMSNorm
from .config import TransformerBlockConfig


class MTPModule(nn.Module):
    """
    One MTP depth: two RMSNorms, a bias-free fusion projection, and a transformer block.

    Embedding and output-head modules are owned by the transformer and reused at every
    depth, avoiding duplicate checkpoint entries for shared parameters.
    """

    def __init__(
        self,
        *,
        d_model: int,
        block: TransformerBlockConfig,
        block_idx: int,
        n_layers: int,
        norm_eps: float,
        dtype: torch.dtype,
        init_device: str,
        cache: BufferCache,
        vocab_size: int | None = None,
    ):
        super().__init__()
        self.hidden_norm = RMSNorm(
            size=d_model, eps=norm_eps, bias=False, dtype=dtype, init_device=init_device
        )
        self.embedding_norm = RMSNorm(
            size=d_model, eps=norm_eps, bias=False, dtype=dtype, init_device=init_device
        )
        self.proj = nn.Linear(2 * d_model, d_model, bias=False, dtype=dtype, device=init_device)
        self.block = block.build(
            d_model=d_model,
            block_idx=block_idx,
            n_layers=n_layers,
            vocab_size=vocab_size,
            init_device=init_device,
            cache=cache,
        )

    def forward(
        self, hidden_states: torch.Tensor, next_embeddings: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """Fuse the previous hidden states and next-token embeddings, then run the block."""
        # Match the linear's compute dtype before concatenation. Under autocast,
        # FP32 embedding weights must not promote the entire fusion input to FP32.
        device_type = hidden_states.device.type
        projection_dtype = (
            torch.get_autocast_dtype(device_type)
            if torch.is_autocast_enabled(device_type)
            else self.proj.weight.dtype
        )
        inputs = torch.cat(
            (
                self.hidden_norm(hidden_states).to(projection_dtype),
                self.embedding_norm(next_embeddings).to(projection_dtype),
            ),
            dim=-1,
        )
        # The current token at this depth is the token being predicted, so its embedding
        # conditions the block the same way the input embedding conditions a backbone block.
        return self.block(self.proj(inputs), token_embeddings=next_embeddings, **kwargs)
