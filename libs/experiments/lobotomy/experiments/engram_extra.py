"""Engram memory wired into a :class:`Transformer` through the modeling extras hook.

Importing :mod:`lobotomy.experiments` registers this provider so transformer configs
can use ``model.engram.*`` overrides. The modules are registered directly on the
transformer, so checkpoint parameter names (``engrams.*`` / ``engram_factors.*``) are
identical to configuring them natively.
"""

import torch
import torch.nn as nn

from lobotomy.modeling.nn.transformer.extras import TransformerExtra, register_transformer_extra
from lobotomy.runtime.tensor import mark_dynamic

from .nn.engram import Engram, EngramConfig, EngramTables, EngramType
from .nn.tensorized_engram import TensorizedEngram, TensorizedEngramFactors


class EngramExtra(TransformerExtra):
    """Engram and TN-gram memory for selected transformer blocks."""

    def __init__(self, config: EngramConfig, transformer: nn.Module, init_device: str = "cpu"):
        d_model = transformer.d_model
        vocab_size = transformer.vocab_size
        n_layers = transformer.n_layers
        memory_config = config
        memory_config.validate_dimensions(vocab_size, n_layers)

        self.config = memory_config
        self.engrams = nn.ModuleDict()
        self.factors = None

        shared_hashed = memory_config.type == EngramType.hashed and memory_config.share_factors
        tn_config = None
        if shared_hashed:
            self.factors = EngramTables(vocab_size, memory_config, init_device=init_device)
        elif memory_config.share_factors:
            tn_config = memory_config._tensorized_config()
            assert tn_config is not None
            self.factors = TensorizedEngramFactors(
                vocab_size, tn_config, init_device=init_device
            )
        for layer in memory_config.layers:
            if shared_hashed:
                self.engrams[str(layer)] = Engram(
                    d_model,
                    vocab_size,
                    memory_config,
                    init_device=init_device,
                    with_tables=False,
                )
                continue
            if self.factors is not None:
                memory = TensorizedEngram(
                    d_model, vocab_size, tn_config, init_device=init_device, with_factors=False
                )
                self.engrams[str(layer)] = memory
                continue
            self.engrams[str(layer)] = memory_config.build(
                d_model, vocab_size, init_device, layer_idx=layer
            )

    def document_ids(self, input_ids, all_block_kwargs):
        cu_doc_lens = all_block_kwargs.get("cu_doc_lens")
        if cu_doc_lens is None:
            return None
        boundaries = cu_doc_lens
        positions = torch.arange(input_ids.numel(), device=input_ids.device)
        return torch.bucketize(positions, boundaries[1:], right=True).view_as(input_ids)

    def mark_dynamic_inputs(self, input_ids, document_ids):
        mark_dynamic(input_ids, (0, 1), strict=False)
        if document_ids is not None:
            mark_dynamic(document_ids, (0, 1), strict=False)

    def shared_latents(self, input_ids, document_ids, compile_enabled):
        shared = (
            self.factors.normalized_token_latents(input_ids, document_ids)
            if self.factors is not None
            else None
        )
        if compile_enabled and shared is not None:
            mark_dynamic(shared, (0, 1), strict=False)
        return shared

    def add_memory(
        self,
        block_key,
        input_ids,
        h,
        document_ids,
        shared_latents,
        residual_dtype,
    ):
        memory = self.engrams[block_key] if block_key in self.engrams else None
        if memory is None:
            return h
        if shared_latents is None:
            memory_update = memory(input_ids, h, document_ids)
        else:
            memory_update = memory(
                input_ids, h, document_ids, normalized_latents=shared_latents
            )
        if residual_dtype is not None:
            memory_update = memory_update.to(residual_dtype)
        return h + memory_update

    def reset_parameters(self, generator=None):
        if self.factors is not None:
            self.factors.reset_parameters(generator=generator)
        for memory in self.engrams.values():
            memory.reset_parameters(generator=generator)

    def num_flops_per_token(self, seq_len):
        return sum(memory.num_flops_per_token(seq_len) for memory in self.engrams.values())

    def apply_compile(self, mode="default"):
        if self.factors is not None:
            self.factors.normalized_token_latents = torch.compile(  # type: ignore[method-assign]
                self.factors.normalized_token_latents, fullgraph=False, mode=mode
            )
        for memory in self.engrams.values():
            memory.compile(fullgraph=False, mode=mode)


def _is_engram_config(config) -> bool:
    return isinstance(config, EngramConfig)


def register_engram_extra() -> None:
    register_transformer_extra("engram", _is_engram_config, EngramExtra)


register_engram_extra()
