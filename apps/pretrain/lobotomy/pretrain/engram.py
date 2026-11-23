"""Finalize native Engram configuration and optimizer exclusions."""

import json
from pathlib import Path

from lobotomy.data import TokenizerConfig
from lobotomy.experiments.nn.engram import EngramType
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.train.optim import KLSOAPConfig, OptimGroupOverride, SkipStepKLSOAPConfig
from lobotomy.train.optim.config import MatrixAwareOptimConfig

from .recipe import Recipe


def configure_engram(recipe: Recipe, model: TransformerConfig, tokenizer: TokenizerConfig):
    """Load and pad an optional token mapping, then validate memory dimensions."""
    if model.engram is None:
        if recipe.engram.token_id_map_path:
            raise ValueError("recipe.engram.token_id_map_path requires model.engram.type")
        return
    if recipe.engram.token_id_map_path is not None:
        if model.engram.token_id_map is not None:
            raise ValueError("Choose model.engram.token_id_map or recipe.engram.token_id_map_path")
        with Path(recipe.engram.token_id_map_path).open() as f:
            mapping = json.load(f)
        if not isinstance(mapping, list) or any(type(i) is not int or i < 0 for i in mapping):
            raise ValueError(
                "recipe.engram.token_id_map_path must contain a JSON array of token IDs"
            )
        if len(mapping) == tokenizer.vocab_size and model.vocab_size > len(mapping):
            next_id = max(mapping, default=-1) + 1
            mapping += list(range(next_id, next_id + model.vocab_size - len(mapping)))
        model.engram.token_id_map = mapping
    model.engram.validate_dimensions(model.vocab_size, model.n_layers)


def configure_engram_optimizer(config) -> None:
    """Exclude memory embedding weight decay for Adam variants after final overrides."""
    memory = config.model.engram
    if memory is None:
        return
    memory.validate_dimensions(config.model.vocab_size, config.model.n_layers)
    if memory.dtype != config.model.dtype:
        raise ValueError("Engram parameter dtype must match the model precision")
    if isinstance(config.train_module.optim, MatrixAwareOptimConfig):
        return
    optim = config.train_module.optim
    if isinstance(optim, (KLSOAPConfig, SkipStepKLSOAPConfig)) and (
        optim.aux_lr is not None or optim.adam_weight_decay_mode is not None
    ):
        return
    component = "tables" if memory.type == EngramType.hashed else "factors"
    pattern = (
        f"engram_factors.{component}.*.weight"
        if memory.share_factors
        else f"engrams.*.{component}.*.weight"
    )
    config.train_module.optim.group_overrides = [
        *(config.train_module.optim.group_overrides or []),
        OptimGroupOverride(params=[pattern], opts={"weight_decay": 0.0}),
    ]
