"""Models configuration for Fizz pretraining."""

from dataclasses import replace
from typing import Any

from lobotomy.data import TokenizerConfig
from lobotomy.modeling.nn.attention import (
    AttentionBackendName,
    AttentionType,
    SlidingWindowAttentionConfig,
)
from lobotomy.modeling.nn.dropout import DropoutConfig, DropoutType
from lobotomy.modeling.nn.rope import HoPEConfig
from lobotomy.modeling.nn.transformer import (
    DynamicSigmoidResidualGateConfig,
    InfiLoopResidualGateConfig,
    LoopConfig,
    LoopResidualGateConfig,
    SigmoidResidualGateConfig,
    TransformerBlockConfig,
    TransformerBlockType,
    TransformerConfig,
    TransformerType,
)
from lobotomy.runtime.dtypes import DType

from .defaults import DEFAULT_SEQUENCE_LENGTH
from .recipe import LoopRecipe, Recipe, RegularizationRecipe

MODEL_SHAPES: dict[str, dict[str, Any]] = {
    "50m-v3": {
        "d_model": 448,
        "n_layers": 18,
        "n_heads": 16,
        "n_kv_heads": 2,
        "head_dim": 64,
        "hidden_size_multiplier": 0.9375,  # resolves to FFN width 1120 (2.5x d_model)
        "hidden_size_multiple_of": 16,
    },
    "350m-v3": {
        "d_model": 1024,
        "n_layers": 28,
        "n_heads": 16,
        "n_kv_heads": 2,
        "head_dim": 128,
        "hidden_size_multiplier": 0.9375,  # resolves to FFN width 2560 (2.5x d_model)
        "hidden_size_multiple_of": 16,
    },
    "10m-v3": {
        "d_model": 192,
        "n_layers": 16,
        "n_heads": 12,
        "n_kv_heads": 2,
        "head_dim": 32,
        "hidden_size_multiplier": 0.9375,  # resolves to FFN width 480 (2.5x d_model)
        "hidden_size_multiple_of": 16,
    },
    "150m-v3.1": {
        "d_model": 768,
        "n_layers": 23,
        "n_heads": 16,
        "n_kv_heads": 2,
        "head_dim": 64,
        "hidden_size_multiplier": 0.9375,  # resolves to FFN width 2560 (2.5x d_model)
        "hidden_size_multiple_of": 16,
    },
    "sub-3m-v4": {
        "d_model": 72,
        "n_layers": 21,
        "n_heads": 4,
        "n_kv_heads": 4,
        "head_dim": 32,
        "hidden_size_multiplier": 0.9375,  # resolves to FFN width 2560 (2.5x d_model)
        "hidden_size_multiple_of": 16,
    },
}


def build_attention(
    variant: str, *, model_shape: str
) -> tuple[AttentionType, SlidingWindowAttentionConfig | None]:
    """Build standard attention with optional sliding windows."""
    if model_shape not in MODEL_SHAPES:
        raise ValueError(f"Unknown model shape: {model_shape}")
    if variant == "default_noswa":
        return AttentionType.default, None
    if variant == "128swa":
        return AttentionType.default, SlidingWindowAttentionConfig(
            force_full_attention_on_first_layer=False,
            force_full_attention_on_last_layer=True,
            pattern=[128, 128, -1],
        )
    if variant != "default_swa":
        raise ValueError(f"Unknown attention variant: {variant}")
    return AttentionType.default, SlidingWindowAttentionConfig(
        force_full_attention_on_first_layer=False,
        force_full_attention_on_last_layer=True,
        pattern=[512, 512, -1],
    )


def build_residual_gate(name: str) -> LoopResidualGateConfig | None:
    """Build the loop residual gate selected by name."""
    if name == "none":
        return None
    if name == "infiloop":
        return InfiLoopResidualGateConfig()
    if name == "dynamic_sigmoid":
        return DynamicSigmoidResidualGateConfig()
    if name == "sigmoid":
        return SigmoidResidualGateConfig()
    raise ValueError(
        f"Unknown recipe.loop.residual_gate: {name}; "
        "choose none, infiloop, sigmoid, or dynamic_sigmoid"
    )


def build_loop(loop: LoopRecipe, shape_layers: int) -> tuple[LoopConfig, int]:
    """Build the loop config and the unique block count it requires."""
    num_loop_blocks = shape_layers if loop.num_loop_blocks is None else loop.num_loop_blocks
    config = LoopConfig(
        loop_counts=list(loop.loop_counts),
        num_prelude_blocks=loop.num_prelude_blocks,
        num_loop_blocks=num_loop_blocks,
        num_coda_blocks=loop.num_coda_blocks,
        eval_loop_counts=loop.eval_loop_counts,
        loop_count_weights=loop.loop_count_weights,
        residual_gate=build_residual_gate(loop.residual_gate),
    )
    return config, loop.num_prelude_blocks + num_loop_blocks + loop.num_coda_blocks


def apply_regularization(
    config: TransformerConfig, regularization: RegularizationRecipe
) -> TransformerConfig:
    """Set the dropout that the regularization recipe selects on every block config."""
    if regularization.dropout == "none":
        return config

    def apply(block: TransformerBlockConfig) -> TransformerBlockConfig:
        if regularization.dropout == "pre_norm":
            return replace(block, dropout=regularization.p)
        name = DropoutType.vpad if regularization.dropout == "vpad" else DropoutType.standard
        return replace(block, branch_input_dropout=DropoutConfig(name=name, p=regularization.p))

    assert not isinstance(config.block, dict)
    overrides = config.block_overrides
    return replace(
        config,
        block=apply(config.block),
        block_overrides=None if overrides is None else {i: apply(b) for i, b in overrides.items()},
    )


def build_model(recipe: Recipe, tokenizer_config: TokenizerConfig) -> TransformerConfig:
    """Build the selected transformer preset."""
    _, sliding_window = build_attention(recipe.attention, model_shape=recipe.model_shape)
    options: dict[str, Any] = {
        "hidden_size_multiplier": 2.5,
        "head_dim": 32,
        "qk_norm": True,
        "rope_theta": 10_000 if recipe.positional_encoding == "hope" else 500_000,
        "layer_norm_eps": 1e-6,
        "sliding_window": sliding_window,
        "vocab_size": tokenizer_config.vocab_size
        if tokenizer_config.backend == "bytes"
        else tokenizer_config.padded_vocab_size(),
        "attn_backend": AttentionBackendName.flash_4,
        "dtype": DType.bfloat16 if recipe.precision == "bf16-native" else DType.float32,
        "tie_word_embeddings": True,
        "residual_dtype": None,
        "block_name": TransformerBlockType.default,
    }
    options.update(MODEL_SHAPES[recipe.model_shape])
    # llama_like constructs these itself; passing them through **kwargs would
    # supply duplicate constructor arguments. Apply explicit replacements afterwards.
    replacements = {
        key: options.pop(key) for key in ("block", "lm_head", "block_overrides") if key in options
    }
    if "block_mods" in options and "block_overrides" in replacements:
        raise ValueError("Set block_mods or block_overrides, not both")
    if "block" in replacements and "block_pattern" in options:
        replacements["block_pattern"] = options.pop("block_pattern")
    if recipe.loop is not None:
        loop, n_layers = build_loop(recipe.loop, int(options["n_layers"]))
        options["n_layers"] = n_layers
        options["name"] = TransformerType.looped
        options["loop"] = loop
    model = TransformerConfig.llama_like(**options)
    if replacements:
        model = replace(model, **replacements)

    if recipe.positional_encoding == "hope":
        assert not isinstance(model.block, dict)
        # pyrefly: ignore [missing-attribute]
        assert model.block.sequence_mixer.rope is not None
        # pyrefly: ignore [missing-attribute]
        model.block.sequence_mixer.rope.hope = HoPEConfig(
            training_sequence_length=DEFAULT_SEQUENCE_LENGTH
        )

    return apply_regularization(model, recipe.regularization)
