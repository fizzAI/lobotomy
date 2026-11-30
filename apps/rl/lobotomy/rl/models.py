"""Fresh model presets and checkpoint architecture recovery for the RL app."""

from typing import Any

from lobotomy.cli.checkpoint import Checkpointer
from lobotomy.data import TokenizerConfig
from lobotomy.io import file_exists, join_path
from lobotomy.modeling.distributed.checkpoint import load_experiment_config_from_checkpoint
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.runtime.dtypes import DType

from .recipe import Recipe

MODEL_SHAPES: dict[str, dict[str, Any]] = {
    # A few hundred thousand parameters with a byte vocabulary: quick CPU runs that
    # still exercise generation, rewards, and checkpointing end to end.
    "toy": {"d_model": 64, "n_layers": 2, "n_heads": 2, "n_kv_heads": 1},
    # Roughly ten million parameters with a 16k vocabulary, for real single-device runs.
    "10m": {"d_model": 192, "n_layers": 8, "n_heads": 6, "n_kv_heads": 2},
}


def build_model(recipe: Recipe, tokenizer: TokenizerConfig) -> TransformerConfig:
    """Build a fresh FP32 policy preset; RL keeps parameters in FP32 regardless."""
    if recipe.model_shape not in MODEL_SHAPES:
        raise ValueError(
            f"Unknown recipe.model_shape: {recipe.model_shape}; choose from {sorted(MODEL_SHAPES)}"
        )
    options: dict[str, Any] = {
        "hidden_size_multiplier": 2.5,
        "hidden_size_multiple_of": 16,
        "head_dim": 32,
        "qk_norm": True,
        "rope_theta": 10_000,
        "layer_norm_eps": 1e-6,
        "vocab_size": tokenizer.vocab_size
        if tokenizer.backend == "bytes"
        else tokenizer.padded_vocab_size(),
        "attn_backend": AttentionBackendName(recipe.attention_backend),
        "dtype": DType.float32,
        "tie_word_embeddings": True,
    }
    options.update(MODEL_SHAPES[recipe.model_shape])
    return TransformerConfig.llama_like(**options)


def apply_attention_backend(config: TransformerConfig, backend: str) -> None:
    """Set the attention backend on every block, including checkpoint architectures.

    Generation and scoring run on the training device, which may not support the
    backend a checkpoint was pretrained with; the backend is an execution choice,
    not part of the objective.
    """
    name = AttentionBackendName(backend)

    def override(part) -> None:
        mixer = getattr(part, "sequence_mixer", None) or getattr(part, "attention", None)
        if mixer is not None and hasattr(mixer, "backend"):
            mixer.backend = name

    config.apply(override)


def checkpoint_model_and_tokenizer(path: str) -> tuple[TransformerConfig, TokenizerConfig]:
    """Recover the architecture and tokenizer a checkpoint was trained with.

    Accepts a step checkpoint directory or a run folder containing step checkpoints.
    """
    if not any(file_exists(join_path(path, p)) for p in (".metadata", "model_and_optim/.metadata")):
        path = Checkpointer.latest_checkpoint(path)
    config = load_experiment_config_from_checkpoint(path)
    return (
        TransformerConfig.from_dict(config["model"]),
        TokenizerConfig.from_dict(config["dataset"]["tokenizer"]),
    )
