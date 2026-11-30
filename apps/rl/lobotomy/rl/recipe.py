"""Typed presets for the RL app, separate from native field overrides.

Environment selection is native (``--env.type=NAME``) because environments are
registered configs with their own fields, like optimizers. The recipe covers the
choices that coordinate several native fields at once.
"""

from dataclasses import dataclass
from typing import Literal

from lobotomy.config import Config

from .defaults import DEFAULT_MODEL_SHAPE


@dataclass
class Recipe(Config):
    """Presets and coordinated settings for one RL run."""

    model_shape: str = DEFAULT_MODEL_SHAPE
    """Fresh model preset; ignored when ``trainer.load_path`` supplies a checkpoint."""
    tokenizer: Literal["auto", "bytes", "dolma2", "rambley"] = "auto"
    """``auto`` uses the checkpoint's tokenizer, or bytes for a fresh model."""
    precision: Literal["fp32", "bf16-mixed"] = "fp32"
    """Forward-pass precision; parameters and optimizer state always stay FP32."""
    attention_backend: str = "torch"
    """Attention backend for generation and scoring, also applied to loaded checkpoints."""
    load_mode: Literal["continue", "resume", "weights"] = "continue"
    """Controls loading from ``trainer.load_path``: ``continue`` restores weights and
    optimizer but resets progress; ``resume`` also restores trainer progress and pending
    rollouts; ``weights`` restores weights only and requires a load path. Checkpoints in
    the save folder are always resumed with full state, regardless of this setting."""
