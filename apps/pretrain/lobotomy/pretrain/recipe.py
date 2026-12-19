"""Typed choices used to construct a native OLMo experiment."""

from dataclasses import dataclass, field
from typing import Literal

from lobotomy.config import Config
from lobotomy.train.train_module import DistillationDirection, DistillationLoss

from .defaults import DEFAULT_DATA_MIX, DEFAULT_MODEL_SHAPE, DEFAULT_PREDOWNLOAD_WORKERS


@dataclass
class DataRecipe(Config):
    """Named training mix and remote source locations."""

    paths: list[str] | None = None
    eval_paths: list[str] | None = None
    mix: str = DEFAULT_DATA_MIX
    root: str = "https://olmo-data.org"
    eval_root: str | None = None
    mode: Literal["chunk", "truncate", "pack"] = "chunk"
    """Chunk the token stream, truncate and pad documents, or pack documents into sequences."""


@dataclass
class DownloadRecipe(Config):
    """Optional local staging of training and evaluation shards."""

    train: bool = False
    eval: bool = False
    directory: str | None = None
    workers: int = DEFAULT_PREDOWNLOAD_WORKERS
    batch_size: int = 256


@dataclass
class EvalRecipe(Config):
    """Select evaluation callbacks; each callback owns its interval."""

    ppl: bool | Literal["auto"] = "auto"
    downstream: bool = False


@dataclass
class EngramRecipe(Config):
    """Local canonical token-ID mapping for optional Engram memory."""

    token_id_map_path: str | None = None


@dataclass
class ContextRecipe(Config):
    """Extend context while retaining the checkpoint's original positional frequency grid."""

    original_sequence_length: int | None = None
    """Original HoPE cutoff length and YaRN reference length; required for YaRN."""
    scaling: Literal["none", "yarn"] = "none"
    """Derive YaRN's factor from dataset.sequence_length / original_sequence_length."""
    beta_fast: int = 32
    beta_slow: int = 1
    full_attn_layers_only: bool = True
    """Keep sliding attention layers unscaled, matching the OLMo long-context recipes."""


@dataclass
class LoopRecipe(Config):
    """Looped transformer: a shared body run for a sampled number of iterations."""

    loop_counts: list[int] = field(default_factory=lambda: [2, 4])
    """Loop counts sampled per training micro-batch."""
    num_prelude_blocks: int = 0
    num_loop_blocks: int | None = None
    """Loop body size, defaulting to the model shape's layer count."""
    num_coda_blocks: int = 0
    eval_loop_counts: list[int] | None = None
    loop_count_weights: list[float] | None = None
    residual_gate: Literal["none", "infiloop", "sigmoid", "dynamic_sigmoid"] = "none"
    """Residual gating applied to each loop iteration's residual update."""


@dataclass
class PatchRecipe(Config):
    """Use patch prediction for a fraction of the total raw-token budget."""

    size: int = 4
    frac: float = 0.0


@dataclass
class RegularizationRecipe(Config):
    """Dropout during training. Weight decay is a field of the optimizer instead."""

    dropout: Literal["none", "pre_norm", "pre_linear", "vpad"] = "none"
    """
    ``pre_norm`` masks each branch output before it joins the residual stream. ``pre_linear``
    masks each normalized branch input instead, and ``vpad`` does the same with a mask that
    keeps the variance of the normalized activation.
    """
    p: float = 0.1
    """The probability of dropping each element."""


@dataclass
class GemRecipe(Config):
    """GEM embedding-mixture alignment regularization."""

    top_k: int = 64
    coef: float = 0.1


@dataclass
class DistillRecipe(Config):
    """Off-policy KL distillation from a frozen teacher checkpoint."""

    teacher: str | None = None
    """Teacher checkpoint step directory, or a run folder containing step checkpoints."""
    loss: DistillationLoss = DistillationLoss.full_kl
    direction: DistillationDirection = DistillationDirection.forward
    top_k: int = 64
    temperature: float = 1.0
    kl_coef: float = 1.0
    ce_coef: float = 0.0


@dataclass
class Recipe(Config):
    """Presets and coordinated settings, separate from native field overrides."""

    tokenizer: Literal["auto", "bytes"] = "auto"
    model_shape: str = DEFAULT_MODEL_SHAPE
    attention: Literal["default_swa", "default_noswa", "128swa"] = "default_swa"
    positional_encoding: Literal["hope", "rope"] = "hope"
    precision: Literal["bf16-mixed", "fp32", "bf16-native"] = "bf16-mixed"
    parallelism: Literal["auto", "single", "ddp", "fsdp"] = "auto"
    load_mode: Literal["continue", "resume", "weights"] = "continue"
    context: ContextRecipe = field(default_factory=ContextRecipe)
    data: DataRecipe = field(default_factory=DataRecipe)
    download: DownloadRecipe = field(default_factory=DownloadRecipe)
    eval: EvalRecipe = field(default_factory=EvalRecipe)
    engram: EngramRecipe = field(default_factory=EngramRecipe)
    patch: PatchRecipe = field(default_factory=PatchRecipe)
    regularization: RegularizationRecipe = field(default_factory=RegularizationRecipe)
    loop: LoopRecipe | None = None
    """Optional looped transformer replacing the standard dense model; set any loop field
    to enable it, or ``recipe.loop=null`` to disable."""
    gem: GemRecipe | None = None
    """Optional GEM alignment regularization; set any field to enable it."""
    distill: DistillRecipe | None = None
    """Optional KL distillation from a frozen teacher; set any field to enable it."""
