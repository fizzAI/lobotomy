"""Resolve and validate a Fizz recipe into a native experiment without side effects."""

import tempfile
from copy import deepcopy
from dataclasses import dataclass, field, fields
from pathlib import Path

from lobotomy.cli import Duration, LoadStrategy
from lobotomy.cli.callbacks.patch_training import PatchTrainingCallback
from lobotomy.cli.common import DurationUnit
from lobotomy.cli.script_utils import ExperimentConfig
from lobotomy.config import Config
from lobotomy.config.command_line import CliArgs, Overrides, merge
from lobotomy.data import (
    NumpyDataLoaderBase,
    NumpyDataLoaderConfig,
    NumpyDatasetConfig,
    NumpyFSLDatasetConfig,
    NumpyPackedFSLDatasetConfig,
    NumpyPaddedFSLDatasetConfig,
    TokenizerConfig,
    predownload_data,
    predownload_eval_data,
)
from lobotomy.experiments.nn.engram import EngramConfig
from lobotomy.io import is_url
from lobotomy.modeling.nn.rope import YaRNRoPEScalingConfig
from lobotomy.modeling.nn.transformer import (
    AttentionResidualConfig,
    HyperConnectionConfig,
    MTPConfig,
)
from lobotomy.train.optim.scheduler import Scheduler
from lobotomy.train.train_module import (
    DistillationLoss,
    TransformerActivationCheckpointingConfig,
    TransformerActivationCheckpointingMode,
)
from lobotomy.train.train_module.transformer.patch import PatchTrainingConfig

from .data import (
    DATA_MIXES,
    build_data_loader,
    build_dataset,
    get_eval_data_mix,
    get_eval_data_root,
    lm_eval_enabled,
)
from .defaults import DEFAULT_OPTIMIZER, DEFAULT_SEQUENCE_LENGTH, DEFAULT_WARMUP_STEPS
from .engram import configure_engram, configure_engram_optimizer
from .evaluation import build_trainer
from .models import build_model, build_residual_gate
from .optim import (
    configure_attention_residual_optimizer,
    configure_gated_residual_optimizer,
    configure_mtp_optimizer,
    configure_residual_gate_optimizer,
)
from .recipe import DistillRecipe, GemRecipe, LoopRecipe, Recipe
from .reporting import RuntimeReportCallback
from .runtime import build_train_module, precision_dtypes, validate_runtime


@dataclass
class FizzConfig(ExperimentConfig):
    """Resolved experiment plus the recipe used to construct its defaults."""

    recipe: Recipe = field(default_factory=Recipe)


def _derived(config, overrides: Overrides, path: str, value) -> None:
    """Set a value the recipe implies, refusing to silently override the caller."""
    obj = config
    parts = path.split(".")
    for part in parts[:-1]:
        obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
    if overrides.related(path) and getattr(obj, parts[-1]) != value:
        raise ValueError(f"{path} conflicts with its derived value {value!r}")
    setattr(obj, parts[-1], value)


@dataclass
class _Locations(Config):
    """Decodes the two path overrides through ``Config``, including quotes and nulls."""

    save_folder: str | None = None
    work_dir: str | None = None


def resolve_locations(overrides: Overrides) -> tuple[str, str | None]:
    """The save folder and the work directory exactly as the caller spelled them."""
    locations = merge(_Locations(), overrides.select("trainer").only("save_folder", "work_dir"))
    if not locations.save_folder:
        raise ValueError("Set --trainer.save_folder=PATH")
    return locations.save_folder, locations.work_dir


@dataclass
class _RecipeDefaults:
    """The recipe-implied builder inputs, before the caller's overrides are merged.

    Kept together because the post-merge steps need them: the dataset root chosen here
    is what the download validation compares against, and the work directory here is
    only a fallback once ``trainer.work_dir`` has had a chance to override it.
    """

    work_dir: str
    data_root: str
    eval_root: str
    optimizer: str


def build_config(args: CliArgs, overrides: list[str] | None = None) -> FizzConfig:
    """Resolve recipe defaults, native overrides, and dependent values before any downloads.

    The work is split in two on purpose. :func:`_build_recipe_defaults` produces the
    configuration the recipe implies; the caller's overrides then replace parts of it;
    :func:`_derive_from_merged_config` fills in values that depend on the final result.
    A rule that reads a field has to live in the second phase, or it will read the
    recipe's default instead of what the caller asked for.
    """
    resolved = Overrides.parse([*args.overrides, *(overrides or [])])
    recipe = _resolve_recipe(resolved)
    resolved = resolved.drop("recipe")

    _validate_recipe(recipe)
    config, defaults = _build_recipe_defaults(recipe, resolved)
    config = _merge_overrides(config, resolved)
    _derive_from_merged_config(config, defaults, recipe, resolved)
    return config


def _build_recipe_defaults(
    recipe: Recipe, overrides: Overrides
) -> tuple[FizzConfig, _RecipeDefaults]:
    """Build the configuration the recipe implies, before the caller's overrides."""
    tokenizer = _resolve_tokenizer(recipe)
    save_folder, work_dir = _resolve_locations(overrides)
    data_root, eval_root = _resolve_data_roots(recipe, work_dir)
    optimizer = overrides.pop("train_module.optim.type", DEFAULT_OPTIMIZER)

    config = FizzConfig(
        recipe=recipe,
        model=build_model(recipe, tokenizer),
        dataset=build_dataset(recipe, tokenizer, data_root, DEFAULT_SEQUENCE_LENGTH, work_dir),
        data_loader=build_data_loader(),
        train_module=build_train_module(recipe, DEFAULT_SEQUENCE_LENGTH, optimizer),
        trainer=build_trainer(
            recipe, tokenizer, eval_root, DEFAULT_SEQUENCE_LENGTH, save_folder, work_dir
        ),
    )
    _apply_scheduler(config, overrides, optimizer)
    _apply_optional_model_parts(config, overrides)
    _apply_activation_checkpointing(config, overrides)
    config.trainer = config.trainer.with_callback(
        "runtime_report",
        RuntimeReportCallback(
            expected_parameter_dtype=str(precision_dtypes(recipe.precision)[0].as_pt())
        ),
    )
    return config, _RecipeDefaults(work_dir, data_root, eval_root, optimizer)


def _derive_from_merged_config(
    config: FizzConfig, defaults: _RecipeDefaults, recipe: Recipe, overrides: Overrides
) -> None:
    """Fill in the values that depend on the configuration the caller ended up with."""
    work_dir = _apply_work_dir(config, overrides, defaults.work_dir)
    seq_len = _validate_dataset(config, overrides)
    _apply_block_sequence_lengths(config, recipe, overrides, seq_len)
    _configure_context_scaling(config, seq_len)
    _apply_vocab_size(config, overrides)
    _apply_engram_defaults(config, overrides)
    configure_engram(recipe, config.model, config.dataset.tokenizer)
    _configure_optimizer_groups(config, overrides)
    _apply_eval_callback_defaults(config, overrides, seq_len, work_dir)
    _apply_load_strategy(config, overrides, recipe)
    _validate_schedule_free(config, overrides, defaults.optimizer)
    _configure_patch(config, overrides)
    _validate_distillation(config, overrides)
    _validate_gem(config, overrides)

    validate_runtime(config, recipe)
    config.dataset.validate()
    _validate_downloads(config, defaults.data_root, defaults.eval_root)


def _resolve_recipe(overrides: Overrides) -> Recipe:
    """Merge the ``recipe.*`` assignments onto the recipe defaults."""
    recipe_values = overrides.select("recipe")
    recipe_base = Recipe()
    if recipe_base.loop is None and recipe_values.under("loop"):
        recipe_base.loop = LoopRecipe()
    if recipe_base.gem is None and recipe_values.under("gem"):
        recipe_base.gem = GemRecipe()
    if recipe_base.distill is None and recipe_values.under("distill"):
        recipe_base.distill = DistillRecipe()
    return merge(recipe_base, recipe_values)


def _validate_recipe(recipe: Recipe) -> None:
    if recipe.data.mix not in DATA_MIXES:
        raise ValueError(f"Unknown recipe.data.mix: {recipe.data.mix}")
    if recipe.loop is not None and recipe.engram.token_id_map_path:
        raise ValueError("Looped models do not support Engram")
    if recipe.distill is not None:
        if not recipe.distill.teacher:
            raise ValueError("Set --recipe.distill.teacher=PATH to enable distillation")
        if recipe.loop is not None:
            raise ValueError("Distillation does not support looped transformers")


def _resolve_tokenizer(recipe: Recipe) -> TokenizerConfig:
    if recipe.tokenizer == "bytes":
        if recipe.download.train or recipe.download.eval:
            raise ValueError("Byte recipes use explicit shard paths, not BPE downloads")
        return TokenizerConfig.bytes()
    if DATA_MIXES[recipe.data.mix].requires_rambley_tokenizer:
        return TokenizerConfig.rambley_v1_16k()
    return TokenizerConfig.dolma2()


def _resolve_locations(overrides: Overrides) -> tuple[str, str]:
    """The save folder and the work directory to use, including the work-dir fallback."""
    save_folder, work_dir = resolve_locations(overrides)
    return save_folder, work_dir or (
        str(Path(tempfile.gettempdir()) / "olmo-core" / "dataset-cache")
        if is_url(save_folder)
        else save_folder
    )


def _resolve_data_roots(recipe: Recipe, work_dir: str) -> tuple[str, str]:
    data_root = (
        recipe.download.directory or str(Path(work_dir) / "data")
        if recipe.download.train
        else recipe.data.root
    )
    eval_root = (
        str(Path(recipe.download.directory or work_dir) / "eval-data")
        if recipe.download.eval and lm_eval_enabled(recipe)
        else get_eval_data_root(recipe.data.mix, recipe.data.root, recipe.data.eval_root)
    )
    return data_root, eval_root


def _apply_scheduler(config: FizzConfig, overrides: Overrides, optimizer: str) -> None:
    scheduler = overrides.pop("train_module.scheduler.type")
    if scheduler is None:
        return
    if optimizer.startswith("schedule_free"):
        raise ValueError("Schedule-free optimizers manage their own schedule")
    scheduler_class = Scheduler.get_registered_class(scheduler)
    defaults = {"type": scheduler}
    if "warmup" in {f.name for f in fields(scheduler_class)}:
        defaults["warmup"] = DEFAULT_WARMUP_STEPS
    config.train_module.scheduler = Scheduler.from_dict(defaults)


def _apply_optional_model_parts(config: FizzConfig, overrides: Overrides) -> None:
    """Enable the model parts whose presence is implied by their overrides."""
    hyper_preset = overrides.pop("model.hyper_connection.preset")
    if hyper_preset is not None:
        config.model.hyper_connection = HyperConnectionConfig.preset(hyper_preset)
    elif config.model.hyper_connection is None and overrides.under("model.hyper_connection"):
        config.model.hyper_connection = HyperConnectionConfig()
    if config.model.attention_residual is None and overrides.under("model.attention_residual"):
        config.model.attention_residual = AttentionResidualConfig()
    if config.model.mtp is None and overrides.under("model.mtp"):
        config.model.mtp = MTPConfig()

    gate_type = overrides.pop("model.loop.residual_gate.type")
    if gate_type is not None:
        if config.model.loop is None:
            raise ValueError("model.loop.residual_gate.type requires recipe.loop")
        config.model.loop.residual_gate = build_residual_gate(gate_type)
    if config.model.loop is None and overrides.under("model.loop"):
        raise ValueError("model.loop overrides require recipe.loop")

    if overrides.under("model.engram"):
        config.model.engram = EngramConfig(
            dtype=config.model.dtype, padding_token_id=config.dataset.tokenizer.pad_token_id
        )
    if config.model.loop is not None and (
        config.model.engram is not None or config.model.attention_residual is not None
    ):
        raise ValueError("Looped models do not support Engram or attention residuals")
    if (
        config.model.loop is not None
        and config.model.loop.residual_gate is None
        and overrides.under("model.loop.residual_gate")
    ):
        raise ValueError(
            "Set recipe.loop.residual_gate or model.loop.residual_gate.type before "
            "overriding residual gate parameters"
        )


def _apply_activation_checkpointing(config: FizzConfig, overrides: Overrides) -> None:
    if overrides.under("train_module.ac_config"):
        config.train_module.ac_config = TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.budget
        )


def _merge_overrides(config: FizzConfig, overrides: Overrides) -> FizzConfig:
    # Resolve the backbone first so a custom MTP block inherits its final dimensions,
    # precision, backend, and positional encoding before applying its own overrides.
    mtp_block_overrides = overrides.matching("model.mtp.block")
    config = merge(config, overrides.drop("model.mtp.block"))
    if mtp_block_overrides:
        assert config.model.mtp is not None
        if config.model.mtp.block is None:
            config.model.mtp.block = deepcopy(config.model.resolved_block_configs[-1])
        config = merge(config, mtp_block_overrides)
    return config


def _apply_work_dir(config: FizzConfig, overrides: Overrides, work_dir: str) -> str:
    if config.trainer.work_dir is None:
        config.trainer.work_dir = work_dir
    work_dir = str(config.trainer.work_dir)
    _derived(config, overrides, "dataset.work_dir", work_dir)
    return work_dir


def _validate_dataset(config: FizzConfig, overrides: Overrides) -> int:
    if not isinstance(
        config.dataset,
        (NumpyFSLDatasetConfig, NumpyPaddedFSLDatasetConfig, NumpyPackedFSLDatasetConfig),
    ):
        raise TypeError("Fizz requires a fixed-sequence-length dataset")
    seq_len = config.dataset.sequence_length
    _derived(config, overrides, "train_module.max_sequence_length", seq_len)
    if isinstance(config.dataset, NumpyFSLDatasetConfig):
        _derived(config, overrides, "dataset.max_target_sequence_length", seq_len)
    return seq_len


def _apply_block_sequence_lengths(
    config: FizzConfig, recipe: Recipe, overrides: Overrides, seq_len: int
) -> None:
    """Derive every block's HoPE training length from the recipe or the dataset."""
    blocks = (
        [("model.block", config.model.block)]
        if not isinstance(config.model.block, dict)
        else [(f"model.block.{key}", block) for key, block in config.model.block.items()]
    )
    blocks += [
        (f"model.block_overrides.{key}", block)
        for key, block in (config.model.block_overrides or {}).items()
    ]
    if config.model.mtp is not None and config.model.mtp.block is not None:
        blocks.append(("model.mtp.block", config.model.mtp.block))
    for path, block in blocks:
        rope = block.sequence_mixer.rope
        if rope is not None and rope.hope is not None:
            hope_path = f"{path}.sequence_mixer.rope.hope.training_sequence_length"
            original_length = recipe.context.original_sequence_length
            if original_length is not None:
                _derived(config, overrides, hope_path, original_length)
            elif not overrides.related(hope_path):
                rope.hope.training_sequence_length = seq_len
            if not 0 < rope.hope.training_sequence_length <= seq_len:
                raise ValueError(
                    "HoPE training_sequence_length must be positive and no greater than "
                    "dataset.sequence_length"
                )


def _apply_vocab_size(config: FizzConfig, overrides: Overrides) -> None:
    tokenizer = config.dataset.tokenizer
    if not overrides.at("model.vocab_size"):
        config.model.vocab_size = (
            tokenizer.vocab_size if tokenizer.backend == "bytes" else tokenizer.padded_vocab_size()
        )
    if config.model.vocab_size < tokenizer.vocab_size:
        raise ValueError("model.vocab_size must cover dataset.tokenizer.vocab_size")


def _apply_engram_defaults(config: FizzConfig, overrides: Overrides) -> None:
    if config.model.engram is None:
        return
    tokenizer = config.dataset.tokenizer
    if not overrides.at("model.engram.dtype"):
        config.model.engram.dtype = config.model.dtype
    if not overrides.at("model.engram.padding_token_id"):
        config.model.engram.padding_token_id = tokenizer.pad_token_id


def _configure_optimizer_groups(config: FizzConfig, overrides: Overrides) -> None:
    if not overrides.under("train_module.optim.group_overrides"):
        configure_attention_residual_optimizer(config)
        configure_gated_residual_optimizer(config)
        configure_mtp_optimizer(config)
        configure_residual_gate_optimizer(config)
    configure_engram_optimizer(config)


def _apply_eval_callback_defaults(
    config: FizzConfig, overrides: Overrides, seq_len: int, work_dir: str
) -> None:
    tokenizer = config.dataset.tokenizer
    for name in ("lm_evaluator", "downstream_evaluator"):
        callback = config.trainer.callbacks.get(name)
        if callback is None:
            continue
        if name == "lm_evaluator":
            prefix = f"trainer.callbacks.{name}.eval_dataset"
            _derived(config, overrides, prefix + ".sequence_length", seq_len)
            _derived(config, overrides, prefix + ".work_dir", work_dir)
            _derived(config, overrides, prefix + ".tokenizer", tokenizer)
        else:
            _derived(config, overrides, f"trainer.callbacks.{name}.tokenizer", tokenizer)


def _apply_load_strategy(config: FizzConfig, overrides: Overrides, recipe: Recipe) -> None:
    if not config.trainer.load_path:
        return
    _derived(config, overrides, "trainer.load_strategy", LoadStrategy.always)
    _derived(config, overrides, "trainer.load_trainer_state", recipe.load_mode == "resume")
    _derived(config, overrides, "trainer.load_optim_state", recipe.load_mode != "weights")


def _validate_schedule_free(config: FizzConfig, overrides: Overrides, optimizer: str) -> None:
    if not optimizer.startswith("schedule_free"):
        return
    if config.train_module.scheduler is not None:
        raise ValueError("Schedule-free optimizers manage their own schedule")
    if not overrides.at("train_module.optim.c_warmup_steps"):
        config.train_module.optim.c_warmup_steps = 2 * config.train_module.optim.warmup_steps


def _configure_patch(config: FizzConfig, overrides: Overrides) -> None:
    recipe = config.recipe.patch
    if isinstance(recipe.size, bool) or recipe.size < 1 or not 0 <= recipe.frac <= 1:
        raise ValueError("recipe.patch requires size >= 1 and frac in [0, 1]")
    if not recipe.frac or recipe.size == 1:
        if config.train_module.patch is not None:
            raise ValueError("Configure patch training through recipe.patch")
        return
    module = config.train_module
    if config.model.mtp is not None or config.model.engram is not None:
        raise ValueError("Fizz patch training requires a dense model without MTP or Engram")
    if not isinstance(config.dataset, NumpyPackedFSLDatasetConfig) and getattr(
        config.dataset, "generate_doc_lengths", False
    ):
        raise ValueError("Document-isolated patch attention requires a packed dataset")
    if overrides.under("train_module.patch"):
        raise ValueError("Configure patch training through recipe.patch")
    duration = config.trainer.max_duration
    batch = config.data_loader.global_batch_size
    if duration.unit == DurationUnit.epochs:
        module.patch = PatchTrainingConfig(size=recipe.size, batch_size=batch)
    else:
        tokens = duration.value * batch if duration.unit == DurationUnit.steps else duration.value
        module.patch = PatchTrainingConfig.from_budget(
            size=recipe.size,
            frac=recipe.frac,
            tokens=tokens,
            batch_size=batch,
        )
        config.trainer.max_duration = Duration.steps(module.patch.total_steps)
    config.trainer = config.trainer.with_callback("patch_training", PatchTrainingCallback())
    if config.recipe.distill is not None:
        raise ValueError("Distillation does not support patch training")


def _validate_distillation(config: FizzConfig, overrides: Overrides) -> None:
    if config.recipe.distill is None:
        if config.train_module.distillation is not None:
            raise ValueError("Configure distillation through recipe.distill")
        if overrides.under("train_module.distillation"):
            raise ValueError("Configure distillation through recipe.distill")
        return
    distillation = config.train_module.distillation
    if distillation is None:
        raise ValueError("recipe.distill requires a distillation train module configuration")
    if config.model.mtp is not None:
        raise ValueError("Distillation does not support multi-token prediction")
    if config.model.loop is not None:
        raise ValueError("Distillation does not support looped transformers")
    if config.train_module.npu_graph:
        raise ValueError("Distillation does not support NPU graph replay")
    if config.train_module.float8_config is not None and config.train_module.float8_config.enabled:
        raise ValueError("Distillation does not support float8 training")
    if config.train_module.patch is not None:
        raise ValueError("Distillation does not support patch training")
    if (
        distillation.loss == DistillationLoss.topk_kl
        and distillation.top_k > config.model.vocab_size
    ):
        raise ValueError(
            f"recipe.distill.top_k ({distillation.top_k}) must not exceed "
            f"model.vocab_size ({config.model.vocab_size})"
        )


def _validate_gem(config: FizzConfig, overrides: Overrides) -> None:
    if config.recipe.gem is None:
        if config.train_module.gem is not None or overrides.under("train_module.gem"):
            raise ValueError("Configure GEM through recipe.gem")
        return
    gem = config.train_module.gem
    if gem is None:
        raise ValueError("recipe.gem requires a GEM train module configuration")
    if config.model.mtp is not None:
        raise ValueError("GEM does not support multi-token prediction")
    if config.train_module.patch is not None:
        raise ValueError("GEM does not support patch training")
    if config.train_module.distillation is not None:
        raise ValueError("GEM cannot be combined with distillation")
    if gem.top_k > config.model.vocab_size:
        raise ValueError(
            f"recipe.gem.top_k ({gem.top_k}) must not exceed model.vocab_size "
            f"({config.model.vocab_size})"
        )


def configure_patch_dataset(
    config: FizzConfig, dataset_config: NumpyDatasetConfig, loader_config: NumpyDataLoaderConfig
) -> None:
    """Scale one raw batch to ``patch.size`` transformer blocks for patch training.

    The loader yields one long block per micro-batch, and the dataset packs each block so
    that every patch window stays inside a single document. Mutates both configs.
    """
    patch = config.train_module.patch
    if patch is None:
        return
    dataset_config.sequence_length *= patch.size
    if isinstance(dataset_config, NumpyPackedFSLDatasetConfig):
        dataset_config.document_length_multiple = patch.size
    if isinstance(dataset_config, NumpyFSLDatasetConfig):
        dataset_config.max_target_sequence_length = dataset_config.sequence_length
    loader_config.global_batch_size *= patch.size


def resolve_patch_schedule(config: FizzConfig, data_loader: NumpyDataLoaderBase) -> None:
    """Resolve epoch-based patch budgets from the prepared raw-block loader.

    Count the tokens the loader can actually yield, including padding and repeated
    sources, after its usual incomplete-batch truncation. Shard contents need not be
    scanned beyond the normal dataset preparation.
    """
    if config.train_module.patch is None or config.trainer.max_duration.unit != DurationUnit.epochs:
        return
    batches = data_loader.total_batches
    if batches is None or batches < 1:
        raise ValueError("Cannot infer a patch budget without a complete datamix batch")
    tokens = config.trainer.max_duration.value * batches * data_loader.global_batch_size
    config.train_module.patch = PatchTrainingConfig.from_budget(
        size=config.recipe.patch.size,
        frac=config.recipe.patch.frac,
        tokens=tokens,
        batch_size=config.data_loader.global_batch_size,
    )
    config.trainer.max_duration = Duration.steps(config.train_module.patch.total_steps)


def _configure_context_scaling(config: FizzConfig, seq_len: int) -> None:
    context = config.recipe.context
    original_length = context.original_sequence_length
    if original_length is not None and not 0 < original_length <= seq_len:
        raise ValueError(
            "recipe.context.original_sequence_length must be positive and <= sequence length"
        )
    if context.scaling == "none":
        return
    if config.model.loop is not None:
        raise ValueError("YaRN context scaling does not support looped transformers")
    if original_length is None:
        raise ValueError("YaRN requires recipe.context.original_sequence_length")
    if isinstance(config.model.block, dict):
        raise TypeError("Fizz YaRN requires a single block config with optional block_overrides")
    scaling = YaRNRoPEScalingConfig(
        factor=seq_len / original_length,
        old_context_len=original_length,
        beta_fast=context.beta_fast,
        beta_slow=context.beta_slow,
    )

    def scale_block(block, layer_idx):
        attention = block.sequence_mixer
        window = attention.sliding_window
        if (
            context.full_attn_layers_only
            and window is not None
            and window.should_use_swa(layer_idx, config.model.n_layers)
        ):
            return block
        if attention.rope is None:
            raise ValueError("YaRN requires rotary embeddings on the layers being scaled")
        if attention.rope.scaling is not None and attention.rope.scaling != scaling:
            raise ValueError("Native rotary scaling conflicts with recipe.context.scaling")
        block = deepcopy(block)
        block.sequence_mixer.rope.scaling = scaling
        return block

    overrides = dict(config.model.block_overrides or {})
    for idx, block in enumerate(config.model.resolved_block_configs):
        scaled = scale_block(block, idx)
        if scaled is not block:
            overrides[idx] = scaled
    config.model.block_overrides = overrides or None
    if config.model.mtp is not None and config.model.mtp.block is not None:
        config.model.mtp.block = scale_block(config.model.mtp.block, config.model.n_layers - 1)


def _validate_downloads(config: FizzConfig, data_root: str, eval_root: str) -> None:
    recipe = config.recipe
    datasets = []
    if recipe.download.train:
        datasets.append((config.dataset, DATA_MIXES[recipe.data.mix], data_root))
    if recipe.download.eval and "lm_evaluator" in config.trainer.callbacks:
        datasets.append(
            (
                config.trainer.callbacks["lm_evaluator"].eval_dataset,
                get_eval_data_mix(recipe.data.mix),
                eval_root,
            )
        )
    for dataset, mix, root in datasets:
        if dataset.paths or dataset.mix != mix or str(dataset.mix_base_dir) != root:
            raise ValueError(
                "Automatic downloads require the recipe-selected dataset mix and paths"
            )
        if dataset.tokenizer != config.dataset.tokenizer:
            raise ValueError("Automatic downloads require matching dataset tokenizers")
    expected_tokenizer = (
        TokenizerConfig.rambley_v1_16k()
        if DATA_MIXES[recipe.data.mix].requires_rambley_tokenizer
        else TokenizerConfig.dolma2()
    )
    if datasets and config.dataset.tokenizer != expected_tokenizer:
        raise ValueError("Automatic downloads require the recipe-selected tokenizer")
    if recipe.download.train and not config.dataset.mix_override_roots:
        raise ValueError("recipe.download.train requires dataset.mix_override_roots=true")


def prepare_data(config: FizzConfig) -> None:
    """Download selected data only after the complete experiment has been validated."""
    recipe = config.recipe
    tokenizer = config.dataset.tokenizer.identifier
    assert tokenizer is not None
    if recipe.download.train:
        predownload_data(
            DATA_MIXES[recipe.data.mix],
            recipe.data.root,
            tokenizer,
            str(config.dataset.mix_base_dir),
            recipe.download.workers,
            recipe.download.batch_size,
        )
    if recipe.download.eval and "lm_evaluator" in config.trainer.callbacks:
        predownload_eval_data(
            get_eval_data_root(recipe.data.mix, recipe.data.root, recipe.data.eval_root),
            tokenizer,
            str(config.trainer.callbacks["lm_evaluator"].eval_dataset.mix_base_dir),
            recipe.download.workers,
            recipe.download.batch_size,
            mix=get_eval_data_mix(recipe.data.mix),
        )
