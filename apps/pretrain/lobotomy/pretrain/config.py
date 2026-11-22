"""Resolve and validate a Fizz recipe into a native experiment without side effects."""

import os
from copy import deepcopy
from dataclasses import dataclass, field, fields

from lobotomy.config import Config
from lobotomy.data import (
    NumpyDataLoaderBase,
    NumpyDataLoaderConfig,
    NumpyDatasetConfig,
    NumpyFSLDatasetConfig,
    NumpyPackedFSLDatasetConfig,
    NumpyPaddedFSLDatasetConfig,
    TokenizerConfig,
)
from lobotomy.io import is_url
from lobotomy.experiments.nn.engram import EngramConfig
from lobotomy.modeling.nn.rope import YaRNRoPEScalingConfig
from lobotomy.modeling.nn.transformer import (
    AttentionResidualConfig, HyperConnectionConfig, MTPConfig,
)
from lobotomy.train.optim.scheduler import Scheduler
from lobotomy.cli.script_utils import ExperimentConfig
from lobotomy.cli import Duration, LoadStrategy
from lobotomy.cli.callbacks.patch_training import PatchTrainingCallback
from lobotomy.cli.common import DurationUnit
from lobotomy.train.train_module import (
    TransformerActivationCheckpointingConfig,
    TransformerActivationCheckpointingMode,
)
from lobotomy.train.train_module.transformer.patch import PatchTrainingConfig
from lobotomy.config.command_line import CliArgs, assignments, merge

from .data import (
    DATA_MIXES,
    build_data_loader,
    build_dataset,
    get_eval_data_mix,
    get_eval_data_root,
    lm_eval_enabled,
    predownload_data,
    predownload_eval_data,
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
from .recipe import LoopRecipe, Recipe
from .reporting import RuntimeReportCallback
from .runtime import build_train_module, precision_dtypes, validate_runtime


@dataclass
class FizzConfig(ExperimentConfig):
    """Resolved experiment plus the recipe used to construct its defaults."""

    recipe: Recipe = field(default_factory=Recipe)


def _derived(config, values, path, value):
    obj = config
    parts = path.split(".")
    for part in parts[:-1]:
        obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
    explicit = any(
        k == path or k.startswith(path + ".") or path.startswith(k + ".") for k in values
    )
    if explicit and getattr(obj, parts[-1]) != value:
        raise ValueError(f"{path} conflicts with its derived value {value!r}")
    setattr(obj, parts[-1], value)


def build_config(args: CliArgs, overrides: list[str] | None = None) -> FizzConfig:
    """Resolve recipe defaults, native overrides, and dependent values before any downloads."""
    values = assignments([*args.overrides, *(overrides or [])])
    recipe = _resolve_recipe(values)
    values = {k: v for k, v in values.items() if not k.startswith("recipe.")}
    if recipe.architecture == "hnet":
        from .hnet import build_hnet_experiment

        return build_hnet_experiment(recipe, values)

    _validate_recipe(recipe)
    tokenizer = _resolve_tokenizer(recipe)
    save_folder, work_dir = _resolve_locations(values)
    data_root, eval_root = _resolve_data_roots(recipe, work_dir)
    optimizer = values.pop("train_module.optim.type", DEFAULT_OPTIMIZER)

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
    _apply_scheduler(config, values, optimizer)
    _apply_optional_model_parts(config, values)
    _apply_activation_checkpointing(config, values)
    config.trainer = config.trainer.with_callback(
        "runtime_report",
        RuntimeReportCallback(
            expected_parameter_dtype=str(precision_dtypes(recipe.precision)[0].as_pt())
        ),
    )

    config = _merge_overrides(config, values)
    work_dir = _apply_work_dir(config, values, work_dir)
    seq_len = _validate_dataset(config, values)
    _apply_block_sequence_lengths(config, recipe, values, seq_len)
    _configure_context_scaling(config, seq_len)
    _apply_vocab_size(config, values)
    _apply_engram_defaults(config, values)
    configure_engram(recipe, config.model, config.dataset.tokenizer)
    _configure_optimizer_groups(config, values)
    _apply_eval_callback_defaults(config, values, seq_len, work_dir)
    _apply_load_strategy(config, values, recipe)
    _validate_schedule_free(config, values, optimizer)
    _configure_patch(config, values)

    validate_runtime(config, recipe)
    config.dataset.validate()
    _validate_downloads(config, data_root, eval_root)
    return config


def _resolve_recipe(values: dict[str, str]) -> Recipe:
    """Merge the ``recipe.*`` assignments onto the recipe defaults."""
    recipe_values = {k[7:]: v for k, v in values.items() if k.startswith("recipe.")}
    recipe_base = Recipe()
    if recipe_base.loop is None and any(k.startswith("loop.") for k in recipe_values):
        recipe_base.loop = LoopRecipe()
    return merge(recipe_base, recipe_values)


def _validate_recipe(recipe: Recipe) -> None:
    if recipe.data.mix not in DATA_MIXES:
        raise ValueError(f"Unknown recipe.data.mix: {recipe.data.mix}")
    if recipe.loop is not None and recipe.engram.token_id_map_path:
        raise ValueError("Looped models do not support Engram")


def _resolve_tokenizer(recipe: Recipe) -> TokenizerConfig:
    if recipe.tokenizer == "bytes":
        if recipe.download.train or recipe.download.eval:
            raise ValueError("Byte recipes use explicit shard paths, not BPE downloads")
        return TokenizerConfig.bytes()
    if DATA_MIXES[recipe.data.mix].requires_rambley_tokenizer:
        return TokenizerConfig.rambley_v1_16k()
    return TokenizerConfig.dolma2()


def _resolve_locations(values: dict[str, str]) -> tuple[str, str]:
    """The save folder and the work directory, decoded through ``Config``."""

    # Decode path values through Config, including quoted strings and null values.
    @dataclass
    class Locations(Config):
        save_folder: str | None = None
        work_dir: str | None = None

    locations = merge(
        Locations(),
        {
            k.removeprefix("trainer."): v
            for k, v in values.items()
            if k in ("trainer.save_folder", "trainer.work_dir")
        },
    )
    if not locations.save_folder:
        raise ValueError("Set --trainer.save_folder=PATH")
    work_dir = locations.work_dir or (
        "/tmp/olmo-core/dataset-cache" if is_url(locations.save_folder) else locations.save_folder
    )
    return locations.save_folder, work_dir


def _resolve_data_roots(recipe: Recipe, work_dir: str) -> tuple[str, str]:
    data_root = (
        recipe.download.directory or os.path.join(work_dir, "data")
        if recipe.download.train
        else recipe.data.root
    )
    eval_root = (
        os.path.join(recipe.download.directory or work_dir, "eval-data")
        if recipe.download.eval and lm_eval_enabled(recipe)
        else get_eval_data_root(recipe.data.mix, recipe.data.root, recipe.data.eval_root)
    )
    return data_root, eval_root


def _apply_scheduler(config: FizzConfig, values: dict[str, str], optimizer: str) -> None:
    scheduler = values.pop("train_module.scheduler.type", None)
    if scheduler is None:
        return
    if optimizer.startswith("schedule_free"):
        raise ValueError("Schedule-free optimizers manage their own schedule")
    scheduler_class = Scheduler.get_registered_class(scheduler)
    defaults = {"type": scheduler}
    if "warmup" in {f.name for f in fields(scheduler_class)}:
        defaults["warmup"] = DEFAULT_WARMUP_STEPS
    config.train_module.scheduler = Scheduler.from_dict(defaults)


def _apply_optional_model_parts(config: FizzConfig, values: dict[str, str]) -> None:
    """Enable the model parts whose presence is implied by their overrides."""
    hyper_preset = values.pop("model.hyper_connection.preset", None)
    if hyper_preset is not None:
        config.model.hyper_connection = HyperConnectionConfig.preset(hyper_preset)
    elif config.model.hyper_connection is None and any(
        k.startswith("model.hyper_connection.") for k in values
    ):
        config.model.hyper_connection = HyperConnectionConfig()
    if config.model.attention_residual is None and any(
        k.startswith("model.attention_residual.") for k in values
    ):
        config.model.attention_residual = AttentionResidualConfig()
    if config.model.mtp is None and any(k.startswith("model.mtp.") for k in values):
        config.model.mtp = MTPConfig()

    gate_type = values.pop("model.loop.residual_gate.type", None)
    if gate_type is not None:
        if config.model.loop is None:
            raise ValueError("model.loop.residual_gate.type requires recipe.loop")
        config.model.loop.residual_gate = build_residual_gate(gate_type)
    if config.model.loop is None and any(k.startswith("model.loop.") for k in values):
        raise ValueError("model.loop overrides require recipe.loop")

    if any(k.startswith("model.engram.") for k in values):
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
        and any(k.startswith("model.loop.residual_gate.") for k in values)
    ):
        raise ValueError(
            "Set recipe.loop.residual_gate or model.loop.residual_gate.type before "
            "overriding residual gate parameters"
        )


def _apply_activation_checkpointing(config: FizzConfig, values: dict[str, str]) -> None:
    if any(k.startswith("train_module.ac_config.") for k in values):
        config.train_module.ac_config = TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.budget
        )


def _merge_overrides(config: FizzConfig, values: dict[str, str]) -> FizzConfig:
    # Resolve the backbone first so a custom MTP block inherits its final dimensions,
    # precision, backend, and positional encoding before applying its own overrides.
    mtp_block_values = {k: v for k, v in values.items() if k.startswith("model.mtp.block.")}
    config = merge(config, {k: v for k, v in values.items() if k not in mtp_block_values})
    if mtp_block_values:
        assert config.model.mtp is not None
        if config.model.mtp.block is None:
            config.model.mtp.block = deepcopy(config.model.resolved_block_configs[-1])
        config = merge(config, mtp_block_values)
    return config


def _apply_work_dir(config: FizzConfig, values: dict[str, str], work_dir: str) -> str:
    if config.trainer.work_dir is None:
        config.trainer.work_dir = work_dir
    work_dir = str(config.trainer.work_dir)
    _derived(config, values, "dataset.work_dir", work_dir)
    return work_dir


def _validate_dataset(config: FizzConfig, values: dict[str, str]) -> int:
    if not isinstance(
        config.dataset,
        (NumpyFSLDatasetConfig, NumpyPaddedFSLDatasetConfig, NumpyPackedFSLDatasetConfig),
    ):
        raise TypeError("Fizz requires a fixed-sequence-length dataset")
    seq_len = config.dataset.sequence_length
    _derived(config, values, "train_module.max_sequence_length", seq_len)
    if isinstance(config.dataset, NumpyFSLDatasetConfig):
        _derived(config, values, "dataset.max_target_sequence_length", seq_len)
    return seq_len


def _apply_block_sequence_lengths(
    config: FizzConfig, recipe: Recipe, values: dict[str, str], seq_len: int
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
                _derived(config, values, hope_path, original_length)
            elif not any(k == hope_path or hope_path.startswith(k + ".") for k in values):
                rope.hope.training_sequence_length = seq_len
            if not 0 < rope.hope.training_sequence_length <= seq_len:
                raise ValueError(
                    "HoPE training_sequence_length must be positive and no greater than "
                    "dataset.sequence_length"
                )


def _apply_vocab_size(config: FizzConfig, values: dict[str, str]) -> None:
    tokenizer = config.dataset.tokenizer
    if "model.vocab_size" not in values:
        config.model.vocab_size = (
            tokenizer.vocab_size if tokenizer.backend == "bytes" else tokenizer.padded_vocab_size()
        )
    if config.model.vocab_size < tokenizer.vocab_size:
        raise ValueError("model.vocab_size must cover dataset.tokenizer.vocab_size")


def _apply_engram_defaults(config: FizzConfig, values: dict[str, str]) -> None:
    if config.model.engram is None:
        return
    tokenizer = config.dataset.tokenizer
    if "model.engram.dtype" not in values:
        config.model.engram.dtype = config.model.dtype
    if "model.engram.padding_token_id" not in values:
        config.model.engram.padding_token_id = tokenizer.pad_token_id


def _configure_optimizer_groups(config: FizzConfig, values: dict[str, str]) -> None:
    if not any(k.startswith("train_module.optim.group_overrides") for k in values):
        configure_attention_residual_optimizer(config)
        configure_gated_residual_optimizer(config)
        configure_mtp_optimizer(config)
        configure_residual_gate_optimizer(config)
    configure_engram_optimizer(config)


def _apply_eval_callback_defaults(
    config: FizzConfig, values: dict[str, str], seq_len: int, work_dir: str
) -> None:
    tokenizer = config.dataset.tokenizer
    for name in ("lm_evaluator", "downstream_evaluator"):
        callback = config.trainer.callbacks.get(name)
        if callback is None:
            continue
        if name == "lm_evaluator":
            prefix = f"trainer.callbacks.{name}.eval_dataset"
            _derived(config, values, prefix + ".sequence_length", seq_len)
            _derived(config, values, prefix + ".work_dir", work_dir)
            _derived(config, values, prefix + ".tokenizer", tokenizer)
        else:
            _derived(config, values, f"trainer.callbacks.{name}.tokenizer", tokenizer)


def _apply_load_strategy(config: FizzConfig, values: dict[str, str], recipe: Recipe) -> None:
    if not config.trainer.load_path:
        return
    _derived(config, values, "trainer.load_strategy", LoadStrategy.always)
    _derived(config, values, "trainer.load_trainer_state", recipe.load_mode == "resume")
    _derived(config, values, "trainer.load_optim_state", recipe.load_mode != "weights")


def _validate_schedule_free(config: FizzConfig, values: dict[str, str], optimizer: str) -> None:
    if not optimizer.startswith("schedule_free"):
        return
    if config.train_module.scheduler is not None:
        raise ValueError("Schedule-free optimizers manage their own schedule")
    if "train_module.optim.c_warmup_steps" not in values:
        config.train_module.optim.c_warmup_steps = 2 * config.train_module.optim.warmup_steps


def _configure_patch(config: FizzConfig, values) -> None:
    recipe = config.recipe.patch
    if isinstance(recipe.size, bool) or recipe.size < 1 or not 0 <= recipe.frac <= 1:
        raise ValueError("recipe.patch requires size >= 1 and frac in [0, 1]")
    if not recipe.frac or recipe.size == 1:
        if config.train_module.patch is not None:
            raise ValueError("Configure patch training through recipe.patch")
        return
    module = config.train_module
    if (
        config.model.name in ("moe", "normalized")
        or config.model.mtp is not None
        or config.model.engram is not None
        or module.pp_config
        or module.tp_config
        or module.cp_config
        or module.ep_config
    ):
        raise ValueError("Fizz patch training requires a dense model without MTP or Engram")
    if not isinstance(config.dataset, NumpyPackedFSLDatasetConfig) and getattr(
        config.dataset, "generate_doc_lengths", False
    ):
        raise ValueError("Document-isolated patch attention requires a packed dataset")
    if config.model.lm_head.name == "normalized":
        raise ValueError("Patch training does not support normalized LM heads")
    if any(k.startswith("train_module.patch") for k in values):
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
