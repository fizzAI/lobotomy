"""Resolve the RL recipe into a native experiment without building models or data."""

import os
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path

from lobotomy.cli import Duration, LoadStrategy
from lobotomy.cli.callbacks import CheckpointerCallback, ConfigSaverCallback, WandBCallback
from lobotomy.cli.common import DurationUnit
from lobotomy.config import Config
from lobotomy.config.command_line import CliArgs, Overrides, merge
from lobotomy.data import TokenizerConfig
from lobotomy.experiments.rl import (
    RLAlgorithm,
    RLTrainerConfig,
    RLTrainModuleConfig,
    RolloutLoggerCallback,
)
from lobotomy.io import is_url
from lobotomy.modeling.generate import GenerationConfig
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import AdamWConfig
from lobotomy.train.optim.scheduler import Scheduler

from .defaults import (
    DEFAULT_ENV,
    DEFAULT_EVAL_INTERVAL,
    DEFAULT_GROUP_SIZE,
    DEFAULT_LR,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MICROBATCH_SIZE,
    DEFAULT_ROLLOUT_PROMPTS,
    DEFAULT_SAVE_INTERVAL,
    DEFAULT_SEQUENCE_LENGTH,
    DEFAULT_STEPS,
    DEFAULT_WARMUP_STEPS,
    TRAINING_SEED,
)
from .envs import EnvConfig
from .evaluation import RLEvalCallback
from .models import apply_attention_backend, build_model, checkpoint_model_and_tokenizer
from .recipe import Recipe


@dataclass
class RLConfig(Config):
    """Resolved RL experiment plus the recipe used to construct its defaults."""

    model: TransformerConfig
    env: EnvConfig
    train_module: RLTrainModuleConfig
    trainer: RLTrainerConfig
    tokenizer: TokenizerConfig
    recipe: Recipe = field(default_factory=Recipe)
    init_seed: int = TRAINING_SEED


@dataclass
class _Paths(Config):
    """Decodes path overrides through ``Config``, including quotes and nulls."""

    save_folder: str | None = None
    work_dir: str | None = None
    load_path: str | None = None


def _derived(config: RLConfig, overrides: Overrides, path: str, value) -> None:
    """Set a value the recipe implies, refusing to silently override the caller."""
    obj = config
    parts = path.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    if overrides.related(path) and getattr(obj, parts[-1]) != value:
        raise ValueError(f"{path} conflicts with its derived value {value!r}")
    setattr(obj, parts[-1], value)


def build_config(args: CliArgs, overrides: list[str] | None = None) -> RLConfig:
    """Resolve recipe defaults and native overrides, then derive dependent values.

    Like the pretrain app, rules that read a field run after the caller's overrides
    are merged, so they see the final value rather than the recipe default. The only
    startup input read here is a checkpoint's ``config.json`` when ``trainer.load_path``
    is set; no weights, tokenizer files, or prompts are loaded.
    """
    resolved = Overrides.parse([*args.overrides, *(overrides or [])])
    recipe = merge(Recipe(), resolved.select("recipe"))
    resolved = resolved.drop("recipe")
    _validate_recipe(recipe)

    paths = merge(_Paths(), resolved.select("trainer").only("save_folder", "work_dir", "load_path"))
    if not paths.save_folder:
        raise ValueError("Set --trainer.save_folder=PATH")
    work_dir = paths.work_dir or (
        str(Path(tempfile.gettempdir()) / "lobotomy-rl" / "work")
        if is_url(paths.save_folder)
        else paths.save_folder
    )

    model, tokenizer = _resolve_model_and_tokenizer(recipe, paths.load_path)
    env_type = resolved.pop("env.type", DEFAULT_ENV)
    env = merge(EnvConfig.get_registered_class(env_type)(), resolved.select("env"))
    train_module = _build_train_module(recipe, tokenizer)
    _apply_scheduler(train_module, resolved)
    trainer = _build_trainer(paths.save_folder, work_dir)

    config = RLConfig(
        model=model,
        env=env,
        train_module=train_module,
        trainer=trainer,
        tokenizer=tokenizer,
        recipe=recipe,
    )
    config = merge(config, resolved.drop("env"))
    _derive_from_merged_config(config, resolved, recipe, paths)
    return config


def _validate_recipe(recipe: Recipe) -> None:
    # StrEnum construction rejects unknown names with the available choices.
    AttentionBackendName(recipe.attention_backend)


def _resolve_model_and_tokenizer(
    recipe: Recipe, load_path: str | None
) -> tuple[TransformerConfig, TokenizerConfig]:
    if load_path:
        if recipe.tokenizer != "auto":
            raise ValueError(
                "trainer.load_path supplies the checkpoint's tokenizer; leave recipe.tokenizer=auto"
            )
        model, tokenizer = checkpoint_model_and_tokenizer(load_path)
        apply_attention_backend(model, recipe.attention_backend)
        return model, tokenizer
    tokenizer = {
        "auto": TokenizerConfig.bytes,
        "bytes": TokenizerConfig.bytes,
        "dolma2": TokenizerConfig.dolma2,
        "rambley": TokenizerConfig.rambley_v1_16k,
    }[recipe.tokenizer]()
    return build_model(recipe, tokenizer), tokenizer


def _build_train_module(recipe: Recipe, tokenizer: TokenizerConfig) -> RLTrainModuleConfig:
    return RLTrainModuleConfig(
        autocast_precision=None if recipe.precision == "fp32" else DType.bfloat16,
        optim=AdamWConfig(lr=DEFAULT_LR, weight_decay=0.0, betas=(0.9, 0.95)),
        generation=GenerationConfig(
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
            temperature=1.0,
            use_cache=True,
        ),
        group_size=DEFAULT_GROUP_SIZE,
        microbatch_size=DEFAULT_MICROBATCH_SIZE,
        max_sequence_length=DEFAULT_SEQUENCE_LENGTH,
    )


def _apply_scheduler(train_module: RLTrainModuleConfig, overrides: Overrides) -> None:
    scheduler = overrides.pop("train_module.scheduler.type")
    if scheduler is None:
        return
    scheduler_class = Scheduler.get_registered_class(scheduler)
    defaults = {"type": scheduler}
    if "warmup" in {f.name for f in fields(scheduler_class)}:
        defaults["warmup"] = DEFAULT_WARMUP_STEPS
    train_module.scheduler = Scheduler.from_dict(defaults)


def _build_trainer(save_folder: str, work_dir: str) -> RLTrainerConfig:
    return RLTrainerConfig(
        save_folder=save_folder,
        work_dir=work_dir,
        max_duration=Duration.steps(DEFAULT_STEPS),
        rollout_prompt_batch_size=DEFAULT_ROLLOUT_PROMPTS,
        updates_per_rollout=1,
        no_evals=True,
        callbacks={
            "checkpointer": CheckpointerCallback(
                save_interval=DEFAULT_SAVE_INTERVAL,
                pre_train_checkpoint=False,
                save_async=False,
            ),
            "config_saver": ConfigSaverCallback(save_data_paths=False),
            "wandb": WandBCallback(enabled=False),
            "rollout_logger": RolloutLoggerCallback(interval=10, num_samples=2),
            "rl_eval": RLEvalCallback(eval_interval=DEFAULT_EVAL_INTERVAL),
        },
    )


def _derive_from_merged_config(
    config: RLConfig, resolved: Overrides, recipe: Recipe, paths: _Paths
) -> None:
    tm = config.train_module
    tokenizer = config.tokenizer
    _derived(config, resolved, "train_module.generation.pad_token_id", tokenizer.pad_token_id)
    _derived(config, resolved, "train_module.generation.eos_token_id", tokenizer.eos_token_id)
    if tm.algorithm == RLAlgorithm.opd:
        raise ValueError(
            "This app trains outcome-reward RL (grpo, gspo, dapo); "
            "for on-policy distillation use lobotomy.experiments.opd"
        )
    expected_autocast = None if recipe.precision == "fp32" else DType.bfloat16
    if tm.autocast_precision != expected_autocast:
        raise ValueError(
            "train_module.autocast_precision conflicts with recipe.precision; "
            "select the precision mode explicitly"
        )
    assert tm.generation.max_new_tokens is not None
    if tm.generation.max_new_tokens >= tm.max_sequence_length:
        raise ValueError("train_module.generation.max_new_tokens must leave room for a prompt")
    if config.trainer.max_duration.unit != DurationUnit.steps:
        raise ValueError("RL training requires step-based durations (trainer.max_duration)")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("RL training currently supports one process; run without torchrun")
    if paths.load_path or config.trainer.load_path:
        _derived(config, resolved, "trainer.load_strategy", LoadStrategy.always)
        _derived(config, resolved, "trainer.load_trainer_state", recipe.load_mode == "resume")
        _derived(config, resolved, "trainer.load_optim_state", recipe.load_mode != "weights")
    elif recipe.load_mode == "weights":
        # Checkpoints in the save folder are always resumed with full state; a
        # weights-only start needs an explicit source outside the save folder.
        raise ValueError("recipe.load_mode=weights requires trainer.load_path")
