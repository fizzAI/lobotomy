"""Configuration resolution: recipe defaults, native overrides, and derived values."""

import pytest

from lobotomy.cli import LoadStrategy
from lobotomy.config.command_line import merge
from lobotomy.experiments.rl import RLAlgorithm
from lobotomy.modeling.nn.attention import AttentionBackendName, AttentionConfig
from lobotomy.rl.cli import get_parser
from lobotomy.rl.config import build_config
from lobotomy.rl.defaults import DEFAULT_WARMUP_STEPS
from lobotomy.rl.envs import EnvConfig
from lobotomy.rl.envs.addition import AdditionConfig
from lobotomy.rl.envs.echo import EchoConfig
from lobotomy.rl.train import apply_prompt_budget
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import AdamWConfig
from lobotomy.train.optim.scheduler import CosWithWarmup


def options(*args):
    defaults = {
        "--trainer.save_folder": "/tmp/rl-config-test",
        "--trainer.callbacks.wandb.enabled": "false",
    }
    defaults.update(dict(arg.split("=", 1) for arg in args))
    return get_parser().parse_args(["--dry-run", *(f"{k}={v}" for k, v in defaults.items())])


def test_defaults_resolve():
    config = build_config(options())
    assert isinstance(config.env, AdditionConfig)
    assert config.train_module.algorithm == RLAlgorithm.grpo
    assert config.tokenizer.backend == "bytes"
    generation = config.train_module.generation
    assert generation.pad_token_id == config.tokenizer.pad_token_id
    assert generation.eos_token_id == config.tokenizer.eos_token_id
    assert generation.temperature == 1.0
    assert config.train_module.autocast_precision is None
    assert not isinstance(config.model.block, dict)
    mixer = config.model.block.sequence_mixer
    assert isinstance(mixer, AttentionConfig)
    assert mixer.backend == AttentionBackendName.torch


def test_env_selection_and_fields():
    config = build_config(options("--env.type=echo", "--env.num_prompts=16", "--env.seed=7"))
    assert isinstance(config.env, EchoConfig)
    assert config.env.num_prompts == 16
    assert config.env.seed == 7
    with pytest.raises(KeyError, match="not registered"):
        build_config(options("--env.type=nonexistent"))


def test_native_overrides():
    config = build_config(
        options(
            "--train_module.group_size=4",
            "--train_module.algorithm=dapo",
            "--train_module.optim.lr=0.001",
            "--trainer.max_duration.value=7",
            "--trainer.rollout_prompt_batch_size=2",
        )
    )
    assert config.train_module.group_size == 4
    assert config.train_module.algorithm == RLAlgorithm.dapo
    optim = config.train_module.optim
    assert isinstance(optim, AdamWConfig)
    assert optim.lr == 0.001
    assert config.trainer.max_duration.value == 7
    assert config.trainer.rollout_prompt_batch_size == 2


def test_scheduler_selection():
    config = build_config(options("--train_module.scheduler.type=cos_with_warmup"))
    assert isinstance(config.train_module.scheduler, CosWithWarmup)
    assert config.train_module.scheduler.warmup == DEFAULT_WARMUP_STEPS
    config = build_config(
        options(
            "--train_module.scheduler.type=cos_with_warmup",
            "--train_module.scheduler.warmup=3",
        )
    )
    assert isinstance(config.train_module.scheduler, CosWithWarmup)
    assert config.train_module.scheduler.warmup == 3


def test_precision_recipe():
    config = build_config(options("--recipe.precision=bf16-mixed"))
    assert config.train_module.autocast_precision == DType.bfloat16
    with pytest.raises(ValueError, match="precision mode"):
        build_config(
            options("--recipe.precision=bf16-mixed", "--train_module.autocast_precision=null")
        )


def test_derived_generation_ids_reject_conflicts():
    with pytest.raises(ValueError, match="pad_token_id conflicts"):
        build_config(options("--train_module.generation.pad_token_id=0"))


def test_opd_algorithm_rejected():
    with pytest.raises(ValueError, match="distillation"):
        build_config(options("--train_module.algorithm=opd"))


def test_step_durations_required():
    with pytest.raises(ValueError, match="step-based"):
        build_config(options("--trainer.max_duration.unit=epochs"))


def test_world_size_rejected(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="one process"):
        build_config(options())


def test_load_modes():
    with pytest.raises(ValueError, match="load_path"):
        build_config(options("--recipe.load_mode=weights"))
    config = build_config(options("--recipe.load_mode=resume"))
    assert config.trainer.load_path is None
    assert config.trainer.load_strategy != LoadStrategy.always


def test_unknown_field_rejected():
    with pytest.raises(ValueError, match="Unknown configuration field"):
        build_config(options("--train_module.nonexistent=1"))


def test_env_config_roundtrip():
    env = merge(EchoConfig(), {"num_prompts": "12", "max_word_length": "6"})
    restored = EnvConfig.from_dict(env.as_config_dict())
    assert restored == env


def test_prompt_budget_filters_and_requires_survivors():
    from lobotomy.rl.envs import Environment

    config = build_config(
        options(
            "--train_module.max_sequence_length=32",
            "--train_module.generation.max_new_tokens=8",
        )
    )
    mixed = Environment(
        train_prompts=[{"input_ids": [2] * 24}, {"input_ids": [2] * 25}],
        rewards=[],
        eval_prompts=[{"input_ids": [2] * 30}],
    )
    filtered = apply_prompt_budget(config, mixed)
    assert len(filtered.train_prompts) == 1
    assert filtered.eval_prompts == []
    with pytest.raises(ValueError, match="context budget"):
        apply_prompt_budget(
            config, Environment(train_prompts=[{"input_ids": [2] * 25}], rewards=[])
        )
