from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from lobotomy.config import Config
from lobotomy.experiments.nn.hnet import HNetConfig, HNetStageConfig
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.cli import LoadStrategy
from lobotomy.config.command_line import merge
from lobotomy.train.optim import OptimGroupOverride
from lobotomy.train.optim.scheduler import Scheduler

from .data import build_data_loader, build_dataset
from .defaults import DEFAULT_OPTIMIZER, DEFAULT_SEQUENCE_LENGTH
from .evaluation import build_trainer
from .models import MODEL_SHAPES
from .runtime import build_train_module, precision_dtypes, resolve_parallelism


def build_hnet_experiment(recipe, values):
    from .config import FizzConfig

    if recipe.hnet_stages not in (1, 2):
        raise ValueError(
            "Fizz H-Net presets support one or two stages; native configurations support arbitrary depth"
        )
    if recipe.loop or recipe.engram.token_id_map_path or recipe.patch.frac > 0:
        raise ValueError("H-Net does not support looping, Engram, or patch training")
    if recipe.download.train or recipe.download.eval:
        raise ValueError("H-Net requires explicit byte shard paths instead of BPE downloads")
    if any(
        k.startswith(("model.mtp", "model.loop", "model.engram", "model.attention_residual"))
        for k in values
    ):
        raise ValueError("Unsupported H-Net model feature")

    @dataclass
    class Locations(Config):
        save_folder: str = ""
        work_dir: str | None = None

    locations = merge(
        Locations(),
        {k[8:]: v for k, v in values.items() if k in ("trainer.save_folder", "trainer.work_dir")},
    )
    if not locations.save_folder:
        raise ValueError("Set --trainer.save_folder=PATH")
    work_dir = locations.work_dir or locations.save_folder
    shape = MODEL_SHAPES[recipe.model_shape]
    width = shape["d_model"]
    outer_width = max(64, (width // 2 // 64) * 64)
    mamba = {"kind": "mamba2", "backend": "auto"}
    stages = [
        HNetStageConfig(
            outer_width,
            encoder=[dict(mamba) for _ in range(4)],
            decoder=[dict(mamba) for _ in range(4)],
        )
    ]
    if recipe.hnet_stages == 2:
        attention = {
            "kind": "attention",
            "n_heads": shape["n_heads"],
            "n_kv_heads": shape["n_kv_heads"],
            "head_dim": 32,
            "window": 512,
        }
        blocks = [attention] + [dict(mamba) for _ in range(4)]
        stages.append(
            HNetStageConfig(width, 2.0, encoder=deepcopy(blocks), decoder=deepcopy(blocks))
        )
    tokenizer = TokenizerConfig.bytes()
    model = HNetConfig(
        stages=stages,
        backbone_width=width,
        dtype=precision_dtypes(recipe.precision)[0],
        backbone=[
            dict(
                kind="attention",
                n_heads=shape["n_heads"],
                n_kv_heads=shape["n_kv_heads"],
                head_dim=32,
            )
            for _ in range(shape["n_layers"])
        ],
    )
    optimizer = values.pop("train_module.optim.type", DEFAULT_OPTIMIZER)
    train_module = build_train_module(recipe, DEFAULT_SEQUENCE_LENGTH, optimizer)
    train_module.compile_model = False
    if optimizer.startswith("schedule_free"):
        train_module.optim.group_overrides = [
            OptimGroupOverride(["embeddings.weight"], {"weight_decay": 0.0})
        ]
    scheduler = values.pop("train_module.scheduler.type", None)
    if scheduler is not None:
        train_module.scheduler = Scheduler.from_dict({"type": scheduler})
    config = FizzConfig(
        recipe=recipe,
        model=model,
        dataset=build_dataset(
            recipe, tokenizer, recipe.data.root, DEFAULT_SEQUENCE_LENGTH, work_dir
        ),
        data_loader=build_data_loader(),
        train_module=train_module,
        trainer=build_trainer(
            recipe,
            tokenizer,
            recipe.data.eval_root or recipe.data.root,
            DEFAULT_SEQUENCE_LENGTH,
            locations.save_folder,
            work_dir,
        ),
    )
    if any(k.startswith("train_module.ac_config.") for k in values):
        from lobotomy.train.train_module import (
            TransformerActivationCheckpointingConfig,
            TransformerActivationCheckpointingMode,
        )

        config.train_module.ac_config = TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.full
        )
    config = merge(config, values)
    config.model.init_seed = config.init_seed
    if config.dataset.tokenizer.backend != "bytes":
        raise ValueError("Fizz H-Net recipes require byte tokenization")
    if config.model.vocab_size != config.dataset.tokenizer.vocab_size:
        raise ValueError("H-Net model and byte tokenizer vocabularies must match")
    config.model.special_tokens = config.dataset.tokenizer.special_tokens
    if "train_module.max_sequence_length" not in values:
        config.train_module.max_sequence_length = config.dataset.sequence_length
    if hasattr(config.dataset, "max_target_sequence_length"):
        config.dataset.max_target_sequence_length = config.dataset.sequence_length
    tm = config.train_module
    if (
        tm.tp_config
        or tm.cp_config
        or tm.ep_config
        or tm.pp_config
        or tm.patch
        or (tm.float8_config and tm.float8_config.enabled)
    ):
        raise ValueError(
            "H-Net supports single-device, DDP, and FSDP without patch training or FP8"
        )
    if (
        tm.max_sequence_length != config.dataset.sequence_length
        or tm.rank_microbatch_size % config.dataset.sequence_length
    ):
        raise ValueError("H-Net microbatch sizes must be divisible by the dataset sequence length")
    if (
        config.model.dtype != precision_dtypes(recipe.precision)[0]
        or tm.autocast_precision != precision_dtypes(recipe.precision)[1]
    ):
        raise ValueError("Precision overrides conflict with recipe.precision")
    for name, callback in config.trainer.callbacks.items():
        if name == "lm_evaluator":
            callback.eval_dataset.tokenizer = config.dataset.tokenizer
            callback.eval_dataset.sequence_length = config.dataset.sequence_length
        elif name == "downstream_evaluator":
            callback.tokenizer = config.dataset.tokenizer
    if config.trainer.load_path:
        config.trainer.load_strategy = LoadStrategy.always
        config.trainer.load_trainer_state = recipe.load_mode == "resume"
        config.trainer.load_optim_state = recipe.load_mode != "weights"
    config.dataset.validate()
    return config
