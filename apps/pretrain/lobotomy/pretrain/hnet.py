from copy import deepcopy

from lobotomy.cli import LoadStrategy
from lobotomy.config.command_line import Overrides, merge
from lobotomy.experiments.nn.hnet import HNetConfig, HNetStageConfig
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.train.optim import OptimGroupOverride
from lobotomy.train.optim.scheduler import Scheduler

from .data import build_data_loader, build_dataset
from .defaults import DEFAULT_OPTIMIZER, DEFAULT_SEQUENCE_LENGTH
from .evaluation import build_trainer
from .models import MODEL_SHAPES
from .runtime import build_train_module, precision_dtypes


def build_hnet_experiment(recipe, overrides: Overrides):
    from .config import FizzConfig, resolve_locations

    if recipe.hnet_stages not in (1, 2):
        raise ValueError(
            "Fizz H-Net presets support one or two stages; native configurations "
            "support arbitrary depth"
        )
    if recipe.loop or recipe.engram.token_id_map_path or recipe.patch.frac > 0:
        raise ValueError("H-Net does not support looping, Engram, or patch training")
    if recipe.download.train or recipe.download.eval:
        raise ValueError("H-Net requires explicit byte shard paths instead of BPE downloads")
    unsupported = [
        prefix
        for prefix in ("model.mtp", "model.loop", "model.engram", "model.attention_residual")
        if overrides.under(prefix)
    ]
    if unsupported:
        raise ValueError(f"Unsupported H-Net model feature: {', '.join(unsupported)}")

    save_folder, configured_work_dir = resolve_locations(overrides)
    work_dir = configured_work_dir or save_folder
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
            {
                "kind": "attention",
                "n_heads": shape["n_heads"],
                "n_kv_heads": shape["n_kv_heads"],
                "head_dim": 32,
            }
            for _ in range(shape["n_layers"])
        ],
    )
    optimizer = overrides.pop("train_module.optim.type", DEFAULT_OPTIMIZER)
    train_module = build_train_module(recipe, DEFAULT_SEQUENCE_LENGTH, optimizer)
    train_module.compile_model = False
    if optimizer.startswith("schedule_free"):
        train_module.optim.group_overrides = [
            OptimGroupOverride(["embeddings.weight"], {"weight_decay": 0.0})
        ]
    scheduler = overrides.pop("train_module.scheduler.type")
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
            save_folder,
            work_dir,
        ),
    )
    if overrides.under("train_module.ac_config"):
        from lobotomy.train.train_module import (
            TransformerActivationCheckpointingConfig,
            TransformerActivationCheckpointingMode,
        )

        config.train_module.ac_config = TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.full
        )
    config = merge(config, overrides)
    config.model.init_seed = config.init_seed
    if config.dataset.tokenizer.backend != "bytes":
        raise ValueError("Fizz H-Net recipes require byte tokenization")
    if config.model.vocab_size != config.dataset.tokenizer.vocab_size:
        raise ValueError("H-Net model and byte tokenizer vocabularies must match")
    config.model.special_tokens = config.dataset.tokenizer.special_tokens
    if not overrides.at("train_module.max_sequence_length"):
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
