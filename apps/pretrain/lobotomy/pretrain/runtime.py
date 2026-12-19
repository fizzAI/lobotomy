"""Independent choices for parallelism, stored parameter dtype, and compute dtype."""

import os

from lobotomy.modeling.distributed.parallel import DataParallelType
from lobotomy.modeling.float8 import Float8Config
from lobotomy.modeling.nn.attention import AttentionBackendName, AttentionConfig, AttentionType
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import (
    FOAMConfig,
    KLFOAMConfig,
    KLSOAPConfig,
    MousseConfig,
    SkipStepKLFOAMConfig,
    SkipStepKLSOAPConfig,
)
from lobotomy.train.train_module import (
    DistillationConfig,
    GemConfig,
    TransformerDataParallelConfig,
    TransformerDataParallelWrappingStrategy,
    TransformerTrainModuleConfig,
)

from .defaults import (
    DEFAULT_MICROBATCH_TOKENS,
    DEFAULT_Z_LOSS_MULTIPLIER,
    MAX_GRAD_NORM,
)
from .optim import build_optim
from .recipe import Recipe


def resolve_parallelism(recipe: Recipe) -> str:
    """Resolve auto before model construction, including direct Python launches."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 1:
        raise ValueError("WORLD_SIZE must be positive")
    mode = recipe.parallelism
    if mode == "auto":
        mode = "single" if world_size == 1 else "ddp"
    if mode == "single" and world_size != 1:
        raise ValueError(
            "Single-GPU mode requires WORLD_SIZE=1; use recipe.parallelism=ddp or fsdp"
        )
    return mode


def precision_dtypes(precision: str):
    """Return persistent parameter dtype and optional forward autocast dtype."""
    return {
        "bf16-mixed": (DType.float32, DType.bfloat16),
        "fp32": (DType.float32, None),
        "bf16-native": (DType.bfloat16, None),
    }[precision]


def build_train_module(recipe: Recipe, sequence_length: int, optimizer: str):
    """Construct Fizz defaults for the selected optimizer and precision recipe."""
    mode = resolve_parallelism(recipe)
    param_dtype, autocast_dtype = precision_dtypes(recipe.precision)
    optim, scheduler = build_optim(optimizer)
    dp_config = None
    if mode in ("ddp", "fsdp"):
        dp_config = TransformerDataParallelConfig(
            name=DataParallelType(mode),
            param_dtype=param_dtype,
            reduce_dtype=DType.float32,
            wrapping_strategy=TransformerDataParallelWrappingStrategy.full,
        )
    distillation = None
    if recipe.distill is not None:
        distillation = DistillationConfig(
            loss=recipe.distill.loss,
            direction=recipe.distill.direction,
            top_k=recipe.distill.top_k,
            temperature=recipe.distill.temperature,
            kl_coef=recipe.distill.kl_coef,
            ce_coef=recipe.distill.ce_coef,
        )
    gem = None
    if recipe.gem is not None:
        gem = GemConfig(top_k=recipe.gem.top_k, coef=recipe.gem.coef)
    return TransformerTrainModuleConfig(
        rank_microbatch_size=DEFAULT_MICROBATCH_TOKENS,
        max_sequence_length=sequence_length,
        optim=optim,
        scheduler=scheduler,
        compile_model=True,
        compile_mode="default",
        dp_config=dp_config,
        autocast_precision=autocast_dtype,
        float8_config=Float8Config(enabled=False),
        z_loss_multiplier=DEFAULT_Z_LOSS_MULTIPLIER,
        max_grad_norm=MAX_GRAD_NORM,
        distillation=distillation,
        gem=gem,
    )


def validate_runtime(config, recipe: Recipe) -> None:
    """Validate final merged settings so dotted overrides cannot silently change precision."""
    tm = config.train_module
    if config.model.hyper_connection is not None:
        config.model.validate()
    expected_dtype, expected_autocast = precision_dtypes(recipe.precision)
    mode = resolve_parallelism(recipe)
    if config.model.residual_dtype == DType.bfloat16 and recipe.precision == "fp32":
        raise ValueError("BF16 residuals require recipe.precision=bf16-mixed or bf16-native")
    if config.model.dtype != expected_dtype or tm.autocast_precision != expected_autocast:
        raise ValueError(
            "Precision overrides conflict with recipe.precision; "
            "select the precision mode explicitly"
        )
    if mode == "single" and tm.dp_config is not None:
        raise ValueError("Use recipe.parallelism=ddp or fsdp to enable data parallelism")
    if mode in ("ddp", "fsdp") and (
        tm.dp_config is None
        or tm.dp_config.name != DataParallelType(mode)
        or tm.dp_config.param_dtype != expected_dtype
    ):
        raise ValueError(
            f"{mode.upper()} configuration conflicts with recipe.parallelism or recipe.precision"
        )
    if mode == "fsdp" and isinstance(
        tm.optim,
        (
            FOAMConfig,
            KLFOAMConfig,
            MousseConfig,
            KLSOAPConfig,
            SkipStepKLFOAMConfig,
            SkipStepKLSOAPConfig,
        ),
    ):
        raise ValueError(
            "FSDP does not support the foam, kl_foam, skip_step_kl_foam, mousse, "
            "kl_soap, or skip_step_kl_soap optimizers; use a supported optimizer such "
            "as muon, or recipe.parallelism=ddp"
        )
    blocks = (
        [config.model.block]
        if not isinstance(config.model.block, dict)
        else list(config.model.block.values())
    )
    blocks += list((config.model.block_overrides or {}).values())
    if config.model.mtp is not None and config.model.mtp.block is not None:
        blocks.append(config.model.mtp.block)
    for block in blocks:
        attention = block.sequence_mixer
        if isinstance(attention, AttentionConfig) and attention.use_attention_sink:
            if attention.name == AttentionType.fused:
                raise ValueError("Learned attention sinks require unfused attention")
            if attention.backend not in (
                None,
                AttentionBackendName.torch,
                AttentionBackendName.flex,
                AttentionBackendName.flex_flash,
                AttentionBackendName.flash_4,
                AttentionBackendName.npu_fusion,
            ):
                raise ValueError(
                    "Learned attention sinks require the torch, flex, flex_flash, "
                    "flash_4, or npu_fusion backend"
                )
        if recipe.precision == "fp32" and attention.backend in (
            AttentionBackendName.flash_4,
            AttentionBackendName.flash_npu,
            AttentionBackendName.flash_npu_3,
        ):
            raise ValueError("FP32 computation requires model.block.sequence_mixer.backend=torch")
        if recipe.precision == "fp32" and str(attention.backend) == "flex_flash":
            raise ValueError("FP32 computation requires the torch or flex backend")
    sequence_length = config.dataset.sequence_length
    microbatch = tm.rank_microbatch_size
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    global_batch = config.data_loader.global_batch_size
    if sequence_length < 1 or microbatch < 1 or global_batch < 1:
        raise ValueError("Sequence length and batch token counts must be positive")
    if tm.max_sequence_length != sequence_length:
        raise ValueError("dataset.sequence_length and train_module.max_sequence_length must match")
    if microbatch % sequence_length or global_batch % (microbatch * world_size):
        raise ValueError(
            "Microbatch must divide into sequences; global batch must divide "
            "into microbatch * WORLD_SIZE"
        )
    if tm.ac_config is not None and not tm.compile_model:
        raise ValueError("Activation memory budget requires train_module.compile_model")
    if config.trainer.max_duration.value < 1:
        raise ValueError("trainer.max_duration must be positive")
    if tm.scheduler is not None and (getattr(tm.scheduler, "warmup", 0) or 0) < 0:
        raise ValueError("train_module.scheduler.warmup must be nonnegative")
    if any(not 0 <= beta < 1 for beta in getattr(tm.optim, "betas", ())):
        raise ValueError("train_module.optim.betas must be in [0, 1)")
    if recipe.load_mode != "continue" and config.trainer.load_path is None:
        raise ValueError("recipe.load_mode requires trainer.load_path")
    if recipe.download.workers < 1 or recipe.download.batch_size < 1:
        raise ValueError("recipe.download workers and batch_size must be positive")
    if getattr(tm.optim, "warmup_steps", 0) < 0 or getattr(tm.optim, "c_warmup_steps", 0) < 0:
        raise ValueError("train_module.optim warmup steps must be nonnegative")
    for name in ("lm_evaluator", "downstream_evaluator"):
        callback = config.trainer.callbacks.get(name)
        if (
            callback is not None
            and callback.eval_interval is not None
            and callback.eval_interval < 1
        ):
            raise ValueError(f"trainer.callbacks.{name}.eval_interval must be positive")
    if tm.compile_mode not in (
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-cudagraphs",
    ):
        raise ValueError("Unsupported train_module.compile_mode")
    if (
        tm.ac_config is not None
        and tm.ac_config.activation_memory_budget is not None
        and not 0 <= tm.ac_config.activation_memory_budget <= 1
    ):
        raise ValueError("train_module.ac_config.activation_memory_budget must be in [0, 1]")
