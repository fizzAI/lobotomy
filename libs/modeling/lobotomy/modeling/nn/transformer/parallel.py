import logging
from dataclasses import dataclass
from typing import TypeVar

import torch
from torch.distributed import DeviceMesh

from lobotomy.config import Config
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.distributed.parallel import (
    DataParallelConfig,
    DataParallelType,
    TensorParallelConfig,
    get_device_mesh_info,
    get_dp_model_mesh,
    get_tp_mesh,
)
from lobotomy.modeling.doc_utils import beta_feature
from lobotomy.modeling.float8 import Float8Config
from lobotomy.modeling.nn.transformer import (
    Transformer,
    TransformerActivationCheckpointingMode,
    TransformerDataParallelWrappingStrategy,
)

log = logging.getLogger(__name__)


@dataclass
class TransformerDataParallelConfig(DataParallelConfig):
    """
    Transformer-specific data parallel config.
    """

    wrapping_strategy: TransformerDataParallelWrappingStrategy = (
        TransformerDataParallelWrappingStrategy.full
    )
    """
    The wrapping strategy.
    """

    prefetch_factor: int = 0


@dataclass
class TransformerTensorParallelConfig(TensorParallelConfig):
    """
    Transformer-specific tensor parallel config.
    """


@beta_feature
@dataclass
class TransformerActivationCheckpointingConfig(Config):
    """
    Defines the activation checkpointing strategy for a transformer model.
    """

    mode: TransformerActivationCheckpointingMode = TransformerActivationCheckpointingMode.full
    """
    The activation checkpointing mode.
    """

    block_interval: int | None = None
    """
    Required when :data:`mode` is "selected_blocks". Determines which blocks are wrapped.
    """

    modules: list[str] | None = None
    """
    Required when :data:`mode` is "selected_modules". A list of modules names to wrap for
    activation checkpointing. Globs are supported.
    """

    activation_memory_budget: float | None = None
    """
    Required when :data:`mode` is "budget". Memory budget for activation checkpointing in range [0, 1].
    0 = recompute all activations, 1 = recompute none (default). Requires compilation to be enabled.

    See https://pytorch.org/blog/activation-checkpointing-techniques/ for more details.
    """

    determinism_check: str = "default"
    """
    Passed through to torch's ``checkpoint_wrapper``. "default" compares forward vs. recompute
    tensor metadata; set to "none" to skip the check. Needed for models whose recompute produces
    spurious metadata mismatches (e.g. opaque linear-attention kernels under ``torch.compile``).
    """

    def __post_init__(self):
        if (
            self.mode == TransformerActivationCheckpointingMode.selected_blocks
            and self.block_interval is None
        ):
            raise OLMoConfigurationError(
                "'block_interval' is required for 'selected_blocks' activation checkpointing"
            )
        if (
            self.mode == TransformerActivationCheckpointingMode.selected_modules
            and self.modules is None
        ):
            raise OLMoConfigurationError(
                "'modules' is required for 'selected_modules' activation checkpointing"
            )


M = TypeVar("M", Transformer, list[Transformer])


def reject_unsupported_parallelism(
    model: Transformer,
    *,
    tp_config: TransformerTensorParallelConfig | None,
    float8_config: Float8Config | None,
) -> None:
    """Fail before a parallel or precision strategy is applied to a model that rejects it.

    Each model class declares the strategies it implements with ``supports_*`` class
    attributes, so this check never has to know about a specific architecture.
    """
    requested = (
        ("tensor_parallel", tp_config is not None),
        ("float8", bool(float8_config and float8_config.enabled)),
    )
    for capability, enabled in requested:
        if enabled and not getattr(model, f"supports_{capability}", True):
            raise ValueError(
                f"{type(model).__name__} does not support {capability.replace('_', ' ')}"
            )


def parallelize_model(
    model: Transformer,
    *,
    world_mesh: DeviceMesh | None,
    device: torch.device,
    max_sequence_length: int | None = None,
    rank_microbatch_size: int | None = None,
    compile_model: bool = False,
    compile_mode: str = "default",
    float8_config: Float8Config | None = None,
    dp_config: TransformerDataParallelConfig | None = None,
    tp_config: TransformerTensorParallelConfig | None = None,
    ac_config: TransformerActivationCheckpointingConfig | None = None,
) -> Transformer:
    reject_unsupported_parallelism(
        model,
        tp_config=tp_config,
        float8_config=float8_config,
    )
    # Maybe apply FP8 training.
    if float8_config is not None and float8_config.enabled:
        model.apply_fp8(float8_config)
        log.info("Swapped linear layers to Float8 linear layers\n%s", model)

    # Maybe apply tensor.
    if tp_config is not None:
        assert world_mesh is not None
        tp_mesh = get_tp_mesh(world_mesh)
        model.apply_tp(tp_mesh)
        tp_config.maybe_enable_async_tp(tp_mesh)
        log.info(f"Applied tensor parallelism to the model with {get_device_mesh_info(tp_mesh)}")

    # Maybe apply activation checkpointing.
    if ac_config is not None:
        model.apply_activation_checkpointing(
            ac_config.mode,
            block_interval=ac_config.block_interval,
            modules=ac_config.modules,
            activation_memory_budget=ac_config.activation_memory_budget,
            determinism_check=ac_config.determinism_check,
        )
        log.info(f"Applied '{ac_config.mode}' activation checkpointing to the model")

    # Maybe compile.
    if compile_model:
        if torch.cuda.is_available():
            model.apply_compile(mode=compile_mode)
            log.info("Applied torch.compile(mode=%r) to the model", compile_mode)
        else:
            log.warning("Skipping model compilation since CUDA is not available")

    # Maybe shard/replicate according to data parallel config.
    if dp_config is not None:
        assert world_mesh is not None
        dp_mesh = get_dp_model_mesh(world_mesh)
        param_dtype = dp_config.param_dtype.as_pt() if dp_config.param_dtype is not None else None
        if dp_config.name in (DataParallelType.fsdp, DataParallelType.hsdp):
            model.apply_fsdp(
                dp_mesh=dp_mesh,
                param_dtype=param_dtype,
                reduce_dtype=dp_config.reduce_dtype.as_pt(),
                wrapping_strategy=dp_config.wrapping_strategy,
                prefetch_factor=dp_config.prefetch_factor,
            )
            log.info(f"Applied FSDP to the model with {get_device_mesh_info(dp_mesh)}")
        elif dp_config.name == DataParallelType.ddp:
            model.apply_ddp(
                dp_mesh=dp_mesh, compile_enabled=compile_model, param_dtype=param_dtype
            )
            log.info(f"Applied DDP to the model with {get_device_mesh_info(dp_mesh)}")
        else:
            raise NotImplementedError(dp_config.name)

    # Materialize and init parameters.
    log.info("Initializing model weights...")
    model.init_weights(
        max_seq_len=max_sequence_length,
        max_local_microbatch_size=rank_microbatch_size,
        device=device,
    )

    return model
