import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd

from lobotomy.modeling.float8 import Float8Config
from lobotomy.modeling.nn.transformer import (
    Transformer,
    TransformerActivationCheckpointingMode,
    TransformerDataParallelWrappingStrategy,
)
from lobotomy.modeling.nn.transformer.parallel import (
    TransformerActivationCheckpointingConfig,
    TransformerDataParallelConfig,
)
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import OptimConfig
from lobotomy.train.optim.scheduler import Scheduler

from ..config import TrainModuleConfig

__all__ = [
    "TransformerActivationCheckpointingMode",
    "TransformerDataParallelConfig",
    "TransformerDataParallelWrappingStrategy",
]

if TYPE_CHECKING:
    from .train_module import TransformerTrainModule

from .distillation import DistillationConfig
from .gem import GemConfig
from .patch import PatchTrainingConfig

log = logging.getLogger(__name__)


@dataclass
class TransformerTrainModuleConfig(TrainModuleConfig):
    """
    A configuration class for building :class:`TransformerTrainModule` instances.

    .. seealso::
        See the :class:`TransformerTrainModule` documentation for a description of the fields.
    """

    rank_microbatch_size: int
    max_sequence_length: int

    # Optimizer settings.

    optim: OptimConfig
    max_grad_norm: float | None = None
    sfplus_diagnostics_interval: int = 0
    """Sample SF+ Adam denominator and iterate diagnostics every N trainer steps; 0 disables."""
    sfplus_diagnostics_prediction_tokens: int = 0
    """Also compare predictions on this many prefix tokens per rank; 0 disables extra forwards."""
    scheduler: Scheduler | None = None
    patch: PatchTrainingConfig | None = None
    """Optional resolved patch pretraining schedule."""
    distillation: DistillationConfig | None = None
    """Optional off-policy KL distillation from a frozen teacher model."""
    gem: GemConfig | None = None
    """Optional GEM embedding-mixture alignment regularization."""

    # Model settings.

    compile_model: bool = False
    compile_mode: str = "default"
    """Mode passed to :func:`torch.compile` when model compilation is enabled."""
    npu_graph: bool = False
    """Replay compiled dense blocks during fixed-shape single-NPU or DDP token training."""
    float8_config: Float8Config | None = None
    dp_config: TransformerDataParallelConfig | None = None
    ac_config: TransformerActivationCheckpointingConfig | None = None

    # Loss function settings.

    z_loss_multiplier: float | None = None

    # Checkpoint settings.

    state_dict_save_opts: dict[str, Any] | None = None
    state_dict_load_opts: dict[str, Any] | None = None
    load_key_mapping: dict[str, str] | None = None

    # Other train settings.

    autocast_precision: DType | None = None
    label_ignore_index: int = -100

    def build(
        self,
        model: Transformer,
        device: torch.device | None = None,
        *,
        teacher_model: Transformer | None = None,
    ) -> "TransformerTrainModule":
        """
        Build the train module.

        :param model: The :class:`~lobotomy.modeling.nn.transformer.Transformer` model to train.
        :param device: The device to train on.
        :param teacher_model: Frozen teacher required when :data:`distillation` is set.
        """
        from .train_module import TransformerTrainModule

        if self.patch is not None and not getattr(model, "supports_patch_training", True):
            raise ValueError(f"{type(model).__name__} does not support patch training")
        kwargs = self.as_dict(exclude_none=True, recurse=False)
        if (autocast_precision := kwargs.pop("autocast_precision", None)) is not None:
            kwargs["autocast_precision"] = cast("DType", autocast_precision).as_pt()
        if (state_dict_save_opts := kwargs.pop("state_dict_save_opts", None)) is not None:
            kwargs["state_dict_save_opts"] = dist_cp_sd.StateDictOptions(**state_dict_save_opts)
        if (state_dict_load_opts := kwargs.pop("state_dict_load_opts", None)) is not None:
            kwargs["state_dict_load_opts"] = dist_cp_sd.StateDictOptions(**state_dict_load_opts)

        return TransformerTrainModule(
            model=model,
            device=device,
            teacher_model=teacher_model,
            **kwargs,
        )
