import logging
from dataclasses import dataclass
from typing import Optional

from lobotomy.io.aliases import PathOrStr
from lobotomy.config import Config
from lobotomy.data import NumpyDataLoaderConfig, NumpyDatasetConfig
from lobotomy.modeling.distributed.checkpoint import get_checkpoint_metadata, load_state_dict
from lobotomy.io import join_path, normalize_path
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.nn.hnet import HNetConfig
from .config import TrainerConfig
from lobotomy.train.train_module import TransformerTrainModuleConfig

log = logging.getLogger(__name__)


@dataclass
class ExperimentConfig(Config):
    """Shared model, data, and trainer configuration for Fizz training runs."""

    model: TransformerConfig | HNetConfig
    dataset: NumpyDatasetConfig
    data_loader: NumpyDataLoaderConfig
    train_module: TransformerTrainModuleConfig
    trainer: TrainerConfig
    init_seed: int = 12536
    load_path: Optional[str] = None


def get_lr_from_checkpoint(
    path: PathOrStr, param: Optional[str] = None, param_group: Optional[int] = None
) -> float:
    path = normalize_path(path)
    if not path.endswith("/model_and_optim"):
        path = join_path(path, "model_and_optim")

    metadata = get_checkpoint_metadata(path)
    if "optim.param_groups.0.params" in metadata.state_dict_metadata:
        # unflattened optimizer state
        if param is not None:
            log.warning(
                "'param' will be ignored since the optimizer state in the checkpoint to load is in unflattened format"
            )
        if param_group is None:
            param_group = 0
        key = f"optim.param_groups.{param_group}.lr"
    else:
        if param_group is not None:
            raise RuntimeError(
                "'param_group' is required since the optimizer state in the checkpoint to load is in flattened format"
            )
        if param is None:
            param = "embeddings.weight"
        key = f"optim.param_groups.{param}.lr"

    state_dict = {key: None}
    load_state_dict(path, state_dict)
    assert state_dict[key] is not None
    return float(state_dict[key])  # type: ignore
