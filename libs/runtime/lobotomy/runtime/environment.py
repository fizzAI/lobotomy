import logging
import os
import warnings
from typing import Optional

import rich

from .logging import (
    LOG_FILTER_TYPE_ENV_VAR,
    LogFilterType,
    install_excepthook,
    log_or_print,
    setup_logging,
)

OLMO_NUM_THREADS_ENV_VAR = "OLMO_NUM_THREADS"

log = logging.getLogger(__name__)


def set_env_var(name: str, value: str, override: bool = False, secret: bool = False):
    value_str = "****" if secret else value
    if name in os.environ:
        if os.environ[name] != value:
            if override:
                log_or_print(log, f"Overriding env var '{name}' to '{value_str}'", logging.WARNING)
                os.environ[name] = value
            else:
                log_or_print(
                    log,
                    f"Will skip setting env var '{name}' since it's already set to '{value_str}'",
                    logging.WARNING,
                )
        else:
            log_or_print(log, f"Env var '{name}' already set to '{value_str}'")
    else:
        log_or_print(log, f"Setting env var '{name}' to '{value_str}'")
        os.environ[name] = value


def filter_warnings():
    """
    Configure warning filters for warnings we don't need to see.

    .. seealso::
        :func:`prepare_cli_environment()`
    """
    # Filter internal deprecation warnings from torch
    warnings.filterwarnings(
        action="ignore",
        category=UserWarning,
        message="torch.distributed.*_base is a private function and will be deprecated.*",
    )
    warnings.filterwarnings(
        action="ignore",
        category=UserWarning,
        message="TypedStorage is deprecated.*",
    )
    warnings.filterwarnings(
        action="ignore",
        category=UserWarning,
        message="Please use DTensor instead.*",
    )
    warnings.filterwarnings(
        action="ignore",
        category=UserWarning,
        message="Synchronization debug mode is a prototype feature.*",
        module="torch.cuda",
    )
    warnings.filterwarnings(
        action="ignore",
        category=UserWarning,
        message="TORCH_NCCL_AVOID_RECORD_STREAMS=1 has no effect .*",
    )
    warnings.filterwarnings(
        action="ignore",
        category=FutureWarning,
        message="You are using `torch.load` with `weights_only=False`.*",
    )
    # flash_attn warnings.
    warnings.filterwarnings(
        action="ignore",
        category=FutureWarning,
        module="flash_attn.ops.triton.layer_norm",
    )
    # Torchvision warnings. We don't actually use torchvision.
    warnings.filterwarnings(
        action="ignore",
        message="failed to load.*",
        module="torchvision.io.image",
    )


def set_env_variables():
    """
    Set common needed env vars if they're not already set.

    .. seealso::
        :func:`prepare_cli_environment()`
    """
    set_env_var("OMP_NUM_THREADS", "8")
    set_env_var("TOKENIZERS_PARALLELISM", "false")


def prepare_cli_environment(log_filter_type: Optional[LogFilterType] = None):
    """
    Prepare the environment for a script/CLI.
    This should be called at the very beginning of the script/command, like at the top
    of the ``if __name__ == "__main__": ...`` block.

    Internally this calls:

    - :func:`setup_logging()`
    - :func:`install_excepthook()`
    - :func:`filter_warnings()`
    - :func:`set_env_variables()`
    - :func:`~lobotomy.io.add_cached_path_clients()`

    .. tip::
        If you're looking to setup the environment specifically for distributed training,
        see :func:`~lobotomy.modeling.train.prepare_training_environment` instead.

    :param log_filter_type: Determines which ranks are allowed to emit log messages below the
        ``WARNING`` level. You can also configure this through the env var ``LOG_FILTER_TYPE``.
        If neither are set, this defaults to "rank0_only".

        .. note::
            All ranks will always emit messages at the ``WARNING`` level or higher.
    """
    from lobotomy.io import add_cached_path_clients

    if log_filter_type is None:
        log_filter_type = LogFilterType(os.environ.get(LOG_FILTER_TYPE_ENV_VAR, "rank0_only"))
    rich.reconfigure(width=max(rich.get_console().width, 180), soft_wrap=True)
    setup_logging(log_filter_type=log_filter_type)
    install_excepthook()
    filter_warnings()
    set_env_variables()
    add_cached_path_clients()
