"""
This module implements a highly efficient, yet flexible, language model trainer.

Features
--------

- Async checkpointing (optional) with local or remote checkpoint directories.
- Supports any type of parallel strategy.
- Async metric logging, with support for custom metrics, even those that need to be reduced across
  ranks.
- Flexible :class:`~lobotomy.cli.callbacks.Callback` system for extending/modifying the training
  loop behavior.
- A powerful set of built-in callbacks (:mod:`lobotomy.cli.callbacks`).

Overview
--------

Call :func:`prepare_training_environment()` at the top of your training script,
then construct your trainer using a :class:`TrainerConfig`. Finally, call :meth:`Trainer.fit()`
and cleanup at the end of your script by calling :func:`teardown_training_environment()`.
For example::

    if __name__ == "__main__":
        prepare_training_environment()

        # Build train module and data loader...

        # Build trainer.
        trainer = trainer_config.build(train_module, data_loader)

        # Run the trainer.
        trainer.fit()

        # Clean up.
        teardown_training_environment()

See the Fizz pretraining guide (``apps/pretrain/lobotomy/pretrain/README.md``) for a complete,
    run-able demonstration.

API Reference
-------------
"""

import contextlib
import logging
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lobotomy.io import add_cached_path_clients
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.distributed import (
    default_distributed_backend,
    init_distributed,
    is_distributed,
)
from lobotomy.runtime.environment import prepare_cli_environment
from lobotomy.runtime.logging import LogFilterType
from lobotomy.runtime.random import seed_all

from .checkpoint import Checkpointer, CheckpointerConfig
from .common import (
    Duration,
    DurationUnit,
    LoadStrategy,
    MetricMergeStrategy,
    ReduceType,
    StepSkipRange,
)
from .config import TrainerConfig
from .trainer import Trainer

__all__ = [
    "Checkpointer",
    "CheckpointerConfig",
    "Duration",
    "DurationUnit",
    "LoadStrategy",
    "MetricMergeStrategy",
    "ReduceType",
    "StepSkipRange",
    "Trainer",
    "TrainerConfig",
    "prepare_training_environment",
    "teardown_training_environment",
]


log = logging.getLogger(__name__)

#: The ``backend`` value that derives the backends from the current accelerator.
AUTO_BACKEND = "auto"


def prepare_training_environment(
    *,
    seed: int | None = None,
    backend: str | None = AUTO_BACKEND,
    timeout: timedelta = timedelta(minutes=15),
    log_filter_type: LogFilterType | None = None,
    shared_filesystem: bool | None = None,
):
    """
    Prepare the environment for training, including setting up the distributed process group
    for distributed training.

    .. tip::
        Internally this calls:

        - :func:`~lobotomy.runtime.distributed.init_distributed()`, which also sets the
          current device of the backend that was chosen, otherwise
          :func:`torch.set_default_device()`.
        - :func:`~lobotomy.runtime.environment.prepare_cli_environment()`

        So there's no need to call those separately.

    .. important::
        This should be invoked at the very start of your training script, such as at the beginning
        of the ``if __name__ == "__main__": ...`` block.

    :param seed: The seed to initialize RNG states with.
    :param backend: The distributed backend to use, if any. Set to ``None`` for non-distributed
        training. The default derives it from the current accelerator, which pairs the
        accelerator's backend with a CPU-only one so the trainer can run async
        checkpointing and bookkeeping collectives on the CPU backend without blocking
        training operations.
    :param timeout: The timeout for initializing the distributed process group.
    :param log_filter_type: Determines which ranks are allowed to emit log messages below the
        ``WARNING`` level. You can also configure this through the env var ``LOG_FILTER_TYPE``.
        If neither are set, this defaults to "rank0_only".

        .. note::
            All ranks will always emit messages at the ``WARNING`` level or higher.
    :param shared_filesystem: Should be set to ``True`` if the checkpoint and working directories
        are in a local filesystem shared by all ranks, e.g. on an NFS drive.
    """
    # Setting the mp start method to "spawn" avoids some data loader segfaults on LUMI.
    with contextlib.suppress(RuntimeError):
        mp.set_start_method("spawn", force=True)

    # Initialize process group.
    if backend == AUTO_BACKEND:
        backend = default_distributed_backend()
    if backend is not None:
        init_distributed(backend=backend, timeout=timeout, shared_filesytem=shared_filesystem)
    else:
        torch.set_default_device(get_default_device())

    # Configure logging, warning filters, exception hooks, and other CLI settings.
    prepare_cli_environment(log_filter_type=log_filter_type)

    # Add custom cached-path clients.
    add_cached_path_clients()

    # Init RNG states.
    if seed is not None:
        seed_all(seed)

    if is_distributed():
        log.info("Using distributed backend %s", dist.get_backend())


def teardown_training_environment():
    """
    To be run at the end of training. Tears down all distributed process groups.
    """
    if is_distributed():
        dist.destroy_process_group()
