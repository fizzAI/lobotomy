"""Training primitives for lobotomy: optimizers, schedulers, and train modules.

The :class:`~lobotomy.cli.Trainer` and its callbacks live in :mod:`lobotomy.cli`.
"""

from . import optim, train_module
from .common import (
    MetricMergeStrategy,
    ReduceType,
    get_inputs_for_loss,
    reshape_inputs_for_loss,
)
from .trainer_protocol import TrainerProtocol

__all__ = [
    "MetricMergeStrategy",
    "ReduceType",
    "TrainerProtocol",
    "get_inputs_for_loss",
    "optim",
    "reshape_inputs_for_loss",
    "train_module",
]
