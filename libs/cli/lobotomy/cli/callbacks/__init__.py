"""
Trainer :class:`Callback` implementations.
"""

from .batch_size_scheduler import BatchSizeSchedulerCallback
from .callback import Callback, CallbackConfig
from .checkpointer import CheckpointerCallback, CheckpointRemovalStrategy
from .comet import CometCallback, CometNotificationSetting
from .config_saver import ConfigSaverCallback
from .console_logger import ConsoleLoggerCallback
from .evaluator_callback import (
    DownstreamEvaluatorCallbackConfig,
    EvaluatorCallback,
    LMEvaluatorCallbackConfig,
)
from .garbage_collector import GarbageCollectorCallback
from .patch_training import PatchTrainingCallback
from .profiler import ProfilerCallback
from .sequence_length_scheduler import SequenceLengthSchedulerCallback
from .speed_monitor import SpeedMonitorCallback
from .swanlab import SwanLabCallback
from .wandb import WandBCallback

__all__ = [
    "BatchSizeSchedulerCallback",
    "Callback",
    "CallbackConfig",
    "CheckpointRemovalStrategy",
    "CheckpointerCallback",
    "CometCallback",
    "CometNotificationSetting",
    "ConfigSaverCallback",
    "ConsoleLoggerCallback",
    "DownstreamEvaluatorCallbackConfig",
    "EvaluatorCallback",
    "GarbageCollectorCallback",
    "LMEvaluatorCallbackConfig",
    "PatchTrainingCallback",
    "ProfilerCallback",
    "SequenceLengthSchedulerCallback",
    "SpeedMonitorCallback",
    "SwanLabCallback",
    "WandBCallback",
]

__doc__ += "\n"
for name in __all__[2:]:
    if name.endswith("Callback"):
        __doc__ += f"- :class:`{name}`\n"
