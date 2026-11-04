"""Single-device outcome-reward reinforcement learning.

Reward functions and text decoding are runtime dependencies; checkpoint resume requires supplying
those dependencies again. Only step-based training durations are supported.
"""

from .data import RLPromptDataLoader
from .loss import RLAlgorithm
from .opd import OPDLoss, OPDTrainModule, OPDTrainModuleConfig
from .random_prefix import RandomPrefixDataLoader, RandomPrefixDataLoaderConfig
from .rewards import RewardBatch, RewardSpec, RewardTokenizer
from .rollout import RolloutBatch
from .rollout_logger import RolloutLoggerCallback
from .train_module import RLTrainModule, RLTrainModuleConfig
from .trainer import RLTrainer, RLTrainerConfig

__all__ = [
    "OPDLoss",
    "OPDTrainModule",
    "OPDTrainModuleConfig",
    "RLAlgorithm",
    "RLPromptDataLoader",
    "RLTrainModule",
    "RLTrainModuleConfig",
    "RLTrainer",
    "RLTrainerConfig",
    "RandomPrefixDataLoader",
    "RandomPrefixDataLoaderConfig",
    "RewardBatch",
    "RewardSpec",
    "RewardTokenizer",
    "RolloutBatch",
    "RolloutLoggerCallback",
]
