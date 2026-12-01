"""Inline environments. Importing this package registers every built-in choice.

New environments are added by importing their module here; selection is
``--env.type=NAME`` through the :class:`EnvConfig` registry.
"""

from . import addition, echo, ifrlvr, instruct, reward_model
from .base import EnvConfig, Environment

__all__ = [
    "EnvConfig",
    "Environment",
    "addition",
    "echo",
    "ifrlvr",
    "instruct",
    "reward_model",
]
