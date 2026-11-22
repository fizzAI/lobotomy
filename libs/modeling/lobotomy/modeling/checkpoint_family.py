"""Checkpoint families whose implementation lives above this package.

Core checkpoint loading, generation, and Hugging Face export assume a
:class:`~lobotomy.modeling.nn.transformer.Transformer`. An architecture implemented in
``lobotomy.experiments`` registers a family here when that package is imported, so those
paths can hand the checkpoint over without importing the package that provides it.

Every hook is a callable, so registration never imports the architecture: a family costs
nothing until a checkpoint of that kind is loaded, generated from, or exported.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CheckpointFamily",
    "family_for_config",
    "family_for_object",
    "register_checkpoint_family",
]


@dataclass(frozen=True)
class CheckpointFamily:
    """One non-transformer architecture the checkpoint tools can hand off."""

    name: str
    """Human-readable name, used in error messages."""

    matches: Callable[[dict[str, Any]], bool]
    """Whether a ``config.json`` "model" mapping describes this family."""

    owns: Callable[[Any], bool]
    """Whether this family owns an already-loaded model config object.

    Needed because the config object crosses processes during distributed loading, while
    the mapping it was decoded from does not.
    """

    load_config: Callable[[dict[str, Any]], Any]
    """Decode the "model" mapping into this family's config object."""

    generation_module: Callable[..., Any] | None = None
    """Build a generation module for a checkpoint; see its caller for the signature."""

    convert_to_hf: Callable[..., Any] | None = None
    """Convert a checkpoint to Hugging Face format; same signature as the core converter."""


_FAMILIES: list[CheckpointFamily] = []


def register_checkpoint_family(family: CheckpointFamily) -> None:
    """Make ``family`` available to checkpoint loading, generation, and export."""
    _FAMILIES.append(family)


def family_for_config(model_config: dict[str, Any]) -> CheckpointFamily | None:
    """The registered family that claims the ``config.json`` "model" mapping, if any."""
    return next((family for family in _FAMILIES if family.matches(model_config)), None)


def family_for_object(config: Any) -> CheckpointFamily | None:
    """The registered family that owns an already-loaded config object, if any."""
    return next((family for family in _FAMILIES if family.owns(config)), None)
