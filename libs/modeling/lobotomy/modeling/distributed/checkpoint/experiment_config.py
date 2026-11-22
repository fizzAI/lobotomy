"""The single reader for the experiment configuration stored with a checkpoint.

Every checkpoint directory written by the trainer contains a ``config.json`` holding
the full experiment configuration (``model``, ``dataset``, ``train_module``, ...).
Call sites that only need part of it should extract their sub-config from the
returned dict instead of reimplementing the file lookup and error handling.

Error policy: a missing config file raises :class:`FileNotFoundError`, and a file that
is not an experiment config raises :class:`RuntimeError`. Callers wanting a lenient
policy (for example probing a file that may be a Hugging Face config instead) catch
those two exceptions explicitly and decide what to do.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from lobotomy.io import download, file_exists

if TYPE_CHECKING:
    from lobotomy.io.aliases import PathOrStr


def load_experiment_config(config_path: PathOrStr) -> dict[str, Any]:
    """Load and validate an experiment config JSON file.

    :param config_path: Path or URL to a ``config.json`` file.
    :raises FileNotFoundError: If the file does not exist.
    :raises RuntimeError: If the file is not an OLMo Core experiment config.
    """
    if not file_exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")

    with download(config_path).open("r", encoding="utf-8") as f:
        config_dict = json.load(f)

    if "model" not in config_dict:
        raise RuntimeError(f"Config file at {config_path} is not an OLMo core experiment config")

    return config_dict


def load_experiment_config_from_checkpoint(checkpoint_dir: PathOrStr) -> dict[str, Any]:
    """Load the experiment config (``config.json``) from a checkpoint directory.

    :param checkpoint_dir: Path or URL to a checkpoint directory.
    :raises FileNotFoundError: If the checkpoint has no ``config.json``.
    :raises RuntimeError: If the file is not an OLMo Core experiment config.
    """
    return load_experiment_config(f"{checkpoint_dir}/config.json")
