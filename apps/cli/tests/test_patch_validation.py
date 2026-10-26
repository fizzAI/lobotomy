"""Focused coverage for the relocated patch-training validation.

The train module validates the data-loader shape/progress; the trainer (which owns the
callback collection) validates that a transition callback is present. Existing patch
tests exercise the happy-path transition but not these rejections.
"""

from unittest.mock import MagicMock

import pytest

from lobotomy.cli.callbacks.patch_training import PatchTrainingCallback
from lobotomy.cli.trainer import Trainer
from lobotomy.data.patch_data_loader import PatchDataLoader
from lobotomy.modeling.exceptions import OLMoConfigurationError
from lobotomy.train.train_module.transformer.patch import PatchTrainingConfig
from lobotomy.train.train_module.transformer.train_module import TransformerTrainModule


def _module(patch):
    module = object.__new__(TransformerTrainModule)
    module.patch = patch
    return module


def _trainer(train_module, callbacks):
    trainer = MagicMock()
    trainer.train_module = train_module
    trainer.callbacks = callbacks
    return trainer


def _patch_loader(patch, steps):
    loader = MagicMock(spec=PatchDataLoader)
    loader.patch_size = patch.size
    loader.patch_steps = patch.patch_steps
    loader.global_batch_size = patch.batch_size
    loader.steps = steps
    return loader


def test_missing_transition_callback_rejected():
    patch = PatchTrainingConfig(size=4, patch_steps=2, token_steps=3, batch_size=1)
    module = _module(patch)
    trainer = _trainer(module, {})
    trainer._validate_patch_training_callback = (
        lambda: Trainer._validate_patch_training_callback(trainer)
    )
    with pytest.raises(OLMoConfigurationError, match="PatchTrainingCallback"):
        trainer._validate_patch_training_callback()


def test_transition_callback_present_accepted():
    patch = PatchTrainingConfig(size=4, patch_steps=2, token_steps=3, batch_size=1)
    module = _module(patch)
    trainer = _trainer(module, {"patch": PatchTrainingCallback()})
    Trainer._validate_patch_training_callback(trainer)


def test_no_callback_required_without_token_phase():
    patch = PatchTrainingConfig(size=4, patch_steps=2, token_steps=0, batch_size=1)
    module = _module(patch)
    trainer = _trainer(module, {})
    Trainer._validate_patch_training_callback(trainer)


def test_mismatched_loader_rejected():
    patch = PatchTrainingConfig(size=4, patch_steps=2, token_steps=3, batch_size=1)
    module = _module(patch)
    loader = _patch_loader(patch, steps=0)
    loader.patch_size = patch.size + 1
    module._trainer = MagicMock(data_loader=loader, global_step=0)
    with pytest.raises(OLMoConfigurationError, match="matching PatchDataLoader"):
        module._validate_patch_loader()


def test_non_patch_loader_rejected():
    patch = PatchTrainingConfig(size=4, patch_steps=2, token_steps=3, batch_size=1)
    module = _module(patch)
    module._trainer = MagicMock(data_loader=MagicMock(), global_step=0)
    with pytest.raises(OLMoConfigurationError, match="matching PatchDataLoader"):
        module._validate_patch_loader()


def test_loader_progress_mismatch_rejected():
    patch = PatchTrainingConfig(size=4, patch_steps=2, token_steps=3, batch_size=1)
    module = _module(patch)
    module._trainer = MagicMock(data_loader=_patch_loader(patch, steps=0), global_step=1)
    with pytest.raises(OLMoConfigurationError, match="progress disagrees"):
        module._validate_patch_loader()


def test_matching_loader_accepted():
    patch = PatchTrainingConfig(size=4, patch_steps=2, token_steps=3, batch_size=1)
    module = _module(patch)
    module._trainer = MagicMock(data_loader=_patch_loader(patch, steps=1), global_step=1)
    module._validate_patch_loader()
