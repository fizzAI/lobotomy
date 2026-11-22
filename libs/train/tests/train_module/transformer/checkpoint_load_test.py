from unittest.mock import Mock

import pytest
import torch
from torch.distributed.checkpoint.metadata import Metadata
from torch.distributed.checkpoint.state_dict import StateDictOptions

from lobotomy.train.train_module.transformer.common import state_dict_to_load


@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("optim", [None, True, False])
def test_checkpoint_optimizer_layout_is_detected(flatten, optim):
    keys = {"model.weight": None, "optim.state.weight.exp_avg": None}
    if not flatten:
        keys["optim.param_groups.0.params"] = None
    metadata = Metadata(state_dict_metadata=keys)
    options = StateDictOptions(flatten_optimizer_state_dict=not flatten)
    get_state = Mock(return_value={"model": {"weight": torch.ones(1)}})
    state_dict_to_load(metadata, options, get_state, optim=optim)
    actual_opts = get_state.call_args.args[0]
    assert actual_opts.flatten_optimizer_state_dict == (not flatten if optim is False else flatten)
    assert get_state.call_args.kwargs["optim"] == (optim is not False)
    assert options.flatten_optimizer_state_dict == (not flatten)


def test_missing_optimizer_state_and_non_strict_pruning():
    metadata = Metadata(state_dict_metadata={"model.weight": None})
    state = {"model": {"weight": torch.ones(1), "missing": torch.zeros(1)}}
    get_state = Mock(return_value=state)
    options = StateDictOptions(strict=False)
    loaded = state_dict_to_load(metadata, options, get_state)
    assert get_state.call_args.kwargs["optim"] is False
    assert set(loaded["model"]) == {"weight"}
    with pytest.raises(RuntimeError, match="does not contain optimizer"):
        state_dict_to_load(metadata, options, get_state, optim=True)


@pytest.mark.parametrize(
    "module_class", ["TransformerTrainModule", "TransformerPipelineTrainModule"]
)
def test_checkpoint_state_methods_share_the_module_options(module_class):
    from lobotomy.train.train_module.transformer import (
        TransformerPipelineTrainModule,
        TransformerTrainModule,
    )

    cls = {
        "TransformerTrainModule": TransformerTrainModule,
        "TransformerPipelineTrainModule": TransformerPipelineTrainModule,
    }[module_class]
    module = object.__new__(cls)
    module.state_dict_save_opts = StateDictOptions()
    module.state_dict_load_opts = StateDictOptions()
    module.load_key_mapping = None
    module._get_state_dict = Mock(return_value={"model": {}})

    assert module.state_dict() == {"model": {}}
    module._get_state_dict.assert_called_once_with(module.state_dict_save_opts, optim=True)

    assert module.state_dict_to_save(optim=False) == {"model": {}}
    module._get_state_dict.assert_called_with(module.state_dict_save_opts, optim=False)

    metadata = Metadata(state_dict_metadata={"model.weight": None})
    assert module.state_dict_to_load(metadata) == {"model": {}}
    module._get_state_dict.assert_called_with(module.state_dict_load_opts, optim=False)


def test_legacy_residual_connection_keys_are_requested_from_the_checkpoint():
    """A checkpoint from before the rename stores the tensors under the old names."""
    metadata = Metadata(
        state_dict_metadata={
            "model.blocks.0.attention_hc.read.base": None,
            "model.blocks.0.attention_norm.weight": None,
        }
    )
    state = {
        "model": {
            "blocks.0.attention_residual_stream.read_gate.base": torch.ones(1),
            "blocks.0.attention_norm.weight": torch.ones(1),
        }
    }
    loaded = state_dict_to_load(metadata, StateDictOptions(), Mock(return_value=state))
    assert set(loaded["model"]) == {
        "blocks.0.attention_hc.read.base",
        "blocks.0.attention_norm.weight",
    }


def test_loaded_state_dict_is_migrated_to_current_names():
    """The reverse of the request above, once the tensors are in memory."""
    from lobotomy.train.train_module.transformer import TransformerTrainModule

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_residual_stream = torch.nn.Module()
            self.attention_residual_stream.read_gate = torch.nn.Linear(2, 2, bias=False)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleDict({"0": Block()})

    module = object.__new__(TransformerTrainModule)
    module.model = Model()
    state_dict = {"model": {"blocks.0.attention_hc.read.weight": torch.ones(2, 2)}}
    module.migrate_loaded_state_dict(state_dict)
    assert set(state_dict["model"]) == {"blocks.0.attention_residual_stream.read_gate.weight"}
