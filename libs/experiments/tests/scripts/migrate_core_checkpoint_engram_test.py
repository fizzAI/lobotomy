"""Engram-related coverage for the checkpoint migration tool (moved out of the CLI suite)."""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)

from lobotomy.cli.scripts.migrate_core_checkpoint import migrate_checkpoint
from lobotomy.experiments.testing import tiny_engram_config as tiny_config
from lobotomy.modeling.distributed.checkpoint import load_state_dict, save_state_dict


def _legacy(value):
    if isinstance(value, str):
        return value.replace("engrams.", "tensorized_engrams.")
    if isinstance(value, dict):
        return {_legacy(k): _legacy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_legacy(x) for x in value]
    if isinstance(value, tuple):
        return tuple(_legacy(x) for x in value)
    return value


def _step(model, optim, ids):
    optim.zero_grad()
    loss = model(ids).float().square().mean()
    loss.backward()
    optim.step()
    return loss.detach()


@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("writer", ["torch", "core"])
def test_migration_preserves_checkpoint_and_training(tmp_path, flatten, writer, monkeypatch):
    config = tiny_config()
    model = config.build()
    model.init_weights(device=torch.device("cpu"))
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    ids = torch.tensor([[1, 2, 3, 4]])
    _step(model, optim, ids)
    options = StateDictOptions(flatten_optimizer_state_dict=flatten)
    model_state, optim_state = get_state_dict(model, optim, options=options)
    source = tmp_path / "old"
    source.mkdir()
    raw_config = {"model": config.as_config_dict()}
    raw_config["model"]["tensorized_engram"] = raw_config["model"].pop("engram")
    raw_config["model"]["tensorized_engram"].pop("type")
    (source / "config.json").write_text(json.dumps(raw_config))
    (source / "trainer.pt").write_bytes(b"unchanged trainer state")
    state = {"model": _legacy(model_state), "optim": _legacy(optim_state)}
    storage = source / "model_and_optim"
    if writer == "torch":
        dcp.save(state, checkpoint_id=storage)
    else:
        save_state_dict(storage, state)
    source_hashes = {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }
    destination = tmp_path / "new"
    # The converter must never invoke tensor deserialization. Byte records still use torch.load.
    original_load = torch.load

    def byte_only_load(file, *args, **kwargs):
        assert not isinstance(file, (str, Path))
        result = original_load(file, *args, **kwargs)
        assert not isinstance(result, torch.Tensor)
        return result

    with monkeypatch.context() as context:
        context.setattr(torch, "load", byte_only_load)
        report = migrate_checkpoint(source, destination, buffer_size=37)
    assert report["config_changed"]
    assert report["renamed_keys"]["model_and_optim/.metadata"]
    assert {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    } == source_hashes
    assert (destination / "trainer.pt").read_bytes() == b"unchanged trainer state"
    loaded_config = type(config).from_dict(
        json.loads((destination / "config.json").read_text())["model"]
    )
    restored = loaded_config.build()
    restored.init_weights(device=torch.device("cpu"))
    restored_optim = torch.optim.AdamW(restored.parameters(), lr=0.001)
    # Initialize destination optimizer tensors so DCP has a complete load template.
    _step(restored, restored_optim, ids)
    restored_model_state, restored_optim_state = get_state_dict(
        restored, restored_optim, options=options
    )
    target = {"model": restored_model_state, "optim": restored_optim_state}
    if writer == "core":
        load_state_dict(destination / "model_and_optim", target)
    else:
        dcp.load(target, checkpoint_id=destination / "model_and_optim")
    set_state_dict(
        restored,
        restored_optim,
        model_state_dict=target["model"],
        optim_state_dict=target["optim"],
        options=options,
    )
    torch.testing.assert_close(model(ids), restored(ids))
    torch.testing.assert_close(_step(model, optim, ids), _step(restored, restored_optim, ids))
    for original, converted in zip(model.parameters(), restored.parameters(), strict=False):
        torch.testing.assert_close(original, converted)
