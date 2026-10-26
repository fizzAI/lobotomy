import copy
import json
import pickle
from pathlib import Path
from lobotomy.modeling.testing import tiny_engram_config as tiny_config

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)

from lobotomy.modeling.distributed.checkpoint import load_state_dict, save_state_dict
from lobotomy.cli.scripts.migrate_core_checkpoint import migrate_checkpoint, migrate_config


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
    for original, converted in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(original, converted)


def test_config_migrations_are_contextual_and_idempotent():
    config = {
        "model": {
            "vocab_size": 10,
            "compile": True,
            "block": {
                "attention": {"use_flash": True},
                "layer_norm": {},
            },
        },
        "train_module": {
            "scheduler": {
                "type": "sequential",
                "schedulers_max_steps": [10],
                "schedulers": [{"type": "wsd", "warmup_steps": 2, "decay_steps": 3}],
            }
        },
        "trainer": {
            "callbacks": {
                "beaker": {},
                "slack_notifier": {},
                "renamed_slack": {
                    "_CLASS_": "lobotomy.cli.callbacks.slack_notifier.SlackNotifierCallback"
                },
                "typed_slack": {"type": "slack_notifier"},
                "sequence_length": {"warmup_steps": 100},
            }
        },
        "float8": {"force_recompute_fp8_weight_in_bwd": True},
        "launch": {},
    }
    original = copy.deepcopy(config)
    new = migrate_config(config)
    assert config == original
    assert new["model"]["block"]["sequence_mixer"] == {"backend": "flash_2"}
    assert "compile" not in new["model"]
    assert "launch" not in new
    assert new["trainer"]["callbacks"] == {"sequence_length": {"warmup_steps": 100}}
    assert new["float8"] == {}
    scheduler = new["train_module"]["scheduler"]
    assert scheduler["schedulers_max"] == [10]
    assert scheduler["schedulers"][0] == {"type": "wsd", "warmup": 2, "decay": 3}
    assert migrate_config(new) == new


@pytest.mark.parametrize(
    "config",
    [
        {"model": {"engram": {"type": "hashed"}, "tensorized_engram": {"rank": 4}}},
        {"train_module": {"scheduler": {"warmup": 3, "warmup_steps": 2}}},
        {"model": {"block": {"layer_norm": {}, "attention": {}, "sequence_mixer": {"n_heads": 2}}}},
        {"model": {"block": {"sequence_mixer": {"use_flash": True, "backend": "torch"}}}},
    ],
)
def test_conflicting_config_fields(config):
    with pytest.raises(ValueError, match="Conflicting"):
        migrate_config(config)


def _checkpoint(tmp_path):
    source = tmp_path / "old"
    source.mkdir()
    (source / "config.json").write_text('{"model": {}}')
    dcp.save(
        {"model": {"tensorized_engrams.0.weight": torch.ones(8)}},
        checkpoint_id=source / "model_and_optim",
    )
    return source


def test_dry_run_and_existing_destination(tmp_path):
    source = _checkpoint(tmp_path)
    output = tmp_path / "new"
    assert migrate_checkpoint(source, output, dry_run=True)["renamed_keys"]
    assert not output.exists()
    output.mkdir()
    with pytest.raises(ValueError, match="nonexistent"):
        migrate_checkpoint(source, output)
    with pytest.raises(ValueError, match="outside"):
        migrate_checkpoint(source, source / "child")


def test_missing_storage_and_collision(tmp_path):
    source = _checkpoint(tmp_path)
    path = source / "model_and_optim" / ".metadata"
    with path.open("rb") as stream:
        metadata = pickle.load(stream)
    entry = next(iter(metadata.storage_data.values()))
    storage_file = path.parent / entry.relative_path
    contents = storage_file.read_bytes()
    storage_file.unlink()
    with pytest.raises(FileNotFoundError):
        migrate_checkpoint(source, tmp_path / "new")
    storage_file.write_bytes(contents)
    legacy = next(iter(metadata.state_dict_metadata))
    metadata.state_dict_metadata[
        legacy.replace("tensorized_engrams", "engrams")
    ] = metadata.state_dict_metadata[legacy]
    path.write_bytes(pickle.dumps(metadata))
    with pytest.raises(ValueError, match="collide"):
        migrate_checkpoint(source, tmp_path / "new")


def test_failure_removes_partial_output(tmp_path, monkeypatch):
    source = _checkpoint(tmp_path)
    from scripts import migrate_core_checkpoint as migration

    def fail(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(migration, "_migrate_metadata", fail)
    with pytest.raises(OSError, match="interrupted"):
        migrate_checkpoint(source, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    assert not list(tmp_path.glob(".new-*"))


def test_class_annotated_config_migration():
    raw = {
        "_CLASS_": "lobotomy.modeling.internal.experiment.ExperimentConfig",
        "run_name": "old-run",
        "backend": "gloo",
        "model": {
            "tensorized_engram": {
                "_CLASS_": "lobotomy.modeling.nn.tensorized_engram.TensorizedEngramConfig",
                "rank": 4,
            },
        },
        "train_module": {
            "scheduler": {
                "schedulers": [
                    {
                        "_CLASS_": "lobotomy.train.optim.scheduler.CosWithWarmup",
                        "warmup_steps": 10,
                    }
                ]
            }
        },
        "trainer": {
            "callbacks": {
                "custom_name": {"_CLASS_": "lobotomy.cli.callbacks.beaker.BeakerCallback"}
            }
        },
    }
    migrated = migrate_config(raw)
    assert migrated["_CLASS_"] == "lobotomy.cli.script_utils.ExperimentConfig"
    assert "run_name" not in migrated and "backend" not in migrated
    assert migrated["model"]["engram"] == {"type": "tensorized", "rank": 4}
    assert migrated["train_module"]["scheduler"]["schedulers"][0]["warmup"] == 10
    assert migrated["trainer"]["callbacks"] == {}


def test_copy_memory_is_bounded(tmp_path):
    import tracemalloc

    source = tmp_path / "old"
    source.mkdir()
    (source / "config.json").write_text('{"model": {}}')
    tensor = torch.zeros(16 * 1024 * 1024, dtype=torch.float32)
    dcp.save({"model": {"weight": tensor}}, checkpoint_id=source / "model_and_optim")
    del tensor
    tracemalloc.start()
    try:
        migrate_checkpoint(source, tmp_path / "new", buffer_size=1024 * 1024)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # A 64 MiB tensor is copied with 1 MiB buffers, never deserialized.
    assert peak < 8 * 1024 * 1024


def test_byte_records_cannot_materialize_tensor_storage():
    import io

    from lobotomy.cli.scripts.migrate_core_checkpoint import _load_byte_record

    payload = io.BytesIO()
    torch.save({"unexpected": torch.ones(1)}, payload)
    with pytest.raises(ValueError, match="Tensor storage"):
        _load_byte_record(payload.getvalue())
