import copy
import pickle

import pytest
import torch
import torch.distributed.checkpoint as dcp

from lobotomy.cli.scripts.migrate_core_checkpoint import migrate_checkpoint, migrate_config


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
            "float8_config": {"ao_mx": None, "enabled": False},
            "scheduler": {
                "type": "sequential",
                "schedulers_max_steps": [10],
                "schedulers": [{"type": "wsd", "warmup_steps": 2, "decay_steps": 3}],
            },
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
    assert new["train_module"]["float8_config"] == {"enabled": False}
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
        # This test wrote the metadata above, with torch's own checkpoint pickling.
        metadata = pickle.load(stream)  # noqa: S301
    entry = next(iter(metadata.storage_data.values()))
    storage_file = path.parent / entry.relative_path
    contents = storage_file.read_bytes()
    storage_file.unlink()
    with pytest.raises(FileNotFoundError):
        migrate_checkpoint(source, tmp_path / "new")
    storage_file.write_bytes(contents)
    legacy = next(iter(metadata.state_dict_metadata))
    metadata.state_dict_metadata[legacy.replace("tensorized_engrams", "engrams")] = (
        metadata.state_dict_metadata[legacy]
    )
    path.write_bytes(pickle.dumps(metadata))
    with pytest.raises(ValueError, match="collide"):
        migrate_checkpoint(source, tmp_path / "new")


def test_failure_removes_partial_output(tmp_path, monkeypatch):
    source = _checkpoint(tmp_path)
    from lobotomy.cli.scripts import migrate_core_checkpoint as migration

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
                "_CLASS_": "lobotomy.experiments.nn.tensorized_engram.TensorizedEngramConfig",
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
    assert "run_name" not in migrated
    assert "backend" not in migrated
    assert migrated["model"]["engram"] == {
        "_CLASS_": "lobotomy.experiments.nn.engram.EngramConfig",
        "type": "tensorized",
        "rank": 4,
    }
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
