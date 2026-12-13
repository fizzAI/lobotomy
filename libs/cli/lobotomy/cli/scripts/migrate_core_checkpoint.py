"""Convert trusted local OLMo-core checkpoints to the canonical config/key format.

Upstream ``olmo_core`` compatibility is deprecated. The field renames below still apply
to checkpoints written by upstream releases, but class paths in the ``olmo_core``
namespace are not rewritten: they must be importable, or migrated explicitly (see
``lobotomy.cli.standalone.migrate_checkpoint_config`` for one such migration). Every call that
sees an ``olmo_core`` class path emits a :class:`DeprecationWarning`. New upstream
layouts will not be supported; migrate existing checkpoints now.
"""

import argparse
import copy
import hashlib
import io
import json
import pickle
import re
import shutil
import tempfile
import types
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch.distributed.checkpoint.metadata import BytesStorageMetadata, Metadata

# These are checkpoint/config migrations, not aliases accepted by runtime classes.
FORMAT_VERSION = 1
#: ``TransformerConfig.engram`` is an opaque sub-config, decoded from its recorded class
#: path, so the renamed legacy field has to name the class that now holds both variants.
_ENGRAM_CONFIG_CLASS = "lobotomy.experiments.nn.engram.EngramConfig"
_SCHEDULERS = {
    "constant",
    "constant_with_warmup",
    "wsd",
    "fractionation",
    "power_lr",
    "linear_with_warmup",
    "cos_with_warmup",
}
_SCHEDULER_CLASSES = {
    "ConstantScheduler",
    "ConstantWithWarmup",
    "WSD",
    "FractionationScheduler",
    "PowerLR",
    "LinearWithWarmup",
    "CosWithWarmup",
}
_MAX_RECORD_BYTES = 64 * 1024 * 1024
_MAX_METADATA_BYTES = 256 * 1024 * 1024


def migrate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a migrated copy of an experiment config, rejecting conflicting aliases.

    Warns with :class:`DeprecationWarning` when the config still names ``olmo_core``
    classes, since that namespaced compatibility is deprecated and is not rewritten.
    """
    result = copy.deepcopy(config)
    legacy_classes: set[str] = set()

    def alias(value, old, new, transform=lambda x: x):
        if old not in value:
            return
        previous = value.pop(old)
        if previous is None:
            return
        previous = transform(previous)
        if new in value and value[new] is not None and value[new] != previous:
            raise ValueError(f"Conflicting checkpoint config fields: {old}, {new}")
        value[new] = previous

    def visit(value, path=()):
        if isinstance(value, list):
            for child in value:
                visit(child, path)
        elif isinstance(value, dict):
            if "sequence_mixer" in value or ("attention" in value and "layer_norm" in value):
                alias(value, "attention", "sequence_mixer")
            if "use_flash" in value:
                use_flash = value.pop("use_flash")
                if use_flash:
                    if value.get("backend") not in (None, "flash_2"):
                        raise ValueError("Conflicting use_flash and backend")
                    value["backend"] = "flash_2"
            class_path = value.get("_CLASS_", "")
            if class_path.startswith("olmo_core."):
                legacy_classes.add(class_path)
            class_name = class_path.rsplit(".", 1)[-1]
            if (
                value.get("type") in _SCHEDULERS
                or class_name in _SCHEDULER_CLASSES
                or (path and path[-1] == "scheduler")
            ):
                for old, new in [
                    ("warmup_steps", "warmup"),
                    ("decay_steps", "decay"),
                    ("schedulers_max_steps", "schedulers_max"),
                ]:
                    alias(value, old, new)
            if "tensorized_engram" in value:
                # ``tensorized_engram`` used to be its own config type; it is now one
                # variant of the Engram config, selected by ``type``.
                alias(
                    value,
                    "tensorized_engram",
                    "engram",
                    lambda x: {
                        **{k: v for k, v in x.items() if k != "_CLASS_"},
                        "_CLASS_": _ENGRAM_CONFIG_CLASS,
                        "type": "tensorized",
                    },
                )
            value.pop("force_recompute_fp8_weight_in_bwd", None)
            if path and path[-1] == "float8_config":
                # MX settings moved to 'ao_mxfp8'; the old per-tensor options are gone.
                value.pop("ao_mx", None)
            if "model" in path and "vocab_size" in value:
                for old in ("compile", "dp_config", "tp_config", "float8_config"):
                    value.pop(old, None)
            if path == ():
                value.pop("launch", None)
                if value.get("_CLASS_", "").startswith("lobotomy.modeling.internal."):
                    value["_CLASS_"] = "lobotomy.cli.script_utils.ExperimentConfig"
                    value.pop("run_name", None)
                    value.pop("backend", None)
            if path == ("trainer", "callbacks"):
                for name in list(value):
                    callback = value[name]
                    if name in {"beaker", "slack_notifier"} or (
                        isinstance(callback, dict)
                        and (
                            callback.get("type") in {"beaker", "slack_notifier"}
                            or callback.get("_CLASS_", "").endswith(
                                (".BeakerCallback", ".SlackNotifierCallback")
                            )
                        )
                    ):
                        del value[name]
            for name, child in value.items():
                visit(child, (*path, name))

    visit(result)
    if legacy_classes:
        warnings.warn(
            f"{len(legacy_classes)} configuration classes still use the deprecated "
            "'olmo_core' namespace and were left unchanged; migrate those class paths "
            "explicitly. See 'Import path changes' in docs/migrations.md.",
            DeprecationWarning,
            stacklevel=2,
        )
    return result


def _rename(name: str) -> str:
    return re.sub(r"(^|\.)tensorized_engrams\.", r"\1engrams.", name)


def _rename_object(value):
    if isinstance(value, str):
        return _rename(value)
    if isinstance(value, list):
        return [_rename_object(x) for x in value]
    if isinstance(value, tuple):
        return tuple(_rename_object(x) for x in value)
    if isinstance(value, dict):
        out = {}
        for key, child in value.items():
            new_key = _rename_object(key)
            if new_key in out:
                raise ValueError(f"Conflicting migrated keys: {new_key}")
            out[new_key] = _rename_object(child)
        return out
    return value


class _ByteRecordUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        """Resolve byte-record globals without permitting tensor allocation."""
        # Reject tensor rebuilds before persistent storage can be allocated.
        if module.startswith("torch") and (name.startswith("_rebuild") or name.endswith("Storage")):
            raise ValueError("Tensor storage inside a non-tensor record is unsupported")
        return super().find_class(module, name)


def _load_byte_record(payload: bytes):
    module = types.ModuleType("checkpoint_byte_records")
    module.Unpickler = _ByteRecordUnpickler
    module.load = pickle.load
    return torch.load(
        io.BytesIO(payload), map_location="cpu", weights_only=False, pickle_module=module
    )


def _read_metadata(path: Path) -> Metadata:
    if path.stat().st_size > _MAX_METADATA_BYTES:
        raise ValueError(f"Metadata exceeds {_MAX_METADATA_BYTES} bytes: {path}")
    with path.open("rb") as stream:
        # The metadata was written by torch.distributed.checkpoint, which pickles it.
        metadata = pickle.load(stream)  # noqa: S301
    if not isinstance(metadata, Metadata) or not isinstance(metadata.storage_data, dict):
        raise TypeError(f"Unsupported distributed checkpoint metadata: {path}")
    return metadata


def _storage_path(directory: Path, relative_path: str) -> Path:
    path = directory / relative_path
    if Path(relative_path).is_absolute() or not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"Storage path escapes checkpoint directory: {relative_path}")
    return path


def _validate_storage(directory: Path, metadata: Metadata) -> None:
    for index, entry in metadata.storage_data.items():
        if index.fqn not in metadata.state_dict_metadata:
            raise ValueError(f"Storage index has no metadata: {index.fqn}")
        path = _storage_path(directory, entry.relative_path)
        if (
            entry.offset < 0
            or entry.length < 0
            or entry.offset + entry.length > path.stat().st_size
        ):
            raise ValueError(f"Invalid storage range for {index.fqn}")


def _reject_byte_record_tensors(obj, fqn: str) -> None:
    """Reject tensors inside a byte record, which would defeat the record size bound."""
    if isinstance(obj, torch.Tensor):
        raise TypeError(f"Unsupported tensor inside byte record: {fqn}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _reject_byte_record_tensors(k, fqn)
            _reject_byte_record_tensors(v, fqn)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_byte_record_tensors(item, fqn)


def _migrate_metadata(directory: Path, metadata: Metadata) -> dict[str, str]:
    names = {name: _rename(name) for name in metadata.state_dict_metadata}
    if len(set(names.values())) != len(names):
        raise ValueError("Legacy and current Engram keys collide")
    storage = {}
    # Byte records contain optimizer parameter names. Append rewritten records, leaving
    # tensor byte ranges intact even when records share the same storage file.
    for index, entry in metadata.storage_data.items():
        stored_entry = entry
        if isinstance(metadata.state_dict_metadata[index.fqn], BytesStorageMetadata):
            if entry.length > _MAX_RECORD_BYTES:
                raise ValueError(
                    f"Non-tensor record exceeds {_MAX_RECORD_BYTES} bytes: {index.fqn}"
                )
            path = _storage_path(directory, entry.relative_path)
            with path.open("rb") as stream:
                stream.seek(entry.offset)
                payload = stream.read(entry.length)
            value = _load_byte_record(payload)

            _reject_byte_record_tensors(value, index.fqn)
            migrated = _rename_object(value)
            if migrated != value:
                buffer = io.BytesIO()
                torch.save(migrated, buffer)
                if buffer.tell() > _MAX_RECORD_BYTES:
                    raise ValueError("Migrated non-tensor record is too large")
                with path.open("ab") as writer:
                    offset = writer.tell()
                    writer.write(buffer.getbuffer())
                stored_entry = replace(entry, offset=offset, length=buffer.tell())
        storage[replace(index, fqn=names[index.fqn])] = stored_entry
    metadata.storage_data = storage
    metadata.state_dict_metadata = {names[k]: v for k, v in metadata.state_dict_metadata.items()}
    # Planner paths contain both dotted FQNs and individual path components.
    metadata.planner_data = _rename_object(metadata.planner_data)
    if isinstance(metadata.planner_data, dict):
        metadata.planner_data = {
            k: (
                tuple("engrams" if x == "tensorized_engrams" else x for x in v)
                if isinstance(v, tuple)
                else v
            )
            for k, v in metadata.planner_data.items()
        }
    _validate_storage(directory, metadata)
    with (directory / ".metadata").open("wb") as metadata_writer:
        pickle.dump(metadata, metadata_writer)
    return {old: new for old, new in names.items() if old != new}


def migrate_checkpoint(
    input_path: str | Path,
    output_path: str | Path,
    *,
    dry_run: bool = False,
    buffer_size: int = 8 * 1024 * 1024,
) -> dict[str, Any]:
    """Migrate a trusted local checkpoint without loading any tensor storage.

    :param input_path: Experiment checkpoint directory with config.json and DCP storage.
    :param output_path: Separate, nonexistent destination directory.
    :param dry_run: Validate input and report migrations without creating output.
    :param buffer_size: Maximum streaming copy buffer size in bytes.
    :returns: Migration report including copied-file checksums and renamed keys.
    :raises ValueError: For conflicting fields, unsupported formats, or invalid storage.
    """
    if "://" in str(input_path) or "://" in str(output_path):
        raise ValueError("Use local checkpoint directories; download remote checkpoints first")
    source, destination = Path(input_path).resolve(), Path(output_path).resolve()
    if buffer_size < 1:
        raise ValueError("buffer_size must be positive")
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Output must be a nonexistent directory outside the source")
    if (source / "config.json").stat().st_size > _MAX_RECORD_BYTES:
        raise ValueError("Checkpoint config exceeds the non-tensor record limit")
    config = json.loads((source / "config.json").read_text())
    new_config = migrate_config(config)
    metadata_paths = sorted(source.rglob(".metadata"))
    if not metadata_paths:
        raise ValueError("Expected directory-based distributed checkpoint metadata")
    report: dict[str, Any] = {
        "migration_version": FORMAT_VERSION,
        "source_format": "olmo-core-dcp-legacy",
        "target_format": "olmo-core-dcp-canonical-v1",
        "config_changed": config != new_config,
        "renamed_keys": {},
        "files": {},
    }
    for path in metadata_paths:
        metadata = _read_metadata(path)
        _validate_storage(path.parent, metadata)
        names = {name: _rename(name) for name in metadata.state_dict_metadata}
        if len(set(names.values())) != len(names):
            raise ValueError("Legacy and current Engram keys collide")
        report["renamed_keys"][str(path.relative_to(source))] = {
            k: v for k, v in names.items() if k != v
        }
    if dry_run:
        return report
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    # The handler below only removes the staging directory, so the raises inside the block are
    # not exception translation and carry a TRY301 waiver each.
    try:
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Checkpoint symlinks are unsupported: {path}")  # noqa: TRY301
            relative = path.relative_to(source)
            target = staging / relative
            if path.is_dir():
                target.mkdir(exist_ok=True)
                continue
            digest = hashlib.sha256()
            with path.open("rb") as reader, target.open("wb") as writer:
                while block := reader.read(buffer_size):
                    digest.update(block)
                    writer.write(block)
            # Verify the copied content before modifying configs or byte records.
            copied = hashlib.sha256()
            with target.open("rb") as reader:
                while block := reader.read(buffer_size):
                    copied.update(block)
            if digest.digest() != copied.digest():
                raise ValueError(f"Copy checksum mismatch: {relative}")  # noqa: TRY301
            report["files"][str(relative)] = digest.hexdigest()
        for path in metadata_paths:
            target = staging / path.relative_to(source)
            _migrate_metadata(target.parent, _read_metadata(target))
        (staging / "config.json").write_text(json.dumps(new_config, indent=2) + "\n")
        (staging / "migration.json").write_text(json.dumps(report, indent=2) + "\n")
        # Do not replace an output that appeared during conversion.
        if destination.exists():
            raise FileExistsError(destination)  # noqa: TRY301
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return report


def main() -> None:
    """Run the out-of-core checkpoint migration command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path")
    parser.add_argument("output_path")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--buffer-size-mib", type=int, default=8)
    args = parser.parse_args()
    migrate_checkpoint(
        args.input_path,
        args.output_path,
        dry_run=args.dry_run,
        buffer_size=args.buffer_size_mib * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
