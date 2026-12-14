import shutil
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as distcp
from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh

from lobotomy import io
from lobotomy.io import api as io_api
from lobotomy.io import dir_is_empty
from lobotomy.modeling.distributed.checkpoint import filesystem
from lobotomy.modeling.distributed.checkpoint.filesystem import (
    RemoteFileSystemReader,
    RemoteFileSystemWriter,
)
from lobotomy.modeling.testing import BACKENDS, run_distributed_test
from lobotomy.runtime.device import get_default_device


@pytest.mark.parametrize("pre_download", [False, True])
@pytest.mark.parametrize("reuse_reader", [False, True])
def test_remote_checkpoint_cache_does_not_mix_sources(
    tmp_path, monkeypatch, pre_download, reuse_reader
):
    """Switch checkpoints with different tensor shapes while reusing a populated work directory."""
    remote_root = tmp_path / "remote"
    prefix = "hf://buckets/test/checkpoints/"
    expected = [torch.arange(8).reshape(4, 2), torch.arange(12).reshape(4, 3) + 100]
    for name, value in zip(("small", "large"), expected, strict=False):
        distcp.save({"weight": value}, checkpoint_id=remote_root / name)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    # Reproduce the legacy cache left behind by an earlier model/run.
    for source in (remote_root / "small").iterdir():
        shutil.copyfile(source, work_dir / source.name)

    def download(url, local_path=None):
        source = remote_root / str(url).removeprefix(prefix)
        if local_path is None:
            return source
        destination = Path(local_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        return destination

    read_bytes = filesystem.get_bytes_range

    def get_bytes_range(path, offset, length):
        if str(path).startswith(prefix):
            path = remote_root / str(path).removeprefix(prefix)
        return read_bytes(path, offset, length)

    monkeypatch.setattr(io, "download", download)
    monkeypatch.setattr(io_api, "download", download)
    monkeypatch.setattr(filesystem, "get_bytes_range", get_bytes_range)
    reader = None
    for name, value in zip(("small", "large"), expected, strict=False):
        if reader is None or not reuse_reader:
            reader = RemoteFileSystemReader(
                prefix + name, work_dir=work_dir, pre_download=pre_download
            )
        else:
            reader.reset(prefix + name)
        assert reader.read_metadata().state_dict_metadata["weight"].size == value.shape
        loaded = {"weight": torch.zeros_like(value)}
        distcp.load(loaded, storage_reader=reader)
        torch.testing.assert_close(loaded["weight"], value)


def run_save_and_load_with_dtensors(
    directory: str,
    thread_count: int | None = 2,
    process_count: int | None = None,
    throttle: bool = False,
):
    mesh = init_device_mesh(get_default_device().type, (dist.get_world_size(),))

    x_full = torch.randn(4, 4, device=get_default_device())
    y_full = torch.randn(4, 8, device=get_default_device())
    # Make sure these tensors are the same across all ranks. We could scatt
    dist.broadcast(x_full, 0)
    dist.broadcast(y_full, 0)

    # Shard the tensors.
    x = distribute_tensor(x_full, mesh, [Shard(dim=0)])
    y = distribute_tensor(y_full, mesh, [Shard(dim=0)])

    # Save the sharded tensors.
    distcp.state_dict_saver.save(
        {"x": x, "y": y},
        checkpoint_id=directory,
        storage_writer=RemoteFileSystemWriter(
            directory,
            thread_count=thread_count,
            process_count=process_count,
            throttle_uploads=throttle,
        ),
    )

    # Now create new sharded copies with a different sharding strategy and load the checkpoint.
    x_loaded = distribute_tensor(torch.zeros_like(x_full), mesh, [Shard(dim=1)])
    y_loaded = distribute_tensor(torch.zeros_like(y_full), mesh, [Shard(dim=1)])
    distcp.state_dict_loader.load(
        {"x": x_loaded, "y": y_loaded},
        checkpoint_id=directory,
        storage_reader=RemoteFileSystemReader(directory, thread_count=thread_count),
    )

    # Make sure the loaded tensors match the original tensors.
    x_full_loaded = x_loaded.full_tensor()
    y_full_loaded = y_loaded.full_tensor()
    torch.testing.assert_close(x_full, x_full_loaded)
    torch.testing.assert_close(y_full, y_full_loaded)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("thread_count", "process_count"),
    [pytest.param(2, None, id="threads"), pytest.param(None, 2, id="processes")],
)
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_save_and_load_locally_with_dtensors(backend, tmp_path, thread_count, process_count):
    run_distributed_test(
        run_save_and_load_with_dtensors,
        backend=backend,
        func_args=(tmp_path, thread_count, process_count),
        start_method="spawn",
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("thread_count", "process_count", "throttle"), [(2, None, True), (2, None, False)]
)
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_save_and_load_remotely_to_s3_with_dtensors(
    backend, s3_checkpoint_dir, thread_count, process_count, throttle
):
    from botocore.exceptions import NoCredentialsError

    try:
        dir_is_empty(s3_checkpoint_dir)
    except NoCredentialsError:
        pytest.skip("Requires AWS credentials")

    run_distributed_test(
        run_save_and_load_with_dtensors,
        backend=backend,
        func_args=(s3_checkpoint_dir, thread_count, process_count, throttle),
        start_method="spawn",  # NOTE: forking causes a crash with boto3
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("thread_count", "process_count", "throttle"), [(2, None, True), (2, None, False)]
)
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_save_and_load_remotely_to_gcs_with_dtensors(
    backend, gcs_checkpoint_dir, thread_count, process_count, throttle
):
    from google.auth.exceptions import DefaultCredentialsError

    try:
        dir_is_empty(gcs_checkpoint_dir)
    except DefaultCredentialsError:
        pytest.skip("Requires authentication with Google Cloud")

    run_distributed_test(
        run_save_and_load_with_dtensors,
        backend=backend,
        func_args=(gcs_checkpoint_dir, thread_count, process_count, throttle),
        start_method="spawn",  # NOTE: forking causes a crash with boto3
    )


@pytest.mark.parametrize("protocol", [2, 5])
@pytest.mark.parametrize("pre_download", [False, True])
def test_load_legacy_olmo_core_metadata(tmp_path, monkeypatch, protocol, pre_download):
    import dataclasses
    import pickle
    import sys
    import types

    from lobotomy.modeling.distributed.checkpoint import get_checkpoint_metadata

    expected = {
        "weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "bias": torch.tensor([2.0, -1.0, 7.0]),
    }
    distcp.save(expected, storage_writer=RemoteFileSystemWriter(tmp_path, thread_count=1))
    metadata_path = tmp_path / ".metadata"
    with metadata_path.open("rb") as f:
        metadata = pickle.load(f)  # noqa: S301 - reads the metadata this test just wrote
    original_storage = metadata.storage_data
    legacy_module = "olmo_core.distributed.checkpoint.filesystem"
    with monkeypatch.context() as patch:
        for module in (
            "olmo_core",
            "olmo_core.distributed",
            "olmo_core.distributed.checkpoint",
            legacy_module,
        ):
            patch.setitem(sys.modules, module, types.ModuleType(module))
        legacy_class = dataclasses.make_dataclass(
            "_StorageInfo",
            [("relative_path", str), ("offset", int), ("length", int)],
        )
        legacy_class.__module__ = legacy_module
        sys.modules[legacy_module]._StorageInfo = legacy_class
        metadata.storage_data = {
            key: legacy_class(**dataclasses.asdict(info)) for key, info in original_storage.items()
        }
        payload = pickle.dumps(metadata, protocol=protocol)
    metadata_path.write_bytes(payload)
    with pytest.raises(ModuleNotFoundError, match="olmo_core"):
        pickle.loads(payload)  # noqa: S301 - reads back the payload this test just wrote
    migrated = get_checkpoint_metadata(tmp_path)
    assert migrated.storage_data == original_storage
    reader = RemoteFileSystemReader(
        tmp_path, pre_download=pre_download, work_dir=tmp_path / "cache"
    )
    loaded = {name: torch.zeros_like(tensor) for name, tensor in expected.items()}
    distcp.load(loaded, storage_reader=reader)
    for name, tensor in expected.items():
        torch.testing.assert_close(loaded[name], tensor)
    assert metadata_path.read_bytes() == payload
    assert legacy_module not in sys.modules
