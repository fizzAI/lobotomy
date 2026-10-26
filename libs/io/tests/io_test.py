from glob import glob

import pytest

import lobotomy.io as io
from lobotomy.io import (
    _s3_retry_condition,
    copy_dir,
    copy_file,
    file_exists,
    get_bytes_range,
    get_file_size,
    glob_directory,
    list_directory,
    remove_file,
    upload,
)
from lobotomy.io import fs_cache


def test_get_file_size_cache_can_be_bypassed(tmp_path, monkeypatch):
    monkeypatch.setenv(fs_cache.CACHE_DIR_ENV_VAR, str(tmp_path / "cache"))
    calls: list[str] = []
    monkeypatch.setattr(io, "_http_file_size", lambda url: calls.append(url) or len(calls) * 10)
    url = "http://example.invalid/data.bin"

    assert get_file_size(url) == 10
    assert get_file_size(url) == 10
    assert len(calls) == 1  # the second call was served from the filesystem cache

    assert get_file_size(url, use_cache=False) == 20
    assert len(calls) == 2


def test_local_byte_ranges(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"0123456789")
    assert get_file_size(path) == 10
    assert get_bytes_range(path, 2, 4) == b"2345"
    assert get_bytes_range(path, 10, 0) == b""
    assert get_bytes_range(path, 7, 3) == b"789"


def test_s3_retry_condition_includes_ssl_errors():
    import ssl

    import botocore.exceptions as boto_errors

    # Transient network/SSL errors should be retried.
    assert _s3_retry_condition(ssl.SSLError("handshake failure")) is True
    assert _s3_retry_condition(boto_errors.ConnectionError(error="reset")) is True

    # Non-transient errors should not be retried.
    assert _s3_retry_condition(ValueError("not a network error")) is False


def test_local_functionality(tmp_path):
    (tmp_path / "file1.json").touch()
    (tmp_path / "dir1").mkdir()
    (tmp_path / "dir1" / "file2").touch()
    (tmp_path / "dir1" / "file3.json").touch()

    # Should only list immediate children (files and dirs), but not files in subdirs.
    # The paths returned should be full paths.
    assert set(list_directory(tmp_path)) == {f"{tmp_path}/file1.json", f"{tmp_path}/dir1"}
    assert set(list_directory(tmp_path, recurse=True)) == {
        f"{tmp_path}/file1.json",
        f"{tmp_path}/dir1",
        f"{tmp_path}/dir1/file2",
        f"{tmp_path}/dir1/file3.json",
    }

    (tmp_path / "dir1" / "subdir1").mkdir()
    (tmp_path / "dir1" / "subdir1" / "file1").touch()
    (tmp_path / "dir1" / "subdir1" / "file4.json").touch()

    copy_dir(tmp_path / "dir1", tmp_path / "dir2")
    assert set(list_directory(tmp_path / "dir2", recurse=True)) == {
        f"{tmp_path}/dir2/file2",
        f"{tmp_path}/dir2/file3.json",
        f"{tmp_path}/dir2/subdir1",
        f"{tmp_path}/dir2/subdir1/file1",
        f"{tmp_path}/dir2/subdir1/file4.json",
    }

    # Test glob_directory with local files
    # Should list top-level json files
    assert set(glob_directory(f"{tmp_path}/*.json")) == {
        f"{tmp_path}/file1.json",
    }

    # Should list all json files
    assert set(glob_directory(f"{tmp_path}/**/*.json")) == {
        f"{tmp_path}/file1.json",
        f"{tmp_path}/dir1/file3.json",
        f"{tmp_path}/dir1/subdir1/file4.json",
        f"{tmp_path}/dir2/file3.json",
        f"{tmp_path}/dir2/subdir1/file4.json",
    }

    # Should list nested json files in dir1
    assert set(glob_directory(f"{tmp_path}/dir1/**/file*.json")) == {
        f"{tmp_path}/dir1/file3.json",
        f"{tmp_path}/dir1/subdir1/file4.json",
    }


def _run_remote_functionality(tmp_path, remote_dir):
    (tmp_path / "file1.json").touch()
    (tmp_path / "dir1").mkdir()
    (tmp_path / "dir1" / "file2.json").touch()

    assert not file_exists(f"{remote_dir}/dir1/file2.json")

    for path in tmp_path.glob("**/*"):
        if not path.is_file():
            continue
        rel_path = path.relative_to(tmp_path)
        upload(path, f"{remote_dir}/{rel_path}")
        assert file_exists(f"{remote_dir}/{rel_path}")

    # Should only list immediate children (files and dirs), but not files in subdirs.
    # The paths returned should be full paths.
    assert set(list_directory(remote_dir)) == {
        f"{remote_dir}/file1.json",
        f"{remote_dir}/dir1",
    }

    # Should list all children.
    assert set(list_directory(remote_dir, recurse=True)) == {
        f"{remote_dir}/file1.json",
        f"{remote_dir}/dir1",
        f"{remote_dir}/dir1/file2.json",
    }

    # Should list top-level json files.
    assert set(glob_directory(f"{remote_dir}/*.json")) == {
        f"{remote_dir}/file1.json",
    }

    # Should list all json files.
    assert set(glob_directory(f"{remote_dir}/**/*.json")) == {
        f"{remote_dir}/file1.json",
        f"{remote_dir}/dir1/file2.json",
    }

    # Should list nested json file
    assert set(glob_directory(f"{remote_dir}/dir1/file*.json")) == {
        f"{remote_dir}/dir1/file2.json",
    }

    # Try copying to a file that already exists.
    with pytest.raises(FileExistsError):
        copy_file(f"{remote_dir}/dir1/file2.json", tmp_path / "dir1/file2.json")
    copy_file(f"{remote_dir}/dir1/file2.json", tmp_path / "dir1/file2.json", save_overwrite=True)

    # Copy to a new file that doesn't exist.
    copy_file(f"{remote_dir}/dir1/file2.json", tmp_path / "dir2/file2.json")
    assert (tmp_path / "dir2/file2.json").is_file()

    # Copy dir.
    copy_dir(f"{remote_dir}", tmp_path / "dir3")
    assert (tmp_path / "dir3/dir1/file2.json").is_file()

    # Remove a file from the remote dir.
    remove_file(f"{remote_dir}/file1.json")
    assert set(list_directory(remote_dir, recurse=True)) == {
        f"{remote_dir}/dir1",
        f"{remote_dir}/dir1/file2.json",
    }


def test_s3_functionality(tmp_path, s3_checkpoint_dir):
    from botocore.exceptions import NoCredentialsError

    try:
        _run_remote_functionality(tmp_path, s3_checkpoint_dir)
    except NoCredentialsError:
        pytest.skip("Requires AWS credentials")


def test_gcs_functionality(tmp_path, gcs_checkpoint_dir):
    from google.auth.exceptions import DefaultCredentialsError

    try:
        _run_remote_functionality(tmp_path, gcs_checkpoint_dir)
    except DefaultCredentialsError:
        pytest.skip("Requires authentication with Google Cloud")


def test_hf_functionality(tmp_path, hf_checkpoint_dir):
    pytest.importorskip("huggingface_hub")

    import os

    from huggingface_hub import constants

    if not (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.path.exists(os.path.expanduser(constants.HF_TOKEN_PATH))
    ):
        pytest.skip("Requires a Hugging Face token")

    _run_remote_functionality(tmp_path, hf_checkpoint_dir)


def test_glob_directory(tmp_path, monkeypatch):
    (tmp_path / "scripts" / "huggingface").mkdir(parents=True)
    (tmp_path / "README.md").touch()
    (tmp_path / "scripts" / "main.py").touch()
    (tmp_path / "scripts" / "huggingface" / "convert.py").touch()
    monkeypatch.chdir(tmp_path)

    assert set(glob("*.md")) == set(glob_directory("*.md"))
    assert set(glob("scripts/huggingface/**/*.py", recursive=True)) == set(
        glob_directory("scripts/huggingface/**/*.py")
    )


@pytest.mark.parametrize("existing", [False, True])
def test_hf_download_failure_preserves_destination(tmp_path, monkeypatch, existing):
    """A failed transfer must leave no partial destination or staging file."""
    destination = tmp_path / "shard.npy"
    if existing:
        destination.write_bytes(b"original")

    class FailingFileSystem:
        def download_bucket_files(self, bucket_id, files, **kwargs):
            from pathlib import Path

            _, target = files[0]
            Path(target).write_bytes(b"partial")
            raise OSError("interrupted")

    from types import SimpleNamespace

    monkeypatch.setattr(io._hf_bucket, "get_api", lambda: FailingFileSystem())
    monkeypatch.setattr(
        io._hf_bucket, "file_info", lambda url: SimpleNamespace(size=8, path="shard.npy")
    )
    with pytest.raises(OSError, match="interrupted"):
        io.download("hf://buckets/test/data/shard.npy", local_path=destination)
    assert list(tmp_path.iterdir()) == ([destination] if existing else [])
    if existing:
        assert destination.read_bytes() == b"original"


def test_hf_download_publishes_completed_file(tmp_path, monkeypatch):
    """The final path must remain unchanged until the transfer finishes."""
    destination = tmp_path / "shard.npy"
    destination.write_bytes(b"original")

    class FileSystem:
        def download_bucket_files(self, bucket_id, files, **kwargs):
            from pathlib import Path

            _, target = files[0]
            Path(target).write_bytes(b"complete")
            assert destination.read_bytes() == b"original"

    from types import SimpleNamespace

    monkeypatch.setattr(io._hf_bucket, "get_api", lambda: FileSystem())
    monkeypatch.setattr(
        io._hf_bucket, "file_info", lambda url: SimpleNamespace(size=8, path="shard.npy")
    )
    assert io.download("hf://buckets/test/data/shard.npy", local_path=destination) == destination
    assert destination.read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [destination]
