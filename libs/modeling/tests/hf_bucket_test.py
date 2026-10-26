"""Offline checks for Hugging Face bucket storage semantics."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from lobotomy.modeling import _hf_bucket as bucket
from lobotomy.modeling import io

URL = "hf://buckets/test/data/train/shard.npy"


@pytest.fixture
def api(monkeypatch):
    client = Mock(endpoint="https://huggingface.co")
    monkeypatch.setattr(bucket, "get_api", lambda: client)
    bucket.ensure_bucket.cache_clear()
    yield client
    bucket.ensure_bucket.cache_clear()


@pytest.mark.parametrize(
    "url",
    [
        "hf://buckets/a",
        "hf://buckets//b",
        "hf://buckets/a/b/../c",
        "hf://buckets/a/b//c",
        "s3://a/b",
    ],
)
def test_invalid_bucket_urls(url):
    with pytest.raises(ValueError):
        bucket.parse_bucket_url(url)


def test_bucket_url():
    assert bucket.parse_bucket_url(URL) == ("test/data", "train/shard.npy")
    assert bucket.parse_bucket_url("hf://buckets/test/data/") == ("test/data", "")


def test_size_bypass_fetches_fresh_metadata(api, monkeypatch, tmp_path):
    monkeypatch.setenv("OLMO_CORE_FS_CACHE_DIR", str(tmp_path))
    api.get_bucket_paths_info.side_effect = [[SimpleNamespace(size=3)], [SimpleNamespace(size=5)]]
    assert io.get_file_size(URL) == 3
    assert io.get_file_size(URL) == 3
    assert io.get_file_size(URL, use_cache=False) == 5
    assert api.get_bucket_paths_info.call_count == 2


def test_cached_download_tracks_content_hash(api, monkeypatch, tmp_path):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    current = SimpleNamespace(path="train/shard.npy", size=3, xet_hash="first")
    api.get_bucket_paths_info.side_effect = lambda *args: [current]

    def transfer(bucket_id, files, **kwargs):
        assert kwargs["raise_on_missing_files"]
        info, target = files[0]
        assert info is current
        Path(target).write_bytes(b"abc")

    api.download_bucket_files.side_effect = transfer
    first = io.download(URL)
    assert io.download(URL) == first
    assert api.download_bucket_files.call_count == 1
    current.xet_hash = "second"
    second = io.download(URL)
    assert second != first
    assert second.read_bytes() == first.read_bytes() == b"abc"
    assert api.download_bucket_files.call_count == 2
    assert not list(tmp_path.rglob("*.part"))


def test_missing_file_and_authentication_errors(api):
    api.get_bucket_paths_info.return_value = []
    assert not io.file_exists(URL)
    with pytest.raises(FileNotFoundError):
        io.download(URL)
    request = httpx.Request("GET", "https://huggingface.co")
    api.get_bucket_paths_info.side_effect = httpx.HTTPStatusError(
        "forbidden", request=request, response=httpx.Response(403, request=request)
    )
    with pytest.raises(httpx.HTTPStatusError):
        io.file_exists(URL)


def test_retry_rate_limit(monkeypatch):
    request = httpx.Request("GET", "https://huggingface.co")
    failure = httpx.HTTPStatusError(
        "rate limited",
        request=request,
        response=httpx.Response(429, headers={"Retry-After": "2"}, request=request),
    )
    operation = Mock(side_effect=[failure, "success"])
    sleep = Mock()
    monkeypatch.setattr(bucket.time, "sleep", sleep)
    assert bucket.call(operation) == "success"
    sleep.assert_called_once_with(2)


def test_directory_deletion_respects_prefix_boundary(api):
    api.list_bucket_tree.return_value = [
        SimpleNamespace(path="train/run/shard.npy", type="file"),
        SimpleNamespace(path="train/run-other/shard.npy", type="file"),
    ]
    io.clear_directory("hf://buckets/test/data/train/run")
    api.batch_bucket_files.assert_called_once_with("test/data", delete=["train/run/shard.npy"])
    with pytest.raises(ValueError):
        io.clear_directory("hf://buckets/test/data/train")


def test_upload_preserves_overwrite_policy(api, tmp_path):
    source = tmp_path / "shard.npy"
    source.write_bytes(b"abc")
    api.get_bucket_paths_info.return_value = [SimpleNamespace(size=3)]
    with pytest.raises(FileExistsError):
        io.upload(source, URL)
    api.batch_bucket_files.assert_not_called()
    io.upload(source, URL, save_overwrite=True)
    api.batch_bucket_files.assert_called_once_with("test/data", add=[(source, "train/shard.npy")])


def test_range_read_uses_exact_authenticated_request(api, monkeypatch):
    from huggingface_hub import utils

    api.token = "test-token"
    request = httpx.Request("GET", "https://huggingface.co")
    session = Mock()
    session.get.return_value = httpx.Response(206, content=b"abc", request=request)
    monkeypatch.setattr(utils, "get_session", lambda: session)
    assert io.get_bytes_range(URL, 10, 3) == b"abc"
    kwargs = session.get.call_args.kwargs
    assert kwargs["headers"]["Range"] == "bytes=10-12"
    assert kwargs["headers"]["authorization"] == "Bearer test-token"
    session.get.return_value = httpx.Response(200, content=b"whole file", request=request)
    from lobotomy.modeling.exceptions import OLMoInvalidRangeRequestError

    with pytest.raises(OLMoInvalidRangeRequestError):
        io.get_bytes_range(URL, 10, 3)


def test_bucket_checkpoint_config_uses_shared_downloader(api, tmp_path):
    import json

    pytest.importorskip("transformers")
    from lobotomy.modeling.nn.hf.convert_checkpoint import load_config

    config = {"model": {"d_model": 16}}
    content = json.dumps(config).encode()
    info = SimpleNamespace(path="run/config.json", size=len(content), xet_hash="config")
    api.get_bucket_paths_info.return_value = [info]

    def transfer(bucket_id, files, **kwargs):
        Path(files[0][1]).write_bytes(content)

    from unittest.mock import patch

    api.download_bucket_files.side_effect = transfer
    with patch("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path)):
        assert load_config("hf://buckets/test/data/run") == config
    api.download_bucket_files.assert_called_once()


def test_listing_synthesizes_parent_directories(api):
    api.list_bucket_tree.return_value = [
        SimpleNamespace(path="train/run/nested/shard.npy", type="file"),
        SimpleNamespace(path="train/run-other/shard.npy", type="file"),
    ]
    root = "hf://buckets/test/data/train/run"
    assert list(io.list_directory(root, recurse=True, include_dirs=False)) == [
        root + "/nested/shard.npy"
    ]
    assert list(io.list_directory(root, recurse=True, include_files=False, include_dirs=True)) == [
        root + "/nested"
    ]


def test_batch_downloads_reuse_metadata_and_skip_existing(api, tmp_path):
    pairs = [
        (f"hf://buckets/test/data/train/{index}.npy", tmp_path / f"{index}.npy")
        for index in range(8)
    ]
    pairs[0][1].write_bytes(b"already here")
    api.get_bucket_paths_info.side_effect = lambda bucket_id, paths: [
        SimpleNamespace(path=path, size=3, xet_hash=path) for path in paths
    ]

    def transfer(bucket_id, files, **kwargs):
        assert kwargs["raise_on_missing_files"]
        assert all(not isinstance(info, str) for info, _ in files)
        for info, target in files:
            Path(target).write_bytes(b"abc")

    api.download_bucket_files.side_effect = transfer
    bucket.download_files(pairs + [pairs[-1]], batch_size=3)
    assert api.get_bucket_paths_info.call_count == 3
    assert api.download_bucket_files.call_count == 3
    assert sum(len(call.args[1]) for call in api.download_bucket_files.call_args_list) == 7
    assert pairs[0][1].read_bytes() == b"already here"
    assert all(path.read_bytes() == b"abc" for _, path in pairs[1:])
    bucket.download_files(pairs, batch_size=3)
    assert api.download_bucket_files.call_count == 3
    assert api.get_bucket_paths_info.call_count == 3
    assert not list(tmp_path.rglob("*.part"))


def test_batch_download_failure_publishes_no_partial_files(api, tmp_path):
    pairs = [
        (f"hf://buckets/test/data/{index}.npy", tmp_path / f"{index}.npy") for index in range(2)
    ]
    api.get_bucket_paths_info.return_value = [
        SimpleNamespace(path=f"{index}.npy", size=3) for index in range(2)
    ]

    def incomplete(bucket_id, files, **kwargs):
        Path(files[0][1]).write_bytes(b"abc")
        Path(files[1][1]).write_bytes(b"a")

    api.download_bucket_files.side_effect = incomplete
    with pytest.raises(OSError, match="Incomplete"):
        bucket.download_files(pairs)
    assert all(not path.exists() for _, path in pairs)
    assert not list(tmp_path.rglob("*.part"))
    api.download_bucket_files.side_effect = lambda bucket_id, files, **kwargs: [
        Path(target).write_bytes(b"abc") for _, target in files
    ]
    bucket.download_files(pairs)
    assert all(path.read_bytes() == b"abc" for _, path in pairs)


def test_batch_missing_file_fails_before_transfer(api, tmp_path):
    api.get_bucket_paths_info.return_value = []
    with pytest.raises(FileNotFoundError, match="Missing files"):
        bucket.download_files([(URL, tmp_path / "missing.npy")])
    api.download_bucket_files.assert_not_called()
    assert not list(tmp_path.rglob("*.part"))


def test_overlapping_batch_downloads_share_destination_locks(api, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    pairs = [
        (f"hf://buckets/test/data/{index}.npy", tmp_path / f"{index}.npy") for index in range(6)
    ]
    api.get_bucket_paths_info.side_effect = lambda bucket_id, paths: [
        SimpleNamespace(path=path, size=3) for path in paths
    ]
    started, release, second_started = Event(), Event(), Event()
    transferred = []

    def transfer(bucket_id, files, **kwargs):
        if not started.is_set():
            started.set()
            assert release.wait(timeout=10)
        for info, target in files:
            transferred.append(info.path)
            Path(target).write_bytes(b"abc")

    def overlapping():
        second_started.set()
        bucket.download_files(list(reversed(pairs[2:])))

    api.download_bucket_files.side_effect = transfer
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(bucket.download_files, pairs[:4])
        try:
            assert started.wait(timeout=10)
            second = executor.submit(overlapping)
            assert second_started.wait(timeout=10)
        finally:
            release.set()
        first.result(timeout=10)
        second.result(timeout=10)
    assert sorted(transferred) == [f"{index}.npy" for index in range(6)]
    assert all(path.read_bytes() == b"abc" for _, path in pairs)


def test_batch_rate_limit_retries_without_single_file_requests(api, monkeypatch, tmp_path):
    request = httpx.Request("GET", "https://huggingface.co")
    error = httpx.HTTPStatusError(
        "rate limited",
        request=request,
        response=httpx.Response(429, headers={"Retry-After": "1"}, request=request),
    )
    info = SimpleNamespace(path="train/shard.npy", size=3)
    api.get_bucket_paths_info.side_effect = [error, [info]]
    monkeypatch.setattr(bucket.time, "sleep", Mock())
    api.download_bucket_files.side_effect = lambda bucket_id, files, **kwargs: Path(
        files[0][1]
    ).write_bytes(b"abc")
    path = tmp_path / "shard.npy"
    bucket.download_files([(URL, path)])
    assert path.read_bytes() == b"abc"
    assert api.get_bucket_paths_info.call_count == 2
    assert api.download_bucket_files.call_count == 1
