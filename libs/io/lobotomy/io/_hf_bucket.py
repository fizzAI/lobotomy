"""Shared Hugging Face bucket operations used by storage and data preparation."""

import hashlib
import logging
import os
import tempfile
import time
from contextlib import ExitStack
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple, TypeVar
from urllib.parse import quote

from filelock import FileLock

log = logging.getLogger(__name__)
T = TypeVar("T")
PREFIX = "hf://buckets/"


def parse_bucket_url(url: str) -> Tuple[str, str]:
    """Return the bucket ID and relative path, rejecting malformed bucket URLs."""
    if not url.startswith(PREFIX):
        raise ValueError(f"Expected an HF bucket URL, got {url!r}")
    parts = url[len(PREFIX) :].rstrip("/").split("/")
    if len(parts) < 2 or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid HF bucket URL: {url!r}")
    return "/".join(parts[:2]), "/".join(parts[2:])


@lru_cache(maxsize=1)
def get_api() -> Any:
    """Return the lazily initialized HF API client."""
    from huggingface_hub import HfApi

    return HfApi()


def call(operation: Callable[[], T]) -> T:
    """Retry transient HF failures and expose missing objects as FileNotFoundError."""
    import httpx

    for attempt in range(5):
        try:
            return operation()
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            if status == 404:
                raise FileNotFoundError(str(exc)) from exc
            if (
                not (
                    isinstance(exc, (httpx.TransportError, TimeoutError))
                    or status in (429, 500, 502, 503, 504)
                )
                or attempt == 4
            ):
                raise
            delay = min(5.0 * 2**attempt, 60.0)
            if response is not None:
                try:
                    delay = min(max(float(response.headers.get("retry-after", delay)), 0.0), 60.0)
                except (TypeError, ValueError):
                    pass
            log.warning("HF request failed; retrying in %.0fs: %s", delay, exc)
            time.sleep(delay)
    raise AssertionError("unreachable")


def file_info(url: str) -> Any:
    """Fetch fresh file metadata, raising FileNotFoundError when absent."""
    bucket_id, path = parse_bucket_url(url)
    entries = call(lambda: list(get_api().get_bucket_paths_info(bucket_id, [path])))
    if not entries:
        raise FileNotFoundError(url)
    return entries[0]


def read_range(url: str, start: int, length: int) -> bytes:
    """Read an exact byte range without filesystem metadata caches or read-ahead."""
    from huggingface_hub.constants import HF_HUB_DOWNLOAD_TIMEOUT
    from huggingface_hub.utils import build_hf_headers, get_session

    from lobotomy.io.exceptions import OLMoInvalidRangeRequestError

    if start < 0 or length < 0:
        raise ValueError("Byte offsets and lengths must be nonnegative")
    if length == 0:
        return b""
    bucket_id, path = parse_bucket_url(url)
    api = get_api()
    headers = build_hf_headers(token=api.token)
    headers["Range"] = f"bytes={start}-{start + length - 1}"

    def read():
        response = get_session().get(
            f"{api.endpoint}/buckets/{bucket_id}/resolve/{quote(path, safe='')}",
            headers=headers,
            timeout=HF_HUB_DOWNLOAD_TIMEOUT,
            follow_redirects=True,
        )
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != length:
            raise OLMoInvalidRangeRequestError(f"Invalid byte range response for {url!r}")
        return response.content

    return call(read)


@lru_cache(maxsize=128)
def ensure_bucket(bucket_id: str) -> None:
    """Create a bucket if it does not already exist."""
    call(lambda: get_api().create_bucket(bucket_id=bucket_id, exist_ok=True))


def upload_files(dest: str, files: List[Tuple[Path, str]]) -> None:
    """Upload files relative to a bucket URL; a batch is not transactional."""
    bucket_id, prefix = parse_bucket_url(dest)
    if not files:
        return
    additions = []
    for source, relative in files:
        if relative.startswith("/") or any(part in ("", ".", "..") for part in relative.split("/")):
            raise ValueError(f"Invalid relative bucket path: {relative!r}")
        additions.append((source, f"{prefix}/{relative}" if prefix else relative))
    ensure_bucket(bucket_id)
    call(lambda: get_api().batch_bucket_files(bucket_id, add=additions))


def list_entries(url: str, recurse: bool) -> List[Tuple[str, bool]]:
    """List files and virtual directories with fresh metadata and exact prefix boundaries."""
    bucket_id, prefix = parse_bucket_url(url)
    entries = call(
        lambda: list(
            get_api().list_bucket_tree(bucket_id, prefix=prefix or None, recursive=recurse)
        )
    )
    result = {}
    for entry in entries:
        if prefix and not entry.path.startswith(prefix + "/"):
            continue
        result[entry.path] = entry.type == "directory"
        # Recursive bucket listings can omit virtual parent directories.
        parent = entry.path.rsplit("/", 1)[0] if "/" in entry.path else ""
        while parent and parent != prefix:
            result[parent] = True
            parent = parent.rsplit("/", 1)[0] if "/" in parent else ""
    return [(f"{PREFIX}{bucket_id}/{path}", is_dir) for path, is_dir in sorted(result.items())]


def remove_file(url: str) -> None:
    """Delete an existing bucket file."""
    file_info(url)
    bucket_id, path = parse_bucket_url(url)
    call(lambda: get_api().batch_bucket_files(bucket_id, delete=[path]))


def clear_directory(url: str) -> None:
    """Delete files beneath an exact directory prefix; callers enforce root protection."""
    bucket_id, _ = parse_bucket_url(url)
    files = [parse_bucket_url(path)[1] for path, is_dir in list_entries(url, True) if not is_dir]
    if files:
        call(lambda: get_api().batch_bucket_files(bucket_id, delete=files))


def download(url: str, local_path: Optional[Path] = None) -> Path:
    """Download atomically, caching unspecified destinations by URL and content hash."""
    from huggingface_hub.constants import HF_HUB_CACHE

    bucket_id, _ = parse_bucket_url(url)
    info = file_info(url)
    if local_path is None:
        # Include endpoint and URL to isolate different hubs and bucket names.
        key = hashlib.sha256(f"{get_api().endpoint}:{url}:{info.xet_hash}".encode()).hexdigest()
        local_path = Path(HF_HUB_CACHE) / "olmo-core-buckets" / key
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(local_path) + ".lock"):
            if local_path.is_file() and local_path.stat().st_size == info.size:
                return local_path
            _download_file(bucket_id, info, local_path)
    else:
        _download_file(bucket_id, info, local_path)
    return local_path


def download_files(files: list[tuple[str, Path]], batch_size: int = 256) -> None:
    """Download explicit bucket URL/destination pairs in sequential atomic batches.

    Fetch metadata once per batch and pass file objects to the HF batch downloader,
    which shares an authentication refresh route across files. Sorted destination
    locks let ranks and independent jobs reuse a shared download directory.

    :param files: Bucket URLs and final local destinations; completed files are skipped.
    :param batch_size: Maximum files per metadata and download batch.
    """
    if batch_size < 1:
        raise ValueError("'batch_size' must be positive")
    destinations: dict[Path, str] = {}
    buckets: dict[str, list[tuple[str, Path]]] = {}
    for url, destination in files:
        bucket_id, relative = parse_bucket_url(url)
        path = Path(destination).absolute()
        if path in destinations and destinations[path] != url:
            raise ValueError(f"Different sources map to the same local path: {path}")
        destinations[path] = url
        buckets.setdefault(bucket_id, []).append((relative, path))
    for bucket_id, pairs in buckets.items():
        # Stable global lock order avoids deadlocks when jobs request overlapping sets.
        pairs = sorted(set(pairs), key=lambda pair: str(pair[1]))
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            with ExitStack() as locks:
                pending: list[tuple[str, Path]] = []
                for relative, path in batch:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    locks.enter_context(FileLock(str(path) + ".lock"))
                    if path.is_dir():
                        raise IsADirectoryError(path)
                    if not path.is_file():
                        pending.append((relative, path))
                if not pending:
                    continue
                requested = sorted({relative for relative, _ in pending})
                infos = _file_infos(bucket_id, requested)
                missing = set(requested) - infos.keys()
                if missing:
                    raise FileNotFoundError(f"Missing files in {bucket_id}: {sorted(missing)}")
                staged: list[tuple[Any, Path, Path]] = []
                try:
                    for relative, path in pending:
                        fd, temp_name = tempfile.mkstemp(
                            dir=path.parent, prefix=f".{path.name}.", suffix=".part"
                        )
                        os.close(fd)
                        staged.append((infos[relative], Path(temp_name), path))
                    transfers = [(info, str(temporary)) for info, temporary, _ in staged]
                    call(
                        partial(
                            get_api().download_bucket_files,
                            bucket_id,
                            transfers,
                            raise_on_missing_files=True,
                        )
                    )
                    # Validate the whole batch before publishing any final destinations.
                    for info, temporary, _ in staged:
                        if temporary.stat().st_size != info.size:
                            raise OSError(f"Incomplete HF bucket download: {info.path}")
                    for _, temporary, path in staged:
                        os.replace(temporary, path)
                finally:
                    for _, temporary, _ in staged:
                        temporary.unlink(missing_ok=True)
                log.info("Downloaded %d bucket files from %s", len(pending), bucket_id)


def _file_infos(bucket_id: str, paths: list[str]) -> dict[str, Any]:
    entries = call(lambda: list(get_api().get_bucket_paths_info(bucket_id, paths)))
    return {info.path: info for info in entries}


def _download_file(bucket_id: str, info: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    os.close(fd)
    try:
        call(
            lambda: get_api().download_bucket_files(
                bucket_id, [(info, temporary)], raise_on_missing_files=True
            )
        )
        if Path(temporary).stat().st_size != info.size:
            raise OSError(f"Incomplete HF bucket download: {info.path}")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
