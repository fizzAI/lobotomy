"""Hugging Face Hub files, including the bucket (``hf://buckets/...``) layout."""

from collections.abc import Generator
from pathlib import Path

from . import _hf_bucket

__all__ = [
    "clear_directory",
    "file_exists",
    "file_size",
    "get_bytes_range",
    "get_file_system",
    "list_directory",
    "remove_file",
    "upload",
]


def get_file_system():
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def file_size(url: str) -> int:
    if url.startswith(_hf_bucket.PREFIX):
        return _hf_bucket.file_info(url).size
    info = _hf_bucket.call(lambda: get_file_system().info(url, refresh=True))
    if info["type"] != "file":
        raise FileNotFoundError(url)
    return info["size"]


def get_bytes_range(url: str, bytes_start: int, num_bytes: int) -> bytes:
    if url.startswith(_hf_bucket.PREFIX):
        return _hf_bucket.read_range(url, bytes_start, num_bytes)

    def read():
        # Disable read-ahead: checkpoints and token shards already request their own ranges.
        with get_file_system().open(url, "rb", cache_type="none") as f:
            f.seek(bytes_start)
            return f.read(num_bytes)

    return _hf_bucket.call(read)


def file_exists(url: str) -> bool:
    if url.startswith(_hf_bucket.PREFIX):
        try:
            _hf_bucket.file_info(url)
            return True
        except FileNotFoundError:
            return False
    return _hf_bucket.call(lambda: get_file_system().exists(url, refresh=True))


def upload(source: Path, url: str, save_overwrite: bool = False):
    if not save_overwrite and file_exists(url):
        raise FileExistsError(url)
    if url.startswith(_hf_bucket.PREFIX):
        bucket_id, path = _hf_bucket.parse_bucket_url(url)
        _hf_bucket.upload_files(f"{_hf_bucket.PREFIX}{bucket_id}", [(source, path)])
    else:
        _hf_bucket.call(lambda: get_file_system().put(str(source), url))


def remove_file(url: str):
    if url.startswith(_hf_bucket.PREFIX):
        _hf_bucket.remove_file(url)
    else:
        _hf_bucket.call(lambda: get_file_system().rm(url))


def clear_directory(url: str):
    if url.startswith(_hf_bucket.PREFIX):
        _hf_bucket.clear_directory(url)
    else:
        _hf_bucket.call(lambda: get_file_system().rm(url, recursive=True))


def list_directory(
    url: str, recurse: bool, include_files: bool, include_dirs: bool
) -> Generator[str, None, None]:
    if url.startswith(_hf_bucket.PREFIX):
        entries = _hf_bucket.list_entries(url, recurse)
    else:
        fs = get_file_system()
        infos = _hf_bucket.call(
            lambda: (
                fs.find(url, withdirs=True, detail=True)
                if recurse
                else {entry["name"]: entry for entry in fs.ls(url, refresh=True, detail=True)}
            )
        )
        entries = [(f"hf://{path}", info["type"] == "directory") for path, info in infos.items()]
    for path, is_dir in entries:
        if path != url and ((is_dir and include_dirs) or (not is_dir and include_files)):
            yield path
