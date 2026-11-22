"""Local and remote file operations for local paths, HTTP(S), Hugging Face, GCS, and S3.

The public functions dispatch on the URL scheme; each backend lives in its own module:
:mod:`~lobotomy.io.http`, :mod:`~lobotomy.io.hf`, :mod:`~lobotomy.io.gcs`, and
:mod:`~lobotomy.io.s3`. Path handling lives in :mod:`~lobotomy.io.paths` and the retry
policy in :mod:`~lobotomy.io.retry`.
"""

from . import (
    _hf_bucket,  # noqa: F401 - callers reach bucket internals as ``lobotomy.io._hf_bucket``
    gcs,
    hf,
    http,
    s3,
)
from .aliases import PathOrStr
from .api import (
    clear_directory,
    copy_dir,
    copy_file,
    deterministic_glob_directory,
    dir_is_empty,
    download,
    file_exists,
    get_bytes_range,
    get_file_size,
    glob_directory,
    init_client,
    list_directory,
    remove_file,
    resource_path,
    upload,
)
from .paths import get_parent, is_url, join_path, normalize_path
from .s3 import add_cached_path_clients

__all__ = [
    "PathOrStr",
    "add_cached_path_clients",
    "clear_directory",
    "copy_dir",
    "copy_file",
    "deterministic_glob_directory",
    "dir_is_empty",
    "download",
    "file_exists",
    "gcs",
    "get_bytes_range",
    "get_file_size",
    "get_parent",
    "glob_directory",
    "hf",
    "http",
    "init_client",
    "is_url",
    "join_path",
    "list_directory",
    "normalize_path",
    "remove_file",
    "resource_path",
    "s3",
    "upload",
]
