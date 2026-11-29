"""The unified local and remote file API.

Every public function here dispatches on the URL scheme; the backends themselves live in
:mod:`~lobotomy.io.http`, :mod:`~lobotomy.io.hf`, :mod:`~lobotomy.io.gcs`, and
:mod:`~lobotomy.io.s3`.
"""

import logging
import os
import re
import shutil
from collections import deque
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from cached_path import cached_path
from rich.progress import track

from . import _hf_bucket, gcs, hf, http, s3
from .aliases import PathOrStr
from .fs_cache import maybe_cache
from .paths import is_url, join_path, normalize_path
from .retry import default_thread_count, format_bytes

__all__ = [
    "clear_directory",
    "copy_dir",
    "copy_file",
    "deterministic_glob_directory",
    "dir_is_empty",
    "download",
    "file_exists",
    "get_bytes_range",
    "get_file_size",
    "glob_directory",
    "init_client",
    "list_directory",
    "remove_file",
    "resource_path",
    "upload",
]

log = logging.getLogger(__name__)


def resource_path(folder: PathOrStr, fname: str, local_cache: PathOrStr | None = None) -> Path:
    """
    Returns an actual path for local or remote file, potentially downloading it if a copy doesn't
    exist locally yet.
    """
    folder = normalize_path(folder)
    url = f"{folder}/{fname}"
    local_path = Path(local_cache) / fname if local_cache is not None else None
    if local_path is not None and local_path.is_file():
        log.info("Found local cache of %s at %s", fname, local_path)
        return local_path
    return download(url, local_path=local_path)


def download(url: PathOrStr, local_path: PathOrStr | None = None) -> Path:
    """
    Download a remote file, returning a local path to it.

    HF bucket files are cached by their content hash unless ``local_path`` is given.
    Explicit destinations are written atomically. Other schemes use :func:`cached_path`.

    :param url: The path/URL to download.
    :param local_path: Where to save the file. Only used for HF bucket URLs.
    """
    url = normalize_path(url)
    if url.startswith(_hf_bucket.PREFIX):
        return _hf_bucket.download(url, Path(local_path) if local_path is not None else None)
    return Path(cached_path(url, quiet=True))


# ``use_cache`` is read by the maybe_cache condition above, not by the body.
@maybe_cache(condition=lambda path, use_cache=True: is_url(path) and use_cache)
def get_file_size(path: PathOrStr, use_cache: bool = True) -> int:  # noqa: ARG001
    """
    Get the size of a local or remote file in bytes.

    .. warning::
        Uses caching if the argument is URL if the filesystem cache is enabled
        (see :func:`lobotomy.io.fs_cache.maybe_cache`).

    :param path: Path/URL to the file.
    :param use_cache: Whether a URL result may be served from the filesystem cache. Pass ``False``
        to force a fresh lookup, for example right after overwriting a remote file, since the
        cache has no invalidation.
    """
    path = normalize_path(path)

    if is_url(path):
        from urllib.parse import urlparse

        parsed = urlparse(str(path))
        if parsed.scheme == "gs":
            return gcs.file_size(parsed.netloc, parsed.path.strip("/"))
        if parsed.scheme in ("s3", "r2", "weka"):
            return s3.file_size(parsed.scheme, parsed.netloc, parsed.path.strip("/"))
        if parsed.scheme in ("http", "https"):
            return http.file_size(str(path))
        if parsed.scheme == "hf":
            return hf.file_size(str(path))
        if parsed.scheme == "file":
            return get_file_size(str(path).replace("file://", "", 1))
        raise NotImplementedError(f"file size not implemented for '{parsed.scheme}' files")
    return Path(path).stat().st_size


def get_bytes_range(path: PathOrStr, bytes_start: int, num_bytes: int) -> bytes:
    """
    Get a range of bytes from a local or remote file.

    :param source: Path/URL to the file.
    :param bytes_start: Byte offset to start at.
    :param num_bytes: Number of bytes to get.
    """
    path = normalize_path(path)

    if is_url(path):
        from urllib.parse import urlparse

        parsed = urlparse(str(path))
        if parsed.scheme == "gs":
            return gcs.get_bytes_range(
                parsed.netloc, parsed.path.strip("/"), bytes_start, num_bytes
            )
        if parsed.scheme in ("s3", "r2", "weka"):
            return s3.get_bytes_range(
                parsed.scheme, parsed.netloc, parsed.path.strip("/"), bytes_start, num_bytes
            )
        if parsed.scheme in ("http", "https"):
            return http.get_bytes_range(str(path), bytes_start, num_bytes)
        if parsed.scheme == "hf":
            return hf.get_bytes_range(str(path), bytes_start, num_bytes)
        if parsed.scheme == "file":
            return get_bytes_range(str(path).replace("file://", "", 1), bytes_start, num_bytes)
        raise NotImplementedError(f"file size not implemented for '{parsed.scheme}' files")
    with Path(path).open("rb") as f:
        f.seek(bytes_start)
        return f.read(num_bytes)


def upload(source: PathOrStr, target: str, save_overwrite: bool = False, quiet: bool = False):
    """
    Upload source file to a target location on GCS or S3.

    :param source: Path to the file to upload.
    :param target: Target URL to upload to.
    :param save_overwrite: Overwrite any existing file.
    """
    from urllib.parse import urlparse

    source = Path(normalize_path(source))
    assert source.is_file()
    num_bytes = get_file_size(source)
    if not quiet:
        log.info("Uploading %s from '%s' to '%s'...", format_bytes(num_bytes), source, target)
    parsed = urlparse(target)

    if parsed.scheme == "gs":
        gcs.upload(source, parsed.netloc, parsed.path.strip("/"), save_overwrite=save_overwrite)
    elif parsed.scheme in ("s3", "r2", "weka"):
        s3.upload(
            source,
            parsed.scheme,
            parsed.netloc,
            parsed.path.strip("/"),
            save_overwrite=save_overwrite,
        )
    elif parsed.scheme == "hf":
        hf.upload(source, str(target), save_overwrite=save_overwrite)
    else:
        raise NotImplementedError(f"Upload not implemented for '{parsed.scheme}' scheme")

    if not quiet:
        log.info("Uploaded %s to '%s'", format_bytes(num_bytes), target)


def copy_file(
    source: PathOrStr, target: PathOrStr, save_overwrite: bool = False, quiet: bool = False
):
    """
    Copy a file from ``source`` to ``target``.

    :param source: The path/URL to the source file.
    :param target: The path/URL to the target location.
    :param save_overwrite: Overwrite any existing file.

    :raises FileNotFoundError: If the ``source`` file doesn't exist.
    :raises FileExistsError: If the ``target`` already exists and ``save_overwrite=False``.
    """
    source = normalize_path(source)
    target = normalize_path(target)
    local_source = download(source)
    if is_url(target):
        upload(local_source, target, save_overwrite=save_overwrite, quiet=quiet)
    else:
        target = Path(target)
        if file_exists(target):
            if not save_overwrite:
                raise FileExistsError(target)
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(exist_ok=True, parents=True)
        try:
            os.link(local_source, target, follow_symlinks=True)
        except OSError:
            # Can't hard link across devices, so copy instead.
            shutil.copyfile(local_source, target, follow_symlinks=True)


def copy_dir(
    source: PathOrStr,
    target: PathOrStr,
    save_overwrite: bool = False,
    num_threads: int | None = None,
    quiet: bool = False,
):
    """
    Copy a directory from ``source`` to ``target``.

    :param source: The path/URL to the source directory.
    :param target: The path/URL to the target location.
    :param save_overwrite: Overwrite any existing files.
    :param num_threads: The number of threads to use.

    :raises FileNotFoundError: If the ``source`` dir doesn't exist.
    :raises FileExistsError: If any source files already exist in the ``target`` and
        ``save_overwrite=False``.
    """
    source = normalize_path(source)
    target = normalize_path(target)

    if num_threads is None:
        num_threads = default_thread_count()

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        if not quiet:
            log.info("Collecting source files from '%s' to copy to '%s'...", source, target)

        futures = []
        for source_path in list_directory(source, recurse=True, include_dirs=False):
            assert source_path.startswith(source)
            relative_source_path = source_path.replace(source, "", 1).lstrip("/")
            target_path = join_path(target, relative_source_path)
            futures.append(
                executor.submit(
                    copy_file, source_path, target_path, save_overwrite=save_overwrite, quiet=True
                )
            )

        if not quiet:
            log.info("Collected %d source files to copy", len(futures))

        deque(
            track(
                (f.result() for f in as_completed(futures)),
                description="Copying source files...",
                disable=quiet,
                total=len(futures),
            ),
            maxlen=0,
        )


def dir_is_empty(directory: PathOrStr) -> bool:
    """
    Check if a local or remote directory is empty.
    This also returns true if the directory does not exist.

    :param directory: Path/URL to the directory.
    """
    try:
        next(list_directory(directory))
    except (StopIteration, FileNotFoundError):
        return True
    return False


def file_exists(path: PathOrStr) -> bool:
    """
    Check if a local or remote file exists.

    :param path: Path/URL to a file.
    """
    path = normalize_path(path)

    if is_url(path):
        from urllib.parse import urlparse

        parsed = urlparse(str(path))
        if parsed.scheme == "gs":
            try:
                gcs.file_size(parsed.netloc, parsed.path.strip("/"))
            except FileNotFoundError:
                return False
            else:
                return True
        elif parsed.scheme in ("s3", "r2", "weka"):
            try:
                s3.file_size(parsed.scheme, parsed.netloc, parsed.path.strip("/"))
            except FileNotFoundError:
                return False
            else:
                return True
        elif parsed.scheme in ("http", "https"):
            return http.file_exists(str(path))
        elif parsed.scheme == "hf":
            return hf.file_exists(str(path))
        else:
            raise NotImplementedError(f"file_exists not implemented for '{parsed.scheme}' files")
    else:
        return Path(path).exists()


def remove_file(path: PathOrStr):
    """
    Remove a local or remote file.

    :param path: The path or URL to the file.

    :raises FileNotFoundError: If the file doesn't exist.
    """
    path = normalize_path(path)

    if is_url(path):
        from urllib.parse import urlparse

        parsed = urlparse(str(path))
        if parsed.scheme == "gs":
            return gcs.remove_file(parsed.netloc, parsed.path.strip("/"))
        if parsed.scheme in ("s3", "r2", "weka"):
            return s3.remove_file(parsed.scheme, parsed.netloc, parsed.path.strip("/"))
        if parsed.scheme == "hf":
            return hf.remove_file(str(path))
        raise NotImplementedError(f"remove_file not implemented for '{parsed.scheme}' files")
    Path(path).unlink()
    return None


def clear_directory(directory: PathOrStr, force: bool = False):
    """
    Clear out the contents of a local or remote directory.

    .. warning::
        This function is potentially very destructive!

        By default, for safety, this raise a :class:`ValueError` if you attempt to clear a remote
        directory too close to the root of the bucket. Set ``force=True`` to override.

    :param directory: Path/URL to the directory.
    :param force: See note about safety.
    """
    directory = normalize_path(directory)

    if is_url(directory):
        from urllib.parse import urlparse

        parsed = urlparse(str(directory))
        if parsed.scheme in ("s3", "r2", "weka", "gs"):
            prefix = parsed.path.strip("/")
            # For safety (so people don't accidentally delete a whole bunch of important data),
            # ensure prefix is at least 2 folders deep.
            if not force and prefix.count("/") < 2:
                raise ValueError(
                    "For safety, clearing a remote directory this close to the root of a bucket is "
                    "not allowed by default. To override this behavior set ``force=True``."
                )
        elif parsed.scheme == "hf":
            # The path after 'hf://buckets/<namespace>/<bucket>' is the subpath. Ensure it is at
            # least 2 folders deep for safety.
            if str(directory).startswith(_hf_bucket.PREFIX):
                _, prefix = _hf_bucket.parse_bucket_url(str(directory))
            else:
                from huggingface_hub.utils import parse_hf_uri

                prefix = parse_hf_uri(str(directory)).path_in_repo
            if not force and len(prefix.split("/")) < 2:
                raise ValueError(
                    "For safety, clearing a remote directory this close to the root of a bucket is "
                    "not allowed by default. To override this behavior set ``force=True``."
                )

        if parsed.scheme == "gs":
            prefix = parsed.path.strip("/")
            return gcs.clear_directory(parsed.netloc, prefix)
        if parsed.scheme in ("s3", "r2", "weka"):
            prefix = parsed.path.strip("/")
            return s3.clear_directory(parsed.scheme, parsed.netloc, prefix)
        if parsed.scheme == "hf":
            return hf.clear_directory(str(directory))
        raise NotImplementedError(f"clear_directory not implemented for '{parsed.scheme}' folders")
    if Path(directory).is_dir():
        shutil.rmtree(directory, ignore_errors=True)
    return None


def list_directory(
    directory: PathOrStr,
    recurse: bool = False,
    include_files: bool = True,
    include_dirs: bool = True,
) -> Generator[str, None, None]:
    """
    List the contents of a local or remote directory.
    If ``recurse=False``, only the immediate children of the directory are returned, otherwise
    every sub-folder is recursed into.

    :param directory: Path/URL to the directory.
    :param recurse: Whether to recurse into sub-folders.
    :param include_files: Include regular files in the results.
    :param include_dirs: Include directories in the results.

    :returns: A generator over paths in the directory. If the ``directory`` is a URL, the results
        will be full URLs. If the ``directory`` is a local path, the results will be of the form
        ``join_path(directory, p)``.

    :raises FileNotFoundError: If the ``source`` file doesn't exist.
    """
    directory = normalize_path(directory)

    if not is_url(directory):
        for p in Path(directory).iterdir():
            if (p.is_file() and include_files) or (p.is_dir() and include_dirs):
                yield str(p)
            if recurse and p.is_dir():
                yield from list_directory(
                    p, recurse=True, include_files=include_files, include_dirs=include_dirs
                )
    else:
        from urllib.parse import urlparse

        parsed = urlparse(directory)
        if parsed.scheme == "gs":
            yield from gcs.list_directory(
                parsed.netloc,
                parsed.path.strip("/"),
                recurse=recurse,
                include_files=include_files,
                include_dirs=include_dirs,
            )
        elif parsed.scheme in ("s3", "r2", "weka"):
            yield from s3.list_directory(
                parsed.scheme,
                parsed.netloc,
                parsed.path.strip("/"),
                recurse=recurse,
                include_files=include_files,
                include_dirs=include_dirs,
            )
        elif parsed.scheme == "hf":
            yield from hf.list_directory(
                str(directory),
                recurse=recurse,
                include_files=include_files,
                include_dirs=include_dirs,
            )
        else:
            raise NotImplementedError(
                f"list_directory size not implemented for '{parsed.scheme}' URLs"
            )


def glob_directory(pattern: str) -> Generator[str, None, None]:
    """
    Similar to ``glob.glob()`` from the standard library, but works with remote directories as well.

    .. warning::
        Only a subset of glob patterns are supported. Specifically, ``*`` and ``**`` wildcards,
        which the follow the semantics defined here https://docs.python.org/3/library/pathlib.html#pattern-language.
    """
    # Pull out base directory from pattern by finding the first part before any wildcard.
    # Split by '/' and take path components until we hit one with a wildcard.
    parts = pattern.split("/")
    base_parts = []
    for part in parts:
        if "*" in part:
            break
        base_parts.append(part)
    base_dir = "/".join(base_parts) if base_parts else "."

    # Translate the glob pattern into a regex.
    # For example, "src/scripts/**/*.py" --> "^src/scripts/.*[^/]*\\.py$".
    pattern_regex = re.compile(
        "^"
        + re.escape(pattern).replace(r"\*\*/", ".*").replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
        + "$"
    )

    for path in list_directory(base_dir, recurse="**" in pattern):
        if pattern_regex.match(path):
            yield path


@maybe_cache(condition=is_url)
def deterministic_glob_directory(pattern: str) -> list[str]:
    """
    Like :func:`glob_directory` but returns a sorted list for deterministic ordering.

    .. warning::
        Uses caching if the argument is URL if the filesystem cache is enabled
        (see :func:`lobotomy.io.fs_cache.maybe_cache`).
    """
    return sorted(glob_directory(pattern))


def init_client(remote_path: str):
    """
    Initialize the right client for the given remote resource. This is helpful to avoid threading
    issues with boto3.
    """
    if remote_path.startswith("s3://"):
        s3.get_client("s3")
    elif remote_path.startswith("r2://"):
        s3.get_client("r2")
    elif remote_path.startswith("weka://"):
        s3.get_client("weka")
    elif remote_path.startswith(_hf_bucket.PREFIX):
        _hf_bucket.get_api()
    elif remote_path.startswith("hf://"):
        hf.get_file_system()
