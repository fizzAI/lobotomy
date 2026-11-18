"""Path and URL normalization shared by every backend."""

import re
from pathlib import Path

from .aliases import PathOrStr

__all__ = ["get_parent", "is_url", "join_path", "normalize_path"]


def normalize_path(path: PathOrStr) -> str:
    """
    Normalize a path/URL.

    :param path: The path/URL to normalize.
    """
    return str(path).rstrip("/").replace("file://", "")


def join_path(path: PathOrStr, *paths: PathOrStr) -> PathOrStr:
    """
    Join two or more paths.

    :returns: The joined result.
    """
    if not paths:
        return path
    for p in paths:
        if is_url(path):
            path = f"{normalize_path(path)}/{normalize_path(p)}"
        else:
            path = Path(path) / p
    return path


def get_parent(path: PathOrStr) -> PathOrStr:
    """
    Get the parent directory of a path.

    :param path: The path/URL to get the parent of.
    """
    if is_url(path):
        path = str(normalize_path(path))
        if path.count("/") > 2:
            return "/".join(path.split("/")[:-1])
        else:
            return path
    else:
        return Path(normalize_path(path)).parent


def is_url(path: PathOrStr) -> bool:
    """
    Check if a path is a URL.

    :param path: Path-like object to check.
    """
    path = normalize_path(path)
    return re.match(r"[a-z0-9]+://.*", str(path)) is not None
