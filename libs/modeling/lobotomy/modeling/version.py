from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    VERSION = _dist_version("modeling")
except PackageNotFoundError:
    VERSION = "0.1.0"

VERSION_SHORT = ".".join(VERSION.split(".")[:2])
