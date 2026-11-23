"""Every config field annotation has to resolve at runtime.

``Config.from_dict`` calls ``get_type_hints`` while decoding, so a field annotation that
names something imported only under ``TYPE_CHECKING`` raises ``NameError`` the first time
that config is built from a dict. Import every workspace package, then check each
``Config`` subclass that is reachable from them.
"""

import importlib
import tomllib
from pathlib import Path
from typing import get_type_hints

from lobotomy.config import Config

ROOT = Path(__file__).resolve().parents[1]


def workspace_packages() -> set[str]:
    workspace = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"]["workspace"]
    return {
        tomllib.loads(path.read_text())["project"]["name"]
        for pattern in workspace["members"]
        for path in ROOT.glob(f"{pattern}/pyproject.toml")
    }


def config_classes() -> list[type]:
    found = []
    pending = [Config]
    while pending:
        config_class = pending.pop()
        found.append(config_class)
        pending.extend(config_class.__subclasses__())
    return found


def test_config_field_annotations_resolve():
    for name in sorted(workspace_packages()):
        importlib.import_module(f"lobotomy.{name}")

    unresolved = {}
    for config_class in config_classes():
        try:
            get_type_hints(config_class)
        except NameError as error:
            name = f"{config_class.__module__}.{config_class.__qualname__}"
            unresolved[name] = str(error)

    assert not unresolved, (
        "Annotations are resolved at runtime, so the names they mention must be imported "
        f"at runtime rather than under TYPE_CHECKING: {unresolved}"
    )
