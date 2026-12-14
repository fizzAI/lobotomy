"""The lower layers must not import the experiments package.

`experiments` depends on `modeling`, `train`, and `cli`. When those packages imported it
back, the layering described in the root README was false and a model type was
recognised by
``isinstance`` checks scattered across five packages. Model capabilities are now
declared as ``supports_*`` class attributes, so an import in this direction is always
a regression.

Docstrings and error messages may name the package: it is the import that inverts the
graph.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
IMPORT = re.compile(r"^\s*(?:from\s+lobotomy\.experiments\b|import\s+lobotomy\.experiments\b)")


def offenders(package: str) -> list[str]:
    root = ROOT / "libs" / package / "lobotomy" / package
    found = []
    for path in root.rglob("*.py"):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if IMPORT.match(line):
                found.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    return found


@pytest.mark.parametrize("package", ["modeling", "train"])
def test_no_upward_imports(package: str):
    assert not offenders(package)
