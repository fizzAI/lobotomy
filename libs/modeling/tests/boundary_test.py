"""The lower layers must not import the experiments package.

`experiments` depends on `modeling`, `train`, and `cli`. When those packages imported it
back, the layering in the README was false and a model type was recognised by
``isinstance`` checks scattered across five packages. Model capabilities are now
declared as ``supports_*`` class attributes, and checkpoint families are registered
from above, so an import in this direction is always a regression.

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


def test_registered_family_is_claimed_by_its_config_mapping():
    """The registry hands a checkpoint to exactly the family that claims it."""
    from lobotomy.modeling.checkpoint_family import (
        CheckpointFamily,
        family_for_config,
        register_checkpoint_family,
    )

    family = CheckpointFamily(
        name="TestFamily",
        matches=lambda mapping: "test_family_marker" in mapping,
        owns=lambda config: config == "test-family-config",
        load_config=lambda mapping: "test-family-config",
    )
    register_checkpoint_family(family)
    assert family_for_config({"test_family_marker": True}) is family
    assert family_for_config({"d_model": 64}) is None
    from lobotomy.modeling.checkpoint_family import family_for_object

    assert family_for_object("test-family-config") is family
    assert family_for_object(object()) is None
