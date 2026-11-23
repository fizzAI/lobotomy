import email
import os
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

# Builds every wheel and sdist, rebuilds each sdist into a wheel, and installs all
# packages editable into a fresh venv: dozens of build subprocesses and their outputs.
pytestmark = [pytest.mark.cpu_intensive, pytest.mark.storage_intensive]

ROOT = Path(__file__).resolve().parents[1]


def members():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return {
        tomllib.loads(path.read_text())["project"]["name"]: path.parent
        for pattern in config["tool"]["uv"]["workspace"]["members"]
        for path in ROOT.glob(f"{pattern}/pyproject.toml")
    }


@pytest.fixture(scope="module")
def distributions(tmp_path_factory):
    destination = tmp_path_factory.mktemp("distributions")
    subprocess.run(
        [
            "uv",
            "build",
            "--all-packages",
            "--wheel",
            "--sdist",
            "--out-dir",
            str(destination),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return destination


def test_wheels_own_only_their_package_and_keep_dependencies(distributions):
    projects = members()
    owners = {}
    for name, directory in projects.items():
        config = tomllib.loads((directory / "pyproject.toml").read_text())
        wheel = next(distributions.glob(f"{name}-*.whl"))
        with zipfile.ZipFile(wheel) as archive:
            files = {path for path in archive.namelist() if path.startswith("lobotomy/")}
            assert files
            assert all(path.startswith(f"lobotomy/{name}/") for path in files)
            for path in files:
                assert path not in owners, (path, owners.get(path), name)
                owners[path] = name
            for source in (directory / "lobotomy").rglob("*.py"):
                assert source.relative_to(directory).as_posix() in files
            metadata_path = next(
                path for path in archive.namelist() if path.endswith(".dist-info/METADATA")
            )
            metadata = email.message_from_bytes(archive.read(metadata_path))
            requirements = {
                canonicalize_name(Requirement(value).name)
                for value in metadata.get_all("Requires-Dist", [])
            }
            internal = {
                canonicalize_name(Requirement(value).name)
                for value in config["project"]["dependencies"]
                if Requirement(value).name in projects
            }
            assert internal <= requirements
    assert "lobotomy/modeling/nn/_csrc/share_storage.cpp" in owners
    assert any(path.startswith("lobotomy/data/mixes/") and path.endswith(".txt") for path in owners)
    assert any(
        path.startswith("lobotomy/eval/tokenizers/") and path.endswith(".json") for path in owners
    )


def test_sdists_can_build_wheels_outside_the_workspace(distributions, tmp_path):
    for name in members():
        sdist = next(distributions.glob(f"{name}-*.tar.gz"))
        with tarfile.open(sdist) as archive:
            assert any(path.endswith("/pyproject.toml") for path in archive.getnames())
        destination = tmp_path / name
        subprocess.run(
            ["uv", "build", str(sdist), "--wheel", "--out-dir", str(destination)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        with (
            zipfile.ZipFile(next(distributions.glob(f"{name}-*.whl"))) as direct,
            zipfile.ZipFile(next(destination.glob("*.whl"))) as rebuilt,
        ):
            expected = {
                path: direct.read(path)
                for path in direct.namelist()
                if path.startswith("lobotomy/")
            }
            actual = {
                path: rebuilt.read(path)
                for path in rebuilt.namelist()
                if path.startswith("lobotomy/")
            }
            assert actual == expected


def test_editable_installs_have_no_bundled_copies(tmp_path):
    environment = tmp_path / "venv"
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(environment)],
        check=True,
        capture_output=True,
        text=True,
    )
    python = environment / "bin/python"
    projects = members()
    command = ["uv", "pip", "install", "--python", str(python), "--no-deps"]
    for directory in projects.values():
        command.extend(["--editable", str(directory)])
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    script = """
import importlib.metadata
import importlib.util
import sys
from pathlib import Path

for argument in sys.argv[1:]:
    name, directory = argument.split("=", 1)
    distribution = importlib.metadata.distribution(name)
    bundled = [str(path) for path in distribution.files if str(path).startswith("lobotomy/")]
    assert all(
        path.startswith(f"lobotomy/{name}/") and not path.endswith(".py") for path in bundled
    ), (name, bundled)
    spec = importlib.util.find_spec("lobotomy." + name)
    expected = Path(directory) / "lobotomy" / name / "__init__.py"
    assert Path(spec.origin).resolve() == expected.resolve(), (name, spec.origin)
"""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    subprocess.run(
        [
            str(python),
            "-c",
            script,
            *[f"{name}={directory}" for name, directory in projects.items()],
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
