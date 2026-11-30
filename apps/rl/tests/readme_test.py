"""Keep the guide's resolvable CLI values in sync with the code."""

import re
from pathlib import Path

import pytest

from lobotomy.rl.envs import EnvConfig
from lobotomy.rl.models import MODEL_SHAPES

README = Path(__file__).resolve().parents[1] / "lobotomy" / "rl" / "README.md"


def documented(option: str) -> set[str]:
    return set(re.findall(rf"--{re.escape(option)}=([\w.\-]+)", README.read_text()))


@pytest.mark.parametrize("name", sorted(documented("env.type")))
def test_documented_env_resolves(name: str):
    EnvConfig.get_registered_class(name)


@pytest.mark.parametrize("shape", sorted(documented("recipe.model_shape")))
def test_documented_model_shape_resolves(shape: str):
    assert shape in MODEL_SHAPES


def test_readme_documents_envs_and_shapes():
    assert documented("env.type")
    assert documented("recipe.model_shape")
