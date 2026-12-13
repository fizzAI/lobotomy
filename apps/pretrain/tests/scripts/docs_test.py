"""Keep the training guides' resolvable CLI values in sync with the code.

The guides are the only description of the recipe choices a reader can copy, so a
renamed data mix or model shape there sends them to an error message. Parsing the
documented values out of the guides makes that drift a test failure.
"""

import re
from pathlib import Path

import pytest

from lobotomy.data.train_mixes import DATA_MIXES
from lobotomy.pretrain.models import MODEL_SHAPES

DOCS = Path(__file__).resolve().parents[4] / "docs"
GUIDES = ("pretraining.md", "model-features.md")


def documented(option: str) -> set[str]:
    text = "\n".join((DOCS / name).read_text() for name in GUIDES)
    return set(re.findall(rf"--{re.escape(option)}=([\w.\-]+)", text))


@pytest.mark.parametrize("mix", sorted(documented("recipe.data.mix")))
def test_documented_data_mix_resolves(mix: str):
    assert mix in DATA_MIXES


@pytest.mark.parametrize("shape", sorted(documented("recipe.model_shape")))
def test_documented_model_shape_resolves(shape: str):
    assert shape in MODEL_SHAPES


def test_guides_document_at_least_one_mix_and_shape():
    assert documented("recipe.data.mix")
    assert documented("recipe.model_shape")
