"""Golden tests pinning every ``TransformerConfig`` preset factory.

Each preset (``olmo2_190M``, ``llama3_8B``, ...) must build exactly the config dict
captured in ``presets_goldens.json``. The goldens were generated from the original
hand-written preset implementations, so they pin the table-driven versions against
the values every existing call site relies on.

Regenerate the goldens only when a preset intentionally changes:

    uv run python libs/modeling/tests/nn/transformer/presets_test.py

Config construction only; no model weights are allocated, so this file is cheap.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

from lobotomy.modeling.nn.transformer.config import TransformerConfig

GOLDENS_PATH = Path(__file__).parent / "presets_goldens.json"

#: Vocab size used for every golden (presets must not depend on it beyond the field).
GOLDEN_VOCAB_SIZE = 128

#: Preset factories are the named model-size entry points on TransformerConfig.
#: The generic factories (llama_like, gemma3_like, ...qwen3_5_like) and utility
#: methods are not presets.
_PRESET_NAME = re.compile(r"^(?:olmo2|olmo3|llama2|llama3|gemma3|qwen3)_\d|^ngpt_\d|^smallmoe$|^small_hybrid_moe$|^olmoe_")


def preset_names() -> List[str]:
    """Every preset factory currently defined on TransformerConfig."""
    return sorted(
        name
        for name, value in vars(TransformerConfig).items()
        if isinstance(value, classmethod) and _PRESET_NAME.match(name) and not name.endswith("_like")
    )


def _normalize(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(config_dict))


def build_goldens() -> Dict[str, Any]:
    return {
        name: _normalize(getattr(TransformerConfig, name)(GOLDEN_VOCAB_SIZE).as_config_dict())
        for name in preset_names()
    }


GOLDENS: Dict[str, Any] = json.loads(GOLDENS_PATH.read_text()) if GOLDENS_PATH.exists() else {}


def test_goldens_cover_every_preset():
    # Fails when a preset is added or removed without regenerating the goldens.
    assert sorted(GOLDENS) == preset_names()


@pytest.mark.parametrize("name", sorted(GOLDENS))
def test_preset_matches_golden(name: str):
    config = getattr(TransformerConfig, name)(GOLDEN_VOCAB_SIZE)
    assert _normalize(config.as_config_dict()) == GOLDENS[name]


def test_caller_overrides_take_precedence():
    config = TransformerConfig.olmo2_190M(GOLDEN_VOCAB_SIZE, n_layers=3, n_heads=2)
    assert config.n_layers == 3
    block = config.resolved_block_configs[0]
    assert block.sequence_mixer is not None
    assert block.sequence_mixer.n_heads == 2


def test_caller_overrides_apply_to_delegating_presets():
    config = TransformerConfig.olmo3_190M(GOLDEN_VOCAB_SIZE, n_layers=5)
    assert config.n_layers == 5


def test_gemma_vocab_size_defaults():
    config = TransformerConfig.gemma3_1B()
    assert config.vocab_size == 262208


if __name__ == "__main__":
    GOLDENS_PATH.write_text(json.dumps(build_goldens(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(build_goldens())} preset goldens to {GOLDENS_PATH}")
