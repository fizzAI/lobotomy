"""Legacy ``olmo_core`` model configuration: deprecated, but still explicitly migratable.

The fixture is the ``model`` subtree of an upstream ``olmo_core`` checkpoint config, kept
so the deprecation contract is tested without reaching the network or importing
``olmo_core``. See "Import path changes" in docs/migrations.md.
"""

import json
from pathlib import Path

import pytest

from lobotomy.cli.scripts.migrate_core_checkpoint import migrate_config
from lobotomy.modeling.nn.transformer.config import TransformerBlockConfig, TransformerConfig

FIXTURE = Path(__file__).parent / "fixtures" / "olmo3_7b_model_config.json"


def legacy_model_config() -> dict:
    return json.loads(FIXTURE.read_text())


def migrate_class_paths(model: dict) -> dict:
    """Rewrite the deprecated namespace, which is the migration the warning asks for."""
    return json.loads(json.dumps(model).replace("olmo_core.nn.", "lobotomy.modeling.nn."))


def test_legacy_olmo_core_config_warns_and_keeps_its_class_paths():
    with pytest.warns(DeprecationWarning, match="olmo_core"):
        migrated = migrate_config({"model": legacy_model_config()})

    model = migrated["model"]
    # Field renames still apply, so the rest of the config reads like a current one.
    assert "sequence_mixer" in model["block"]
    assert "attention" not in model["block"]
    assert model["block"]["name"] == "reordered_norm"
    # The class namespace is not rewritten, so loading still needs an explicit migration.
    assert model["_CLASS_"] == "olmo_core.nn.transformer.config.TransformerConfig"
    assert model["block"]["sequence_mixer"]["_CLASS_"].startswith("olmo_core.")


def test_explicitly_migrated_legacy_config_loads():
    with pytest.warns(DeprecationWarning, match="olmo_core"):
        migrated = migrate_config({"model": legacy_model_config()})

    config = TransformerConfig.from_dict(migrate_class_paths(migrated["model"]))

    assert config.d_model == 4096
    assert config.n_layers == 32
    assert config.vocab_size == 100352
    assert isinstance(config.block, TransformerBlockConfig)
    assert config.block.name == "reordered_norm"

    # Round-trip through as_config_dict / from_dict should be lossless.
    roundtripped = TransformerConfig.from_dict(config.as_config_dict())
    assert roundtripped.as_config_dict() == config.as_config_dict()
