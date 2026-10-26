import json

from cached_path import cached_path

from lobotomy.modeling.nn.transformer.config import TransformerBlockConfig, TransformerConfig
from lobotomy.cli.scripts.migrate_core_checkpoint import migrate_config

# OLMO3_7B_CHECKPOINT = "https://olmo-checkpoints.org/ai2-llm/Olmo-3-1025-7B/stage1/step0"
OLMO3_7B_CHECKPOINT = "https://storage.googleapis.com/ai2-llm/checkpoints/OLMo25/step0"


def test_load_olmo3_7b_config():
    """Verify that explicitly migrated old single-block configs load correctly."""
    config_path = cached_path(f"{OLMO3_7B_CHECKPOINT}/config.json")
    with open(config_path) as f:
        config_dict = json.load(f)

    config = TransformerConfig.from_dict(migrate_config(config_dict)["model"])

    assert config.d_model == 4096
    assert config.n_layers == 32
    assert config.vocab_size == 100352
    assert isinstance(config.block, TransformerBlockConfig)
    assert config.block.name == "reordered_norm"

    # Round-trip through as_config_dict / from_dict should be lossless.
    roundtripped = TransformerConfig.from_dict(config.as_config_dict())
    assert roundtripped.as_config_dict() == config.as_config_dict()
