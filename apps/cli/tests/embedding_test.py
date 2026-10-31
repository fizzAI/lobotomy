from lobotomy.cli.embedding import checkpoint_config
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.tokenizer import TokenizerConfig


def test_legacy_checkpoint_config_restores_model_and_tokenizer():
    model = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    tokenizer = TokenizerConfig.bytes()

    def legacy(value):
        if isinstance(value, dict):
            return {key: legacy(item) for key, item in value.items()}
        if isinstance(value, list):
            return [legacy(item) for item in value]
        if isinstance(value, str):
            return value.replace("lobotomy.modeling.nn.", "olmo_core.nn.").replace(
                "lobotomy.modeling.tokenizer.TokenizerConfig", "olmo_core.data.tokenizer.TokenizerConfig"
            )
        return value

    config = legacy({"model": model.as_config_dict(), "dataset": {"tokenizer": tokenizer.as_config_dict()}})
    config["trainer"] = {"_CLASS_": "olmo_core.removed.MissingTrainer"}
    resolved = checkpoint_config(config)
    assert TransformerConfig.from_dict(resolved["model"]).as_config_dict() == model.as_config_dict()
    assert TokenizerConfig.from_dict(resolved["dataset"]["tokenizer"]) == tokenizer
