from lobotomy.embedding.train import checkpoint_config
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


def test_metrics_use_fizz_callbacks_and_finish_on_error(monkeypatch, tmp_path, caplog):
    import logging
    from types import SimpleNamespace

    from lobotomy.cli.callbacks.wandb import WandBCallback
    from lobotomy.embedding.train import MetricsLogger

    calls = []
    fake_wandb = SimpleNamespace(
        run=SimpleNamespace(path="entity/project/run"),
        init=lambda **kwargs: calls.append(("init", kwargs)),
        log=lambda data, step: calls.append(("log", step, data)),
        finish=lambda exit_code: calls.append(("finish", exit_code)),
    )
    monkeypatch.setenv("WANDB_API_KEY", "test")
    monkeypatch.setattr(WandBCallback, "_wandb", fake_wandb)
    args = SimpleNamespace(
        output=str(tmp_path), steps=5, log_interval=3, wandb=True,
        wandb_name="run", wandb_project="project", wandb_entity=None, wandb_group=None,
    )
    logger = MetricsLogger(args, {"training": {"steps": 5}})
    with caplog.at_level(logging.INFO, logger="lobotomy.cli.callbacks.console_logger"):
        logger.start()
        logger.log(1, 1.5, 0.001)
        logger.log(2, 1.0, 0.001)
        logger.log(3, 0.5, 0.001)
        logger.close(RuntimeError("failed"))
    assert calls[0][1]["config"] == {"training": {"steps": 5}}
    assert [call[1] for call in calls if call[0] == "log"] == [1, 2, 3]
    assert calls[1][2] == {"train/InfoNCE loss": 1.5, "optim/LR": 0.001}
    assert calls[-1] == ("finish", 1)
    assert "[step=1/5" in caplog.text
    assert "[step=2/5" not in caplog.text
    assert "[step=3/5" in caplog.text


def test_load_pairs_streams_all_splits_or_selected_split(monkeypatch):
    import datasets
    from lobotomy.embedding.train import load_pairs

    rows = {
        "first": [{"query": "a", "document": "A", "extra": 1}, {"query": "", "document": "empty", "extra": 2}],
        "second": [{"query": "b", "document": "B", "extra": 3}],
    }

    def stream(name):
        return datasets.IterableDataset.from_generator(lambda: iter(rows[name]))

    def load_dataset(name, split=None, streaming=False):
        assert streaming
        return stream(split) if split else {key: stream(key) for key in rows}

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    assert sorted(row["query"] for row in load_pairs(None, 42, 10)) == ["a", "b"]
    assert [row["query"] for row in load_pairs("second", 42, 10)] == ["b"]


def test_estimated_steps_uses_metadata_and_caps(monkeypatch):
    from types import SimpleNamespace

    import datasets
    from lobotomy.embedding.train import estimated_steps

    info = SimpleNamespace(splits={
        "one": SimpleNamespace(num_examples=9),
        "two": SimpleNamespace(num_examples=6),
    })
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda *args: SimpleNamespace(info=info))
    assert estimated_steps(None, 4, None) == 4
    assert estimated_steps("one", 4, None) == 2
    assert estimated_steps(None, 4, 2) == 2
