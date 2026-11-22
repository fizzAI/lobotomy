import pytest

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
                "lobotomy.modeling.tokenizer.TokenizerConfig",
                "olmo_core.data.tokenizer.TokenizerConfig",
            )
        return value

    config = legacy(
        {"model": model.as_config_dict(), "dataset": {"tokenizer": tokenizer.as_config_dict()}}
    )
    config["trainer"] = {"_CLASS_": "olmo_core.removed.MissingTrainer"}
    # The embedding trainer is the explicit migration that upstream compatibility asks for;
    # the shared migration still warns that the namespace is deprecated.
    with pytest.warns(DeprecationWarning, match="olmo_core"):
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
        output=str(tmp_path),
        steps=5,
        log_interval=3,
        wandb=True,
        wandb_name="run",
        wandb_project="project",
        wandb_entity=None,
        wandb_group=None,
    )
    logger = MetricsLogger(args, {"training": {"steps": 5}})
    with caplog.at_level(logging.INFO, logger="lobotomy.cli.callbacks.console_logger"):
        logger.start()
        logger.log(1, {"loss": 1.5, "ess": 0.25, "cosine": 0.1, "grad_norm": 0.5}, 0.001)
        logger.log(2, {"loss": 1.0, "ess": 0.5, "cosine": 0.2, "grad_norm": 0.4}, 0.001)
        logger.log(3, {"loss": 0.5, "ess": 0.75, "cosine": 0.3, "grad_norm": 0.3}, 0.001)
        logger.close(RuntimeError("failed"))
    assert calls[0][1]["config"] == {"training": {"steps": 5}}
    assert [call[1] for call in calls if call[0] == "log"] == [1, 2, 3]
    assert calls[1][2] == {
        "train/InfoNCE loss": 1.5,
        "train/ESS": 0.25,
        "train/mean cosine similarity": 0.1,
        "optim/total grad norm": 0.5,
        "optim/LR": 0.001,
    }
    assert calls[-1] == ("finish", 1)
    assert "[step=1/5" in caplog.text
    assert "[step=2/5" not in caplog.text
    assert "[step=3/5" in caplog.text


def test_flatnce_metrics_use_the_objective_name(tmp_path, caplog):
    import logging
    from types import SimpleNamespace

    from lobotomy.embedding.train import MetricsLogger

    args = SimpleNamespace(
        output=str(tmp_path),
        steps=1,
        log_interval=1,
        wandb=False,
        wandb_name=None,
        wandb_project=None,
        wandb_entity=None,
        wandb_group=None,
    )
    logger = MetricsLogger(args, {}, loss="flatnce")
    with caplog.at_level(logging.INFO, logger="lobotomy.cli.callbacks.console_logger"):
        logger.log(
            1,
            {"loss": 2.0, "ess": 0.5, "cosine": 0.25, "grad_norm": 1.5},
            1e-5,
            None,
            {"eval/STS-B spearman": 0.71},
        )
    assert "train/FlatNCE loss=2.000" in caplog.text
    assert "train/ESS=0.5000" in caplog.text
    assert "train/mean cosine similarity=0.2500" in caplog.text
    assert "optim/total grad norm=1.500" in caplog.text
    assert "eval/STS-B spearman=0.7100" in caplog.text


def test_load_pairs_streams_parquet_splits_without_converting(monkeypatch, tmp_path):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    from lobotomy.embedding.train import load_pairs

    def write(name, rows):
        directory = tmp_path / "unsupervised" / "data"
        directory.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({key: [row[key] for row in rows] for key in rows[0]}), directory / name
        )

    write(
        "first-00000-of-00001.parquet",
        [
            {"query": "a", "document": "A", "extra": 1},
            {"query": "", "document": "empty", "extra": 2},
        ],
    )
    write("second-00000-of-00001.parquet", [{"query": "b", "document": "B", "extra": 3}])

    def download(repo_id, repo_type, local_dir, max_workers):
        assert repo_id == "nomic-ai/nomic-embed-unsupervised-data"
        assert repo_type == "dataset"
        assert local_dir == str(tmp_path / "unsupervised")
        assert max_workers == 4
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    sources = load_pairs(None, 42, 10, work_dir=str(tmp_path), download_workers=4)
    assert sorted(row["query"] for source in sources.values() for row in source) == ["a", "b"]
    assert [
        row["query"]
        for row in load_pairs("second", 42, 10, work_dir=str(tmp_path), download_workers=4)[
            "second"
        ]
    ] == ["b"]
    assert not (tmp_path / "cache").exists()


def test_parquet_splits_groups_shards_by_split_name(tmp_path):
    from lobotomy.embedding.train import parquet_splits

    data = tmp_path / "data"
    data.mkdir()
    for name in (
        "alpha-00000-of-00002.parquet",
        "alpha-00001-of-00002.parquet",
        "beta_beta-00000-of-00001.parquet",
        "loose.parquet",
    ):
        (data / name).touch()
    assert parquet_splits(tmp_path) == {
        "alpha": [
            str(data / "alpha-00000-of-00002.parquet"),
            str(data / "alpha-00001-of-00002.parquet"),
        ],
        "beta_beta": [str(data / "beta_beta-00000-of-00001.parquet")],
        "loose": [str(data / "loose.parquet")],
    }


def test_default_work_dir_is_a_stable_cache_location(monkeypatch, tmp_path):
    import pathlib

    from lobotomy.embedding.train import default_work_dir

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert default_work_dir() == str(tmp_path / "lobotomy" / "embeddings")
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert default_work_dir() == str(pathlib.Path.home() / ".cache" / "lobotomy" / "embeddings")


def test_estimated_steps_uses_metadata_and_caps(monkeypatch):
    from types import SimpleNamespace

    import datasets

    from lobotomy.embedding.train import estimated_steps

    info = SimpleNamespace(
        splits={
            "one": SimpleNamespace(num_examples=9),
            "two": SimpleNamespace(num_examples=6),
        }
    )
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda *args: SimpleNamespace(info=info))
    assert estimated_steps(None, 4, None) == 4
    assert estimated_steps("one", 4, None) == 2
    assert estimated_steps(None, 4, 2) == 2
    assert estimated_steps(None, 4, None, 3) == 2
    assert estimated_steps(None, 4, 1, 3) == 1


def test_periodic_checkpoint_is_loadable(monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace

    import datasets
    import torch

    from lobotomy.embedding import train
    from lobotomy.modeling.distributed.checkpoint import (
        load_model_and_optim_state,
        save_model_and_optim_state,
    )

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    tokenizer = TokenizerConfig.bytes()
    source, output, periodic = tmp_path / "source", tmp_path / "output", tmp_path / "periodic"
    source.mkdir()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    (source / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": tokenizer.as_config_dict()},
            }
        )
    )
    rows = [{"query": "a", "document": "A"}, {"query": "b", "document": "B"}]
    monkeypatch.setattr(
        train,
        "load_pairs",
        lambda *args: {"test": datasets.IterableDataset.from_generator(lambda: iter(rows))},
    )
    monkeypatch.setattr(
        datasets,
        "load_dataset_builder",
        lambda *args: SimpleNamespace(
            info=SimpleNamespace(splits={"test": SimpleNamespace(num_examples=2)})
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "embedding",
            str(source),
            str(output),
            "--split",
            "test",
            "--batch-size",
            "2",
            "--checkpoint-interval",
            "1",
            "--checkpoint-dir",
            str(periodic),
            "--device",
            "cpu",
        ],
    )
    train.main()
    saved = periodic / "step1"
    saved_config = json.loads((saved / "config.json").read_text())
    restored = TransformerConfig.from_dict(saved_config["model"]).build(init_device="meta")
    restored.to_empty(device="cpu")
    load_model_and_optim_state(str(saved / "model_and_optim"), restored, work_dir=str(tmp_path))
    assert not torch.equal(model.embeddings.weight, restored.embeddings.weight)
    assert (output / "model_and_optim" / ".metadata").exists()


def test_checkpoint_remote_uploads_config(monkeypatch, tmp_path):
    import json

    from lobotomy.embedding import train as train_module
    from lobotomy.embedding.train import save_checkpoint

    calls = []
    monkeypatch.setattr(train_module, "file_exists", lambda path: False)
    monkeypatch.setattr(
        train_module,
        "save_model_and_optim_state",
        lambda path, model: calls.append(("weights", str(path))),
    )
    monkeypatch.setattr(
        train_module,
        "upload",
        lambda source, target: calls.append(("config", target, json.loads(source.read_text()))),
    )
    path = "hf://buckets/org/bucket/embeddings/step2"
    save_checkpoint(path, object(), {"model": {"name": "test"}})
    assert calls == [
        ("weights", path + "/model_and_optim"),
        ("config", path + "/config.json", {"model": {"name": "test"}}),
    ]


@pytest.mark.parametrize("objective", ["infonce", "flatnce"])
def test_accumulation_updates_match_weighted_microbatch_losses(monkeypatch, tmp_path, objective):
    import json
    import sys

    import datasets
    import torch

    from lobotomy.embedding import train
    from lobotomy.modeling.distributed.checkpoint import (
        load_model_and_optim_state,
        save_model_and_optim_state,
    )

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    tok_config = TokenizerConfig.bytes()
    tokenizer = tok_config.build()
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    (source / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": tok_config.as_config_dict()},
            }
        )
    )
    rows = [{"query": str(i), "document": "doc" + str(i)} for i in range(8)]
    monkeypatch.setattr(
        train,
        "load_pairs",
        lambda *args: {"test": datasets.IterableDataset.from_generator(lambda: iter(rows))},
    )
    monkeypatch.setattr(train, "estimated_steps", lambda *args: 1)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "embedding",
            str(source),
            str(output),
            "--batch-size",
            "3",
            "--gradient-accumulation-steps",
            "4",
            "--checkpoint-interval",
            "1",
            "--steps",
            "1",
            "--loss",
            objective,
            "--device",
            "cpu",
        ],
    )
    train.main()

    loss_fn = train.CONTRASTIVE_LOSSES[objective][1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for start in (0, 3, 6):
        batch = rows[start : start + 3]
        q = train.tokenize_texts(tokenizer, tok_config, [row["query"] for row in batch], 512, 64)
        d = train.tokenize_texts(tokenizer, tok_config, [row["document"] for row in batch], 512, 64)
        logits = train.contrast_logits(train.embed(model, q), train.embed(model, d), 0.05)
        (loss_fn(logits) * len(batch) / len(rows)).backward()
    optimizer.step()

    restored = config.build(init_device="meta")
    restored.to_empty(device="cpu")
    load_model_and_optim_state(str(output / "model_and_optim"), restored, work_dir=str(tmp_path))
    torch.testing.assert_close(restored.embeddings.weight, model.embeddings.weight)
    assert (output / "checkpoints" / "step1" / "model_and_optim" / ".metadata").exists()


def test_singular_value_loss_hinges_weak_directions_up_to_the_margin():
    import torch

    from lobotomy.embedding.train import singular_value_loss

    flat = torch.tensor([1.0, 1.0, 1.0, 1.0])
    collapsed = torch.tensor([2.0, 0.0, 0.0, 0.0])
    assert float(singular_value_loss(flat, rows=4, width=4, directions=4)) == 0.0
    assert float(singular_value_loss(collapsed, rows=4, width=4, directions=4)) == pytest.approx(
        0.75
    )
    assert float(singular_value_loss(collapsed, rows=4, width=4, directions=2)) == pytest.approx(
        1.0
    )
    assert float(
        singular_value_loss(collapsed, rows=4, width=4, directions=4, leakage=0.5)
    ) == pytest.approx(0.375)


def test_singular_value_loss_is_inert_below_the_paper_regime():
    import torch

    from lobotomy.embedding.train import singular_value_loss

    singular = torch.tensor([1.0, 1.0])
    whole_width = float(singular_value_loss(singular, rows=2, width=512))
    top_two = float(singular_value_loss(singular, rows=2, width=512, directions=2))
    assert whole_width < 0.01
    assert top_two == pytest.approx(0.0)


def test_effective_dimensionality_counts_the_active_directions():
    import torch

    from lobotomy.embedding.train import effective_dimensionality

    assert effective_dimensionality(torch.tensor([2.0, 0.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert effective_dimensionality(torch.tensor([1.0, 1.0, 0.0, 0.0])) == pytest.approx(2.0)
    assert effective_dimensionality(torch.tensor([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0)


def test_objective_adds_weighted_singular_value_regularization():
    import torch

    from lobotomy.embedding.train import build_objective, singular_value_loss

    torch.manual_seed(0)
    queries = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1).requires_grad_()
    documents = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    plain, _ = build_objective("flatnce", 0.05)(queries, documents, None)
    loss, metrics = build_objective("flatnce", 0.05, svr_weight=80.0, svr_directions=16)(
        queries, documents, None
    )
    pairs = torch.cat((queries.detach(), documents))
    singular = torch.linalg.svdvals(torch.nn.functional.normalize(pairs, dim=-1))
    expected = 80.0 * float(singular_value_loss(singular, len(pairs), pairs.shape[-1], 0.0, 16))
    assert float(metrics["loss"]) == pytest.approx(float(plain.detach()))
    assert float(metrics["svr"]) == pytest.approx(expected)
    assert float(loss.detach()) == pytest.approx(float(plain.detach()) + expected, rel=1e-5)
    assert sorted(metrics) == ["dimensionality", "ess", "loss", "svr"]
    (gradient,) = torch.autograd.grad(loss, queries)
    assert gradient.abs().sum() > 0


def test_objective_returns_the_contrastive_loss_and_its_diagnostics():
    import torch

    from lobotomy.embedding.train import (
        build_objective,
        contrast_logits,
        effective_sample_size,
        flat_nce_loss,
    )

    torch.manual_seed(0)
    queries = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    documents = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    negatives = torch.nn.functional.normalize(torch.randn(2, 8), dim=-1)
    loss, metrics = build_objective("flatnce", 0.05)(queries, documents, negatives)
    logits = contrast_logits(queries, documents, 0.05, negatives)
    assert float(loss.detach()) == pytest.approx(float(flat_nce_loss(logits)))
    assert sorted(metrics) == ["ess", "loss"]
    assert float(metrics["loss"]) == pytest.approx(float(flat_nce_loss(logits)))
    assert float(metrics["ess"]) == pytest.approx(float(effective_sample_size(logits)))


def test_scheduled_learning_rate_warms_up_then_decays():
    from lobotomy.embedding.train import scheduled_learning_rate

    assert scheduled_learning_rate(1, 1.0, 4, 20) == pytest.approx(0.25)
    assert scheduled_learning_rate(4, 1.0, 4, 20) == pytest.approx(1.0)
    assert scheduled_learning_rate(12, 1.0, 4, 20) == pytest.approx(0.5)
    assert scheduled_learning_rate(20, 1.0, 4, 20) == pytest.approx(0.0)
    assert scheduled_learning_rate(30, 1.0, 4, 20) == pytest.approx(0.0)
    assert scheduled_learning_rate(1, 1.0, 0, 4) == pytest.approx(0.8535533905932737)


def test_mean_cosine_similarity_measures_anisotropy():
    import torch

    from lobotomy.embedding.train import mean_cosine_similarity

    assert float(mean_cosine_similarity(torch.tensor([[1.0, 0.0], [2.0, 0.0]]))) == pytest.approx(
        1.0
    )
    assert float(mean_cosine_similarity(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))) == pytest.approx(
        0.0
    )
    assert float(mean_cosine_similarity(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))) == pytest.approx(
        -1.0
    )


def test_grad_norm_combines_every_parameter_gradient():
    import torch

    from lobotomy.embedding.train import grad_norm

    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(3))
    unused = torch.nn.Parameter(torch.zeros(2))
    first.grad = torch.tensor([3.0, 0.0])
    second.grad = torch.tensor([0.0, 4.0, 0.0])
    assert float(grad_norm([first, second, unused])) == 5.0


def test_cuda_memory_metrics_distinguishes_live_and_reserved(monkeypatch):
    import torch

    from lobotomy.embedding.train import cuda_memory_metrics

    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 4 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 3 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 5 * gib)
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda device: {
            "inactive_split_bytes.all.current": gib,
            "num_alloc_retries": 2,
            "num_ooms": 1,
        },
    )
    assert cuda_memory_metrics(torch.device("cpu")) == {}
    metrics = cuda_memory_metrics(torch.device("cuda:0"))
    assert metrics["gpu_memory/allocated (GiB)"] == 2
    assert metrics["gpu_memory/reserved (GiB)"] == 4
    assert metrics["gpu_memory/peak allocated (GiB)"] == 3
    assert metrics["gpu_memory/inactive split (GiB)"] == 1
    assert metrics["gpu_memory/allocation retries"] == 2
    assert metrics["gpu_memory/OOMs"] == 1


def test_failure_traceback_is_logged_before_wandb_closes(monkeypatch, tmp_path, caplog):
    import json
    import logging
    import sys

    import pytest
    import torch

    from lobotomy.embedding import train
    from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    source = tmp_path / "source"
    source.mkdir()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    (source / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": TokenizerConfig.bytes().as_config_dict()},
            }
        )
    )

    class BrokenDataset(torch.utils.data.IterableDataset):
        def __iter__(self):
            raise RuntimeError("simulated training failure")
            yield

    monkeypatch.setattr(train, "load_pairs", lambda *args: {"test": BrokenDataset()})
    monkeypatch.setattr(train, "estimated_steps", lambda *args: 1)
    closed = []

    def close(self, error=None):
        closed.append("simulated training failure" in caplog.text)

    monkeypatch.setattr(train.MetricsLogger, "close", close)
    monkeypatch.setattr(
        sys, "argv", ["embedding", str(source), str(tmp_path / "out"), "--device", "cpu"]
    )
    with (
        caplog.at_level(logging.ERROR, logger="lobotomy.embedding.train"),
        pytest.raises(RuntimeError, match="simulated training failure"),
    ):
        train.main()
    assert closed == [True]
    assert "Traceback" in caplog.text


def test_padding_buckets_preserve_eos_embeddings():
    import torch

    from lobotomy.embedding.train import embed, tokenize_texts

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    model.eval()
    token_config = TokenizerConfig.bytes()
    tokenizer = token_config.build()
    texts = ["hello", "a longer string"]
    plain = tokenize_texts(tokenizer, token_config, texts, 30)
    bucketed = tokenize_texts(tokenizer, token_config, texts, 30, 8)
    capped = tokenize_texts(tokenizer, token_config, ["x" * 100], 30, 8)
    assert bucketed["input_ids"].shape[1] == 16
    assert capped["input_ids"].shape[1] == 30
    torch.testing.assert_close(embed(model, plain), embed(model, bucketed), atol=1e-6, rtol=1e-5)


def test_hard_negatives_are_scored_by_every_objective():
    import torch
    import torch.nn.functional as F

    from lobotomy.embedding.train import CONTRASTIVE_LOSSES, contrast_logits

    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    positives = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    negatives = torch.tensor([[0.9, 0.1], [-0.5, 0.5]], requires_grad=True)
    expected = F.cross_entropy(queries @ torch.cat([positives, negatives]).T / 0.5, torch.arange(2))
    loss = CONTRASTIVE_LOSSES["infonce"][1](contrast_logits(queries, positives, 0.5, negatives))
    assert float(loss.detach()) == pytest.approx(float(expected.detach()), rel=1e-6)
    for _, loss_fn in CONTRASTIVE_LOSSES.values():
        loss = loss_fn(contrast_logits(queries, positives, 0.5, negatives))
        without_hard_negatives = loss_fn(contrast_logits(queries, positives, 0.5))
        assert float(loss.detach()) > float(without_hard_negatives.detach())
        (gradient,) = torch.autograd.grad(loss, negatives)
        assert gradient.abs().sum() > 0


def test_flat_nce_gradient_matches_the_paper_objective():
    import torch

    from lobotomy.embedding.train import contrast_logits, flat_nce_loss, log_contrast_sum

    torch.manual_seed(0)
    queries = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1).requires_grad_()
    documents = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1).requires_grad_()
    negatives = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1).requires_grad_()
    logits = contrast_logits(queries, documents, 0.5, negatives)
    clogits = log_contrast_sum(logits)
    paper_objective = torch.exp(clogits - clogits.detach()).mean()
    assert float(paper_objective.detach()) == 1.0
    (paper_gradient,) = torch.autograd.grad(paper_objective, queries, retain_graph=True)
    (flat_gradient,) = torch.autograd.grad(flat_nce_loss(logits), queries)
    torch.testing.assert_close(flat_gradient, paper_gradient)


def test_flat_nce_keeps_learning_after_info_nce_saturates():
    import torch

    from lobotomy.embedding.train import contrast_logits, flat_nce_loss, info_nce_loss

    generator = torch.Generator().manual_seed(0)
    queries = torch.nn.functional.normalize(
        torch.randn(8, 16, generator=generator), dim=-1
    ).requires_grad_()
    documents = torch.nn.functional.normalize(
        queries.detach() + 0.01 * torch.randn(8, 16, generator=generator), dim=-1
    )
    logits = contrast_logits(queries, documents, 0.05)
    info_gradient = torch.autograd.grad(info_nce_loss(logits), queries, retain_graph=True)[0].norm()
    flat_gradient = torch.autograd.grad(flat_nce_loss(logits), queries)[0].norm()
    assert info_gradient > 0
    assert flat_gradient > 0
    assert info_gradient < flat_gradient / 1000


def test_effective_sample_size_ranges_from_uniform_to_dominated():
    import torch

    from lobotomy.embedding.train import effective_sample_size

    uniform = torch.eye(4)
    dominated = torch.eye(4)
    dominated[:, 1] += 20
    assert float(effective_sample_size(uniform)) == pytest.approx(1.0)
    assert 1 / 3 < float(effective_sample_size(dominated)) < 1


def test_contrasts_ignore_row_baselines_and_the_positive_column():
    import torch

    from lobotomy.embedding.train import negative_contrasts

    logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    expected = torch.tensor([[-torch.inf, 1.0, 2.0], [-1.0, -torch.inf, 1.0]])
    torch.testing.assert_close(negative_contrasts(logits), expected)
    torch.testing.assert_close(negative_contrasts(logits + torch.tensor([[10.0], [3.0]])), expected)


@pytest.mark.parametrize(("count", "expected"), [("2", 3), ("all", 4)])
def test_supervised_trainer_streams_and_uses_hard_negatives(monkeypatch, tmp_path, count, expected):
    import json
    import sys

    import datasets
    import torch

    from lobotomy.embedding import train
    from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    source = tmp_path / "source"
    source.mkdir()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    (source / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": TokenizerConfig.bytes().as_config_dict()},
            }
        )
    )
    rows = [
        {"query": "one", "document": "first", "negative": ["bad 1", "bad 2", "bad 3"]},
        {"query": "two", "document": "second", "negative": ["bad 4"]},
        {"query": "three", "document": "third", "negative": []},
    ]
    calls = []

    def load(split, seed, buffer, kind, work_dir, download_workers):
        calls.append(kind)
        return {"test": datasets.IterableDataset.from_generator(lambda: iter(rows))}

    monkeypatch.setattr(train, "load_pairs", load)
    monkeypatch.setattr(train, "estimated_steps", lambda *args: 1)
    original_logits = train.contrast_logits

    def record_logits(queries, documents, temperature, hard_negatives=None):
        calls.append((queries.shape[0], hard_negatives.shape[0], hard_negatives.requires_grad))
        return original_logits(queries, documents, temperature, hard_negatives)

    monkeypatch.setattr(train, "contrast_logits", record_logits)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "embedding",
            str(source),
            str(tmp_path / "out"),
            "--dataset",
            "supervised",
            "--hard-negatives",
            count,
            "--batch-size",
            "3",
            "--device",
            "cpu",
        ],
    )
    train.main()
    assert calls == ["supervised", (3, expected, True)]


def test_spearman_averages_the_ranks_of_tied_scores():
    import torch

    from lobotomy.embedding.evaluation import average_ranks, spearman

    torch.testing.assert_close(
        average_ranks(torch.tensor([1.0, 2.0, 2.0, 3.0])),
        torch.tensor([0.0, 1.5, 1.5, 3.0], dtype=torch.float64),
    )
    assert spearman(
        torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([1.0, 2.0, 3.0, 4.0])
    ) == pytest.approx(1.0)
    assert spearman(
        torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([4.0, 3.0, 2.0, 1.0])
    ) == pytest.approx(-1.0)
    assert spearman(
        torch.tensor([1.0, 2.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0, 4.0])
    ) == pytest.approx(0.9486832980505138)


def test_sts_spearman_ranks_pairs_by_cosine_similarity():
    import torch

    from lobotomy.embedding.evaluation import sts_spearman

    vectors = {"a": [1.0, 0.0], "b": [1.0, 1.0], "c": [0.0, 1.0], "d": [1.0, -1.0]}

    def encode(texts):
        return 10 * torch.tensor([vectors[text] for text in texts])

    sentences_a = ["a", "a", "c"]
    sentences_b = ["a", "b", "d"]
    assert sts_spearman(
        encode, sentences_a, sentences_b, [5.0, 3.0, 0.0], batch_size=2
    ) == pytest.approx(1.0)
    assert sts_spearman(
        encode, sentences_a, sentences_b, [0.0, 3.0, 5.0], batch_size=2
    ) == pytest.approx(-1.0)


def test_ndcg_rewards_putting_relevant_documents_first():
    import math

    from lobotomy.embedding.evaluation import ndcg

    relevance = {"a": 1.0, "c": 1.0}
    assert ndcg(["a", "c", "b"], relevance, k=3) == pytest.approx(1.0)
    assert ndcg(["a", "b", "c"], relevance, k=3) == pytest.approx(1.5 / (1 + 1 / math.log2(3)))
    assert ndcg(["b", "c", "a"], relevance, k=3) == pytest.approx(
        (1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3))
    )
    assert ndcg(["b", "d"], relevance, k=3) == 0.0


def test_retrieval_ndcg_scores_a_task_end_to_end():
    import torch

    from lobotomy.embedding.evaluation import RetrievalTask, retrieval_ndcg

    vectors = {
        "q1": [1.0, 0.0],
        "q2": [0.0, 1.0],
        "d1": [1.0, 0.0],
        "d2": [0.0, 1.0],
        "d3": [-1.0, 0.0],
        "d4": [0.0, -1.0],
    }

    def encode(texts):
        return 10 * torch.tensor([vectors[text] for text in texts])

    task = RetrievalTask(
        corpus_ids=["d1", "d2", "d3", "d4"],
        corpus_texts=["d1", "d2", "d3", "d4"],
        query_ids=["q1", "q2"],
        query_texts=["q1", "q2"],
        qrels=[("q1", "d1", 1.0), ("q2", "d2", 1.0)],
    )
    assert retrieval_ndcg(encode, task, batch_size=3) == pytest.approx(1.0)
    assert retrieval_ndcg(encode, task, batch_size=3, k=1) == pytest.approx(1.0)
    mismatched = task._replace(qrels=[("q1", "d4", 1.0), ("q2", "d3", 1.0)])
    assert retrieval_ndcg(encode, mismatched, batch_size=3, k=1) == pytest.approx(0.0)


def test_selected_tasks_accepts_all_or_a_list_and_rejects_unknown_names():
    from lobotomy.embedding.evaluation import NANOBEIR_TASKS, selected_tasks

    assert selected_tasks("all") == list(NANOBEIR_TASKS)
    assert selected_tasks(" NanoSciFact , NanoNQ ") == ["NanoSciFact", "NanoNQ"]
    with pytest.raises(ValueError, match="unknown NanoBEIR tasks: NanoNope"):
        selected_tasks("NanoSciFact,NanoNope")


def test_load_retrieval_task_reads_corpus_queries_and_judgements(monkeypatch, tmp_path):
    import datasets

    from lobotomy.embedding.evaluation import load_retrieval_task

    rows = {
        "corpus": [{"_id": "d1", "text": "first"}, {"_id": "d2", "text": "second"}],
        "queries": [{"_id": "q1", "text": "question"}],
        "qrels": [{"query-id": "q1", "corpus-id": "d2"}],
    }

    def load_dataset(name, config=None, split=None, cache_dir=None):
        assert name == "zeta-alpha-ai/NanoSciFact"
        assert split == "train"
        assert cache_dir == str(tmp_path)
        return datasets.Dataset.from_list(rows[config])

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    assert load_retrieval_task("NanoSciFact", cache_dir=str(tmp_path)) == (
        ["d1", "d2"],
        ["first", "second"],
        ["q1"],
        ["question"],
        [("q1", "d2", 1.0)],
    )


def test_load_sts_pairs_reads_the_requested_split(monkeypatch, tmp_path):
    import datasets

    from lobotomy.embedding.evaluation import load_sts_pairs

    def load_dataset(name, split=None, cache_dir=None):
        assert name == "mteb/stsbenchmark-sts"
        assert split == "validation"
        assert cache_dir == str(tmp_path)
        return datasets.Dataset.from_list(
            [
                {"sentence1": "a", "sentence2": "b", "score": 2.5, "genre": "news"},
                {"sentence1": "c", "sentence2": "d", "score": 4.0, "genre": "news"},
            ]
        )

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    assert load_sts_pairs(split="validation", cache_dir=str(tmp_path)) == (
        ["a", "c"],
        ["b", "d"],
        [2.5, 4.0],
    )


def test_evaluation_scores_are_logged_on_the_configured_interval(monkeypatch, tmp_path):
    import json
    import sys

    import datasets
    import torch

    from lobotomy.embedding import train
    from lobotomy.embedding.evaluation import RetrievalTask
    from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    source = tmp_path / "source"
    source.mkdir()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    (source / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": TokenizerConfig.bytes().as_config_dict()},
            }
        )
    )
    rows = [{"query": str(index), "document": f"doc{index}"} for index in range(6)]
    monkeypatch.setattr(
        train,
        "load_pairs",
        lambda *args: {"test": datasets.IterableDataset.from_generator(lambda: iter(rows))},
    )
    monkeypatch.setattr(train, "estimated_steps", lambda *args: 3)
    monkeypatch.setattr(train, "load_sts_pairs", lambda cache_dir: (["a"], ["b"], [3.0]))
    scored = []

    def score(encode, sentences_a, sentences_b, scores, batch_size):
        assert encode(["a"]).shape == (1, 16)
        scored.append((sentences_a, sentences_b, scores, batch_size))
        return 0.5

    monkeypatch.setattr(train, "sts_spearman", score)
    loaded = []

    def load_task(name, cache_dir):
        loaded.append(name)
        return RetrievalTask(
            corpus_ids=[], corpus_texts=["document"], query_ids=[], query_texts=[], qrels=[]
        )

    monkeypatch.setattr(train, "load_retrieval_task", load_task)
    monkeypatch.setattr(
        train,
        "nanobeir_ndcg",
        lambda encode, tasks, batch_size: {"NanoSciFact": 0.4, "NanoNQ": 0.6},
    )
    logged = []

    def record_log(self, step, values, lr, memory=None, evaluation=None):
        logged.append((step, evaluation))

    monkeypatch.setattr(train.MetricsLogger, "log", record_log)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "embedding",
            str(source),
            str(tmp_path / "out"),
            "--batch-size",
            "2",
            "--steps",
            "3",
            "--eval-interval",
            "2",
            "--retrieval-interval",
            "3",
            "--retrieval-tasks",
            "NanoSciFact,NanoNQ",
            "--device",
            "cpu",
        ],
    )
    train.main()
    assert loaded == ["NanoSciFact", "NanoNQ"]
    assert scored == [(["a"], ["b"], [3.0], 32)]
    assert logged == [
        (1, {}),
        (2, {"eval/STS-B spearman": 0.5}),
        (
            3,
            {
                "eval/nanoBEIR mean nDCG@10": 0.5,
                "eval/nanoBEIR NanoSciFact nDCG@10": 0.4,
                "eval/nanoBEIR NanoNQ nDCG@10": 0.6,
            },
        ),
    ]


def test_training_downloads_the_corpus_into_the_work_dir(monkeypatch, tmp_path):
    import json
    import sys

    import datasets
    import torch

    from lobotomy.embedding import train
    from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    source = tmp_path / "source"
    source.mkdir()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    (source / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": TokenizerConfig.bytes().as_config_dict()},
            }
        )
    )
    rows = [{"query": "a", "document": "A"}, {"query": "b", "document": "B"}]
    work_dirs = []

    def load_pairs(split, seed, buffer, kind, work_dir, download_workers):
        work_dirs.append(work_dir)
        return {"test": datasets.IterableDataset.from_generator(lambda: iter(rows))}

    monkeypatch.setattr(train, "load_pairs", load_pairs)
    monkeypatch.setattr(train, "estimated_steps", lambda *args: 1)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "embedding",
            str(source),
            str(tmp_path / "out"),
            "--batch-size",
            "2",
            "--work-dir",
            str(tmp_path / "corpus"),
            "--device",
            "cpu",
        ],
    )
    train.main()
    assert work_dirs == [str(tmp_path / "corpus")]


def test_cosine_schedule_sets_the_learning_rate_of_each_step(monkeypatch, tmp_path):
    import json
    import sys

    import datasets
    import torch

    from lobotomy.embedding import train
    from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    source = tmp_path / "source"
    source.mkdir()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    (source / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": TokenizerConfig.bytes().as_config_dict()},
            }
        )
    )
    rows = [{"query": str(index), "document": f"doc{index}"} for index in range(8)]
    monkeypatch.setattr(
        train,
        "load_pairs",
        lambda *args: {"test": datasets.IterableDataset.from_generator(lambda: iter(rows))},
    )
    monkeypatch.setattr(train, "estimated_steps", lambda *args: 4)
    logged = []

    def record_log(self, step, values, lr, memory=None, evaluation=None):
        logged.append((step, lr))

    monkeypatch.setattr(train.MetricsLogger, "log", record_log)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "embedding",
            str(source),
            str(tmp_path / "out"),
            "--batch-size",
            "2",
            "--steps",
            "4",
            "--lr-schedule",
            "cosine",
            "--warmup-steps",
            "2",
            "--learning-rate",
            "2e-5",
            "--log-interval",
            "1",
            "--device",
            "cpu",
        ],
    )
    train.main()
    assert [lr for _, lr in logged] == pytest.approx([1e-5, 2e-5, 1e-5, 0.0])


def test_svr_flags_reach_the_objective_and_its_metrics(monkeypatch, tmp_path):
    import json
    import sys

    import datasets
    import torch

    from lobotomy.embedding import train
    from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    source = tmp_path / "source"
    source.mkdir()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    (source / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": TokenizerConfig.bytes().as_config_dict()},
            }
        )
    )
    rows = [{"query": str(index), "document": f"doc{index}"} for index in range(4)]
    monkeypatch.setattr(
        train,
        "load_pairs",
        lambda *args: {"test": datasets.IterableDataset.from_generator(lambda: iter(rows))},
    )
    monkeypatch.setattr(train, "estimated_steps", lambda *args: 2)
    logged = []

    def record_log(self, step, values, lr, memory=None, evaluation=None):
        logged.append(dict(values))

    monkeypatch.setattr(train.MetricsLogger, "log", record_log)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "embedding",
            str(source),
            str(tmp_path / "out"),
            "--batch-size",
            "2",
            "--steps",
            "2",
            "--svr-weight",
            "80",
            "--svr-directions",
            "4",
            "--svr-leakage",
            "0.2",
            "--log-interval",
            "1",
            "--device",
            "cpu",
        ],
    )
    train.main()
    assert len(logged) == 2
    for values in logged:
        assert {"loss", "ess", "cosine", "grad_norm", "svr", "dimensionality"} == set(values)
        assert float(values["dimensionality"]) >= 1.0
        assert torch.isfinite(torch.as_tensor(values["svr"]))


def test_source_groups_keep_each_update_in_one_split_and_cover_data():
    import torch
    from datasets import IterableDataset

    from lobotomy.embedding.train import source_groups

    def sources():
        result = {}
        for name, count in (("a", 7), ("b", 6), ("c", 4)):
            rows = [{"source": name, "id": index} for index in range(count)]
            result[name] = IterableDataset.from_generator(lambda rows=rows: iter(rows))
        return result

    def collate(rows):
        return ({"input_ids": torch.ones(len(rows), 1), "rows": rows},)

    def run():
        groups = list(
            source_groups(sources(), batch_size=2, accumulation_steps=2, seed=7, collate=collate)
        )
        rows_by_group = [[row for batch in group for row in batch[0]["rows"]] for group in groups]
        assert all(len({row["source"] for row in group}) == 1 for group in rows_by_group)
        return [[(row["source"], row["id"]) for row in group] for group in rows_by_group]

    first = run()
    assert first == run()
    seen = [row for group in first for row in group]
    assert len(seen) == 16
    assert len(set(seen)) == len(seen)
    assert set(seen) == {
        (name, index) for name, count in (("a", 6), ("b", 6), ("c", 4)) for index in range(count)
    }


def test_source_selection_is_uniform_despite_unequal_sizes():
    import itertools
    from types import SimpleNamespace

    import torch

    from lobotomy.embedding.train import source_groups

    class Source(torch.utils.data.IterableDataset):
        def __init__(self, name, size):
            self.name = name
            self.info = SimpleNamespace(splits={name: SimpleNamespace(num_examples=size)})

        def __iter__(self):
            return itertools.repeat(self.name)

    def collate(rows):
        return ({"input_ids": torch.ones(len(rows), 1), "source": rows[0]},)

    sources = {"small": Source("small", 10), "large": Source("large", 1000000)}
    selected = [
        next(source_groups(sources, 2, 1, seed, collate))[0][0]["source"] for seed in range(200)
    ]
    assert 70 < selected.count("small") < 130


def test_training_retains_tied_weights_after_loading_checkpoint(monkeypatch, tmp_path):
    import json
    import sys

    import datasets
    import torch

    from lobotomy.embedding import train
    from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=260,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        tie_word_embeddings=True,
    )
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    model.lm_head.w_out.weight = torch.nn.Parameter(model.embeddings.weight.detach().clone())
    with torch.no_grad():
        model.embeddings.weight.add_(0.1)
    source = tmp_path / "source"
    source.mkdir()
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    (source / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": TokenizerConfig.bytes().as_config_dict()},
            }
        )
    )
    rows = [{"query": "a", "document": "first"}, {"query": "b", "document": "second"}]
    monkeypatch.setattr(
        train,
        "load_pairs",
        lambda *args: {"test": datasets.IterableDataset.from_generator(lambda: iter(rows))},
    )
    monkeypatch.setattr(train, "estimated_steps", lambda *args: 1)
    saved = []

    def save(path, trained, config):
        saved.append(
            (
                trained.embeddings.weight is trained.lm_head.w_out.weight,
                trained.embeddings.weight.detach().clone(),
            )
        )

    monkeypatch.setattr(train, "save_checkpoint", save)
    monkeypatch.setattr(
        sys,
        "argv",
        ["embedding", str(source), str(tmp_path / "out"), "--batch-size", "2", "--device", "cpu"],
    )
    train.main()
    assert saved[0][0]
    assert torch.max((saved[0][1] - model.embeddings.weight).abs()).item() < 0.001
    assert not torch.equal(saved[0][1], model.embeddings.weight)
