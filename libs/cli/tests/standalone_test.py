"""Tests for the pieces shared by applications that own their training loop."""

import logging
from types import SimpleNamespace

import pytest

from lobotomy.cli.callbacks.wandb import WandBCallback
from lobotomy.cli.standalone import MetricsLogger, estimated_steps, source_groups


def test_metrics_use_fizz_callbacks_and_finish_on_error(monkeypatch, tmp_path, caplog):
    calls: list[tuple] = []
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
    logger = MetricsLogger(
        args,
        {"training": {"steps": 5}},
        loss_name="train/objective loss",
        metric_names={"ess": "train/ESS", "cosine": "train/mean cosine similarity"},
    )
    with caplog.at_level(logging.INFO, logger="lobotomy.cli.callbacks.console_logger"):
        logger.start()
        logger.log(1, {"loss": 1.5, "ess": 0.25, "cosine": 0.1, "grad_norm": 0.5}, 0.001)
        logger.log(2, {"loss": 1.0, "ess": 0.5, "cosine": 0.2, "grad_norm": 0.4}, 0.001)
        logger.log(3, {"loss": 0.5, "ess": 0.75, "cosine": 0.3, "grad_norm": 0.3}, 0.001)
        logger.close(RuntimeError("failed"))
    assert calls[0][1]["config"] == {"training": {"steps": 5}}
    assert [call[1] for call in calls if call[0] == "log"] == [1, 2, 3]
    assert calls[1][2] == {
        "train/objective loss": 1.5,
        "train/ESS": 0.25,
        "train/mean cosine similarity": 0.1,
        "optim/total grad norm": 0.5,
        "optim/LR": 0.001,
    }
    assert calls[-1] == ("finish", 1)
    assert "[step=1/5" in caplog.text
    assert "[step=2/5" not in caplog.text
    assert "[step=3/5" in caplog.text


def test_metrics_include_held_out_and_memory_values(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("WANDB_API_KEY", "test")
    args = SimpleNamespace(
        output=str(tmp_path),
        steps=None,
        log_interval=1,
        wandb=False,
        wandb_name=None,
        wandb_project=None,
        wandb_entity=None,
        wandb_group=None,
    )
    logger = MetricsLogger(args, {}, loss_name="train/objective loss", total_steps=None)
    assert logger.trainer.max_steps is None
    with caplog.at_level(logging.INFO, logger="lobotomy.cli.callbacks.console_logger"):
        logger.log(
            1,
            {"loss": 2.0, "grad_norm": 1.5},
            1e-5,
            {"device_memory/allocated (GiB)": 3.5},
            {"eval/preference accuracy": 0.71},
        )
    assert "eval/preference accuracy=0.7100" in caplog.text
    assert "device_memory/allocated (GiB)=3.500" in caplog.text


def test_estimated_steps_uses_metadata_and_caps(monkeypatch):
    import datasets

    info = SimpleNamespace(
        splits={
            "one": SimpleNamespace(num_examples=9),
            "two": SimpleNamespace(num_examples=6),
        }
    )
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda *args: SimpleNamespace(info=info))
    assert estimated_steps("set", None, 4, None) == 5
    assert estimated_steps("set", "one", 4, None) == 3
    assert estimated_steps("set", None, 4, 2) == 2
    assert estimated_steps("set", None, 4, None, 3) == 2
    assert estimated_steps("set", None, 4, 1, 3) == 1
    # A final partial microbatch below ``min_rows`` cannot be trained.
    assert estimated_steps("set", None, 4, None, min_rows=2) == 4


def test_estimated_steps_falls_back_when_row_counts_are_missing(monkeypatch):
    import datasets

    info = SimpleNamespace(splits={"one": SimpleNamespace(num_examples=None)})
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda *args: SimpleNamespace(info=info))
    assert estimated_steps("set", None, 4, 7) == 7


def test_source_groups_keep_each_update_in_one_split_and_cover_data():
    import torch
    from datasets import IterableDataset

    def sources():
        result = {}
        for name, count in (("a", 7), ("b", 6), ("c", 4)):
            rows = [{"source": name, "id": index} for index in range(count)]
            result[name] = IterableDataset.from_generator(lambda rows=rows: iter(rows))
        return result

    def collate(rows):
        return ({"input_ids": torch.ones(len(rows), 1), "rows": rows},)

    def keep(batch):
        return batch[0]["input_ids"].shape[0] >= 2

    def run():
        groups = list(
            source_groups(
                sources(),
                batch_size=2,
                accumulation_steps=2,
                seed=7,
                collate=collate,
                keep=keep,
            )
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

    import torch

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


def test_scheduled_learning_rate_warms_up_then_decays():
    from lobotomy.cli.standalone import scheduled_learning_rate

    assert scheduled_learning_rate(1, 1.0, 4, 20) == pytest.approx(0.25)
    assert scheduled_learning_rate(4, 1.0, 4, 20) == pytest.approx(1.0)
    assert scheduled_learning_rate(12, 1.0, 4, 20) == pytest.approx(0.5)
    assert scheduled_learning_rate(20, 1.0, 4, 20) == pytest.approx(0.0)
    assert scheduled_learning_rate(30, 1.0, 4, 20) == pytest.approx(0.0)
    assert scheduled_learning_rate(1, 1.0, 0, 4) == pytest.approx(0.8535533905932737)


def test_grad_norm_combines_every_parameter_gradient():
    import torch

    from lobotomy.cli.standalone import grad_norm

    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(3))
    first.grad = torch.tensor([3.0, 0.0])
    second.grad = torch.tensor([0.0, 4.0, 0.0])
    assert float(grad_norm([first, second])) == pytest.approx(5.0)
    assert float(grad_norm([first, second])) > 0.0
    assert float(grad_norm([torch.nn.Parameter(torch.zeros(1))])) == 0.0


def test_remote_checkpoint_uploads_its_config(monkeypatch):
    import json

    import torch

    from lobotomy.cli import standalone

    calls: list[tuple] = []
    monkeypatch.setattr(standalone, "file_exists", lambda path: False)
    monkeypatch.setattr(
        standalone,
        "save_model_and_optim_state",
        lambda path, model: calls.append(("weights", str(path))),
    )
    monkeypatch.setattr(
        standalone,
        "upload",
        lambda source, target: calls.append(("config", target, json.loads(source.read_text()))),
    )
    path = "hf://buckets/org/bucket/embeddings/step2"
    standalone.save_checkpoint(path, torch.nn.Module(), {"model": {"name": "test"}})
    assert calls == [
        ("weights", path + "/model_and_optim"),
        ("config", path + "/config.json", {"model": {"name": "test"}}),
    ]
