"""One end-to-end run: stream rows, tokenize on demand, optimize, save, reload."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from lobotomy.cli.standalone import load_model_from_checkpoint
from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.preference import train as train_module
from lobotomy.preference.formatting import PairCollator
from lobotomy.preference.train import response_logprobs

ROWS = [
    {
        "prompt": [{"role": "user", "content": "hello world"}],
        "chosen": [{"role": "assistant", "content": "it is blue"}],
        "rejected": [{"role": "assistant", "content": "it is green"}],
    },
    {
        "prompt": [{"role": "user", "content": "the sky is blue"}],
        "chosen": [{"role": "assistant", "content": "yes"}],
        "rejected": [{"role": "assistant", "content": "no"}],
    },
]


def test_planned_steps_counts_every_epoch_under_the_cap():
    from argparse import Namespace

    from lobotomy.preference.train import planned_steps

    def args(epochs, steps):
        return Namespace(epochs=epochs, steps=steps)

    assert planned_steps(args(3, None), 100) == 300
    assert planned_steps(args(3, 250), 100) == 250
    assert planned_steps(args(3, 1000), 100) == 300
    assert planned_steps(args(1, 500), None) == 500
    assert planned_steps(args(1, None), None) is None


def test_cosine_gets_its_horizon_from_the_planned_steps():
    import pytest

    from lobotomy.preference.train import (
        learning_rate_for_step,
        parse_arguments,
        schedule_horizon,
    )

    args, _ = parse_arguments(
        [
            "checkpoint",
            "output",
            "--dataset",
            "dataset",
            "--lr-schedule",
            "cosine",
            "--learning-rate",
            "1e-6",
            "--warmup-steps",
            "10",
        ]
    )
    # No --steps is needed; the horizon is whatever the run expects to take.
    assert args.steps is None
    assert args.average_log_prob is False
    assert schedule_horizon(args, 20) == 20
    assert learning_rate_for_step(args, 10, 20) == pytest.approx(1e-6)
    assert learning_rate_for_step(args, 15, 20) == pytest.approx(5e-7)
    assert learning_rate_for_step(args, 20, 20) == pytest.approx(0.0)


def test_cosine_is_rejected_without_a_horizon_to_decay_over():
    import pytest

    from lobotomy.preference.train import parse_arguments, schedule_horizon

    args, _ = parse_arguments(
        ["checkpoint", "output", "--dataset", "dataset", "--lr-schedule", "cosine"]
    )
    with pytest.raises(SystemExit, match="step horizon"):
        schedule_horizon(args, None)
    args.warmup_steps = 20
    with pytest.raises(SystemExit, match="fewer than the 20 steps"):
        schedule_horizon(args, 20)


def test_training_defaults_to_the_train_split(monkeypatch):
    import datasets

    from lobotomy.preference.train import parse_arguments, plan_training_split

    info = SimpleNamespace(splits={"train": object(), "test": object()})
    monkeypatch.setattr(
        datasets, "load_dataset_builder", lambda *args, **kwargs: SimpleNamespace(info=info)
    )
    args, _ = parse_arguments(["checkpoint", "output", "--dataset", "dataset"])
    assert plan_training_split(args) == "train"

    args.eval_split = "test"
    assert plan_training_split(args) == "train"

    args.split = "test"
    with pytest.raises(SystemExit, match="also being trained on"):
        plan_training_split(args)


def test_a_dataset_without_a_train_split_trains_on_what_it_has(monkeypatch):
    import datasets

    from lobotomy.preference.train import parse_arguments, plan_training_split

    info = SimpleNamespace(splits={"default": object()})
    monkeypatch.setattr(
        datasets, "load_dataset_builder", lambda *args, **kwargs: SimpleNamespace(info=info)
    )
    args, _ = parse_arguments(["checkpoint", "output", "--dataset", "dataset"])
    assert plan_training_split(args) is None
    args.eval_split = "default"
    with pytest.raises(SystemExit, match="also being trained on"):
        plan_training_split(args)
    args.split = "missing"
    args.eval_split = None
    with pytest.raises(SystemExit, match="unknown split"):
        plan_training_split(args)


def margin(model, batch):
    """Mean log-probability gap between the chosen and rejected completions."""
    with torch.no_grad():
        chosen = response_logprobs(model, batch.chosen)
        rejected = response_logprobs(model, batch.rejected)
    return float((chosen - rejected).mean())


@pytest.mark.cpu_intensive
@pytest.mark.parametrize("objective", ["dpo", "simpo", "apo_zero"])
def test_training_improves_the_margin_and_writes_a_reloadable_checkpoint(
    monkeypatch, tmp_path, tokenizer, objective
):
    import datasets

    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer.save_pretrained(tokenizer_dir)
    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=len(tokenizer),
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    save_model_and_optim_state(str(source / "model_and_optim"), model)
    checkpoint_config = {
        "model": config.as_config_dict(),
        "dataset": {
            "tokenizer": TokenizerConfig(
                vocab_size=len(tokenizer),
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                identifier=str(tokenizer_dir),
            ).as_config_dict()
        },
    }
    (source / "config.json").write_text(json.dumps(checkpoint_config))

    rows = ROWS * 10
    splits = {
        "train": datasets.IterableDataset.from_generator(lambda: iter(rows)),
        "test": datasets.IterableDataset.from_generator(lambda: iter(ROWS)),
    }
    info = SimpleNamespace(splits={"train": SimpleNamespace(num_examples=len(rows))})
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: splits)
    monkeypatch.setattr(
        datasets, "load_dataset_builder", lambda *args, **kwargs: SimpleNamespace(info=info)
    )

    collate = PairCollator(
        tokenizer=tokenizer,
        max_length=32,
        pad_token_id=tokenizer.pad_token_id,
        pad_to_multiple_of=4,
    )
    sample = collate(ROWS * 2)
    before = margin(model, sample)
    evaluations = []

    def record_log(self, step, values, lr, memory=None, evaluation=None):
        if evaluation:
            evaluations.append(evaluation)

    monkeypatch.setattr(train_module.MetricsLogger, "log", record_log)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preference",
            str(source),
            str(output),
            "--dataset",
            "test/preference",
            "--objective",
            objective,
            "--epochs",
            "2",
            "--lr-schedule",
            "cosine",
            "--warmup-steps",
            "2",
            "--batch-size",
            "2",
            "--max-length",
            "32",
            "--pad-to-multiple-of",
            "4",
            "--learning-rate",
            "0.02",
            "--log-interval",
            "5",
            "--eval-split",
            "test",
            "--eval-interval",
            "5",
            "--eval-examples",
            "2",
            "--device",
            "cpu",
        ],
    )
    train_module.main()

    saved = json.loads((output / "config.json").read_text())
    assert saved["training"]["objective"] == objective
    assert saved["training"]["epochs"] == 2
    assert saved["training"]["dataset"] == "test/preference"
    restored = load_model_from_checkpoint(str(output), {}, torch.device("cpu"))
    after = margin(restored.model, sample)
    assert after > before + 1.0, (before, after)
    # Two epochs of ten batches each, scored every five steps.
    assert len(evaluations) == 4
    assert set(evaluations[0]) == {
        "eval/preference accuracy",
        "eval/logprob margin",
        "eval/per-token margin",
        "eval/per-token accuracy",
    }
