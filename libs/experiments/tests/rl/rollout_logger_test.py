import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from lobotomy.cli.callbacks import WandBCallback
from lobotomy.experiments.rl import RolloutBatch, RolloutLoggerCallback
from lobotomy.experiments.rl.train_module import RLTrainModule


def make_rollout():
    # Zero is both the padding ID and a real token inside these sequences.
    return RolloutBatch(
        input_ids=torch.tensor([[0, 2, 0, 4, 0, 1, 0], [5, 6, 1, 0, 0, 0, 0]]),
        completion_mask=torch.tensor([[False] * 6, [True, True, False, False, False, False]]),
        old_log_probs=torch.full((2, 6), -0.5),
        rewards=torch.tensor([1.0, -0.5]),
        advantages=torch.zeros(2),
        lengths=torch.tensor([3, 2]),
        truncated=torch.tensor([True, False]),
        reward_components={},
        group_size=1,
        pad_token_id=0,
        teacher_log_probs=torch.tensor([[0.0] * 6, [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0]]),
        prompt_lengths=torch.tensor([3, 1]),
    )


def setup_logger(**kwargs):
    wb = WandBCallback()
    wb._wandb = MagicMock()
    module = MagicMock(spec=RLTrainModule)
    module.tokenizer = MagicMock()
    module.tokenizer.decode.side_effect = lambda ids, **kw: " ".join(map(str, ids))
    callback = RolloutLoggerCallback(**kwargs)
    callback.trainer = SimpleNamespace(global_step=1, train_module=module, callbacks={"wandb": wb})
    return callback, wb


def test_samples_preserve_boundaries_and_share_metric_step(caplog):
    callback, wb = setup_logger(max_console_chars=3)
    rollout = make_rollout()
    with caplog.at_level(logging.INFO):
        callback.pre_step({"rollout": rollout})
    table = wb.wandb.Table.call_args.kwargs
    rows = [dict(zip(table["columns"], row, strict=False)) for row in table["data"]]
    assert rows[0]["prompt"] == "0 2 0"
    assert rows[0]["completion"] == "4 0 1"
    assert rows[0]["truncated"]
    assert rows[0]["teacher_logp"] is None
    assert rows[1]["prompt"] == "5"
    assert rows[1]["completion"] == "6 1"
    assert rows[1]["student_logp"] == -0.5
    assert rows[1]["teacher_logp"] == -1.0
    assert rows[1]["sampled_reverse_kl"] == 0.5
    assert "Prompt:\n0 2 … [clipped for console]" in caplog.text
    assert "Student completion:\n4 0 … [clipped for console]" in caplog.text
    # Samples must not commit a newer W&B step before buffered metrics arrive.
    wb.wandb.log.assert_not_called()
    wb.log_metrics(0, {"warmup": 1.0})
    assert "rl/rollouts" not in wb.wandb.log.call_args.args[0]
    wb.log_metrics(1, {"loss": 0.5})
    assert wb.wandb.log.call_args.args == (
        {"loss": 0.5, "rl/rollouts": wb.wandb.Table.return_value},
    )
    assert wb.wandb.log.call_args.kwargs == {"step": 1}
    assert not wb._pending_tables


@pytest.mark.parametrize(("interval", "samples"), [(0, 2), (10, 0)])
def test_disabled_logging_does_not_decode(interval, samples):
    callback, wb = setup_logger(interval=interval, num_samples=samples)
    callback.pre_step({"rollout": make_rollout()})
    callback.trainer.train_module.tokenizer.decode.assert_not_called()
    wb.wandb.Table.assert_not_called()


def test_interval_limits_console_only_and_legacy_checkpoint(caplog):
    callback, wb = setup_logger(interval=10, num_samples=1)
    wb.enabled = False
    callback.trainer.global_step = 2
    callback.pre_step({"rollout": make_rollout()})
    callback.trainer.train_module.tokenizer.decode.assert_not_called()
    callback.trainer.global_step = 10
    with caplog.at_level(logging.INFO):
        callback.pre_step({"rollout": make_rollout()})
    assert "group=0 sample=0" in caplog.text
    assert "group=1" not in caplog.text
    wb.wandb.Table.assert_not_called()
    # Recover the boundary from the training mask in an older pending rollout.
    rollout = make_rollout().select_groups([1])
    rollout.prompt_lengths = None
    wb.enabled = True
    callback.pre_step({"rollout": rollout})
    table = wb.wandb.Table.call_args.kwargs
    row = dict(zip(table["columns"], table["data"][0], strict=False))
    assert row["prompt"] == "5"
    assert row["completion"] == "6 1"


def test_prompt_lengths_survive_rollout_selection_and_concatenation():
    rollout = make_rollout()
    combined = RolloutBatch.concatenate([rollout.select_groups([1]), rollout.select_groups([0])])
    assert combined.prompt_lengths.tolist() == [1, 3]
    restored = RolloutBatch(**combined.state_dict())
    assert restored.prompt_lengths.tolist() == [1, 3]
