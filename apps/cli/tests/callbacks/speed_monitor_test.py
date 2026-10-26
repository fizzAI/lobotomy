from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lobotomy.cli.callbacks.speed_monitor import SpeedMonitorCallback
from lobotomy.train.train_module import PatchTrainingConfig


@pytest.mark.parametrize("patched", [False, True])
def test_token_totals_across_transition_and_resume(patched):
    patch = (
        PatchTrainingConfig.from_budget(size=4, frac=0.8, tokens=160, batch_size=16)
        if patched
        else None
    )
    trainer = SimpleNamespace(
        train_module=SimpleNamespace(patch=patch),
        global_step=0,
        global_train_tokens_seen=0,
        record_metric=Mock(),
    )
    monitor = SpeedMonitorCallback()
    monitor.trainer = trainer
    raw_total = 0
    effective_total = 0
    for step in range(1, 5):
        size = 4 if patched and step <= 2 else 1
        raw_total += 16 * size
        effective_total += 16
        trainer.global_step = step
        trainer.global_train_tokens_seen = raw_total
        monitor.pre_step({"input_ids": torch.zeros(1, 16 * size, dtype=torch.long)})
        monitor.post_step()
        metrics = {call.args[0]: call.args[1] for call in trainer.record_metric.call_args_list}
        assert metrics["throughput/total tokens"] == raw_total
        assert metrics["throughput/total raw tokens"] == raw_total
        assert metrics["throughput/total effective tokens"] == effective_total
        trainer.record_metric.reset_mock()

        resumed = SpeedMonitorCallback()
        resumed.trainer = trainer
        resumed.post_step()
        metrics = {call.args[0]: call.args[1] for call in trainer.record_metric.call_args_list}
        assert metrics["throughput/total raw tokens"] == raw_total
        assert metrics["throughput/total effective tokens"] == effective_total
        trainer.record_metric.reset_mock()
