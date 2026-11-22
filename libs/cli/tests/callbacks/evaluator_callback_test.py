from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from lobotomy.cli.callbacks.evaluator_callback import EvaluatorCallback
from lobotomy.cli.eval.evaluator import Evaluator
from lobotomy.modeling.nn.lm_head import LMOutputWithLoss
from lobotomy.train.train_module import PatchTrainingConfig
from lobotomy.train.train_module.transformer.train_module import TransformerTrainModule


class MeanCEEvaluator(Evaluator):
    def __init__(self, num_batches: int = 2):
        super().__init__(
            name="fake",
            batches=[{"input_ids": torch.tensor([[1, 2, 3, 4]])} for _ in range(num_batches)],
        )
        self.losses = []

    def update_metrics(self, batch, ce_loss, logits):
        self.losses.append(ce_loss)

    def compute_metrics(self):
        return {"CE loss": torch.cat([loss.flatten() for loss in self.losses]).mean()}

    def reset_metrics(self):
        self.losses = []


def make_trainer(eval_loop_counts):
    eval_batch = MagicMock(
        side_effect=lambda batch, labels=None, num_loops=None: LMOutputWithLoss(
            logits=torch.zeros(1, 3, 4),
            loss=torch.tensor(0.0),
            ce_loss=torch.ones(1, 3),
            z_loss=None,
        )
    )
    train_module = TransformerTrainModule.__new__(TransformerTrainModule)
    train_module.eval_batch = eval_batch
    train_module.model = SimpleNamespace(eval_loop_counts=eval_loop_counts)
    trainer = SimpleNamespace(
        train_module=train_module,
        dp_process_group=None,
        record_metric=MagicMock(),
    )
    return trainer, eval_batch


def recorded_metric_names(trainer):
    return [call.args[0] for call in trainer.record_metric.call_args_list]


def test_perform_eval_sweeps_all_loop_counts():
    trainer, eval_batch = make_trainer([2, 4])
    callback = EvaluatorCallback(evaluators=[MeanCEEvaluator()])
    callback.trainer = trainer

    callback.perform_eval()

    assert [call.kwargs["num_loops"] for call in eval_batch.call_args_list] == [2, 2, 4, 4]
    names = recorded_metric_names(trainer)
    assert "eval/fake/CE loss (2 loops)" in names
    assert "eval/fake/CE loss (4 loops)" in names
    for call in trainer.record_metric.call_args_list:
        if call.args[0] == "eval/fake/CE loss (2 loops)":
            assert call.args[1].item() == 1.0


def test_perform_eval_without_looping():
    trainer, eval_batch = make_trainer(None)
    callback = EvaluatorCallback(evaluators=[MeanCEEvaluator()])
    callback.trainer = trainer

    callback.perform_eval()

    assert [call.kwargs["num_loops"] for call in eval_batch.call_args_list] == [None, None]
    names = recorded_metric_names(trainer)
    assert "eval/fake/CE loss" in names
    assert not any("loops" in name for name in names)


@pytest.mark.parametrize(
    ("step", "hook", "expected"),
    [
        (0, "pre_train", False),
        (2, "post_step", False),
        (3, "post_step", False),
        (4, "post_step", False),
        (5, "post_step", True),
        (6, "post_step", True),
        (7, "post_step", False),
        (4, "pre_train", False),
        (5, "pre_train", True),
        (4, "post_train", False),
        (5, "post_train", True),
    ],
)
def test_evaluations_wait_for_token_training(step, hook, expected):
    trainer, eval_batch = make_trainer(None)
    trainer.global_step = step
    trainer.train_module.patch = PatchTrainingConfig(size=4, patch_steps=4, token_steps=4)
    callback = EvaluatorCallback(
        evaluators=[MeanCEEvaluator()],
        eval_interval=2,
        fixed_steps=[3, 5],
        eval_on_startup=True,
        eval_on_finish=True,
    )
    callback.trainer = trainer
    getattr(callback, hook)()
    if expected:
        assert eval_batch.call_count == 2
        assert "eval/fake/CE loss" in recorded_metric_names(trainer)
    else:
        eval_batch.assert_not_called()
        trainer.record_metric.assert_not_called()


@pytest.mark.parametrize("patch_steps", [0, 4])
def test_patch_only_finish_and_token_only_startup(patch_steps):
    trainer, eval_batch = make_trainer(None)
    trainer.global_step = patch_steps
    trainer.train_module.patch = PatchTrainingConfig(size=4, patch_steps=patch_steps, token_steps=0)
    callback = EvaluatorCallback(
        evaluators=[MeanCEEvaluator()], eval_on_startup=True, eval_on_finish=True
    )
    callback.trainer = trainer
    callback.pre_train()
    callback.post_train()
    assert eval_batch.call_count == (0 if patch_steps else 4)
