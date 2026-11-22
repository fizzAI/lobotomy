from unittest.mock import MagicMock

import pytest
import torch
from prejac import MechanicOptimizer, ScheduleFreePlusOptimizer

from lobotomy.train.common import MetricMergeStrategy
from lobotomy.train.train_module.transformer import (
    TransformerPipelineTrainModule,
    TransformerTrainModule,
)


def _schedule_free_plus_optimizer(metrics: dict[str, float]) -> MagicMock:
    optim = MagicMock(spec=ScheduleFreePlusOptimizer)
    optim.polyak_metrics.return_value = metrics
    return optim


@pytest.mark.parametrize("pipeline", [False, True])
def test_transformer_train_module_records_mechanic_scale(pipeline):
    module_class = TransformerPipelineTrainModule if pipeline else TransformerTrainModule
    module = object.__new__(module_class)
    trainer = MagicMock(max_steps=10)
    module._trainer = trainer
    optim = MagicMock(spec=MechanicOptimizer)
    optim.scale = 0.02
    module.max_grad_norm = None
    module.scheduler = None
    if pipeline:
        module.optimizers = [optim]
        module.model_parts = [MagicMock()]
    else:
        module.optim = optim
        module.model = MagicMock()
        module.sfplus_diagnostics_interval = 0

    module.optim_step()

    optim.step.assert_called_once_with()
    trainer.record_metric.assert_any_call(
        "mechanic scale",
        0.02,
        reduce_type=None,
        namespace="optim",
        merge_strategy=MetricMergeStrategy.latest if pipeline else MetricMergeStrategy.warn,
    )


def test_transformer_train_module_records_prejac_schedule_free_metrics():
    module = object.__new__(TransformerTrainModule)
    module.sfplus_diagnostics_interval = 0
    module.patch = None
    trainer = MagicMock(max_steps=10)
    module._trainer = trainer
    optim = _schedule_free_plus_optimizer(
        {
            "polyak alpha": 0.1,
            "polyak eta": 0.2,
            "polyak eta unclipped": 0.3,
        }
    )
    module.optim = optim
    module.max_grad_norm = None
    module.scheduler = None
    module.model = MagicMock()

    module.optim_step()

    optim.polyak_metrics.assert_called_once_with()
    for metric_name, metric_value in optim.polyak_metrics.return_value.items():
        trainer.record_metric.assert_any_call(
            metric_name,
            metric_value,
            reduce_type=None,
            namespace="optim",
            merge_strategy=MetricMergeStrategy.warn,
        )


def test_transformer_pipeline_train_module_records_prejac_schedule_free_metrics():
    module = object.__new__(TransformerPipelineTrainModule)
    trainer = MagicMock(max_steps=10)
    module._trainer = trainer
    optim = _schedule_free_plus_optimizer(
        {
            "polyak alpha": 0.1,
            "polyak eta": 0.2,
            "polyak directional derivative": 0.3,
        }
    )
    module.optimizers = [optim]
    module.max_grad_norm = None
    module.scheduler = None
    module.model_parts = [MagicMock()]

    module.optim_step()

    optim.polyak_metrics.assert_called_once_with()
    for metric_name, metric_value in optim.polyak_metrics.return_value.items():
        trainer.record_metric.assert_any_call(
            metric_name,
            metric_value,
            reduce_type=None,
            namespace="optim",
            merge_strategy=MetricMergeStrategy.latest,
        )


def test_transformer_train_module_reports_gradient_clip_scale_to_polyak_optimizer():
    module = object.__new__(TransformerTrainModule)
    module.sfplus_diagnostics_interval = 0
    module.patch = None
    trainer = MagicMock(max_steps=10)
    module._trainer = trainer
    optim = _schedule_free_plus_optimizer({})
    seen_scales = []
    optim.step.side_effect = lambda: seen_scales.append(optim.latest_gradient_scale)
    module.optim = optim
    module.max_grad_norm = 1.0
    module.scheduler = None
    module.model = MagicMock()
    module._clip_grad_norm = MagicMock(return_value=torch.tensor(4.0))

    module.optim_step()

    assert seen_scales == [pytest.approx(1.0 / (4.0 + 1e-6))]


def test_pipeline_train_module_reports_gradient_clip_scale_to_polyak_optimizer():
    module = object.__new__(TransformerPipelineTrainModule)
    trainer = MagicMock(max_steps=10)
    module._trainer = trainer
    optim = _schedule_free_plus_optimizer({})
    seen_scales = []
    optim.step.side_effect = lambda: seen_scales.append(optim.latest_gradient_scale)
    module.optimizers = [optim]
    module.max_grad_norm = 1.0
    module.scheduler = None
    module.model_parts = [MagicMock()]
    module._clip_grad_norm = MagicMock(return_value=torch.tensor(4.0))

    module.optim_step()

    assert seen_scales == [pytest.approx(1.0 / (4.0 + 1e-6))]


def test_sampled_diagnostics_and_prediction_probe_preserve_training():
    from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
    from lobotomy.modeling.nn.transformer import TransformerConfig
    from lobotomy.train.optim import ScheduleFreePlusAdamWConfig
    from lobotomy.train.train_module.transformer import TransformerTrainModuleConfig

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    module_config = TransformerTrainModuleConfig(
        rank_microbatch_size=16,
        max_sequence_length=8,
        optim=ScheduleFreePlusAdamWConfig(lr=0.01, sigma_factor=99999999),
        max_grad_norm=1.0,
        sfplus_diagnostics_interval=2,
        sfplus_diagnostics_prediction_tokens=4,
    )
    module = module_config.build(config.build(init_device="meta"), device=torch.device("cpu"))
    module_config.sfplus_diagnostics_interval = 0
    module_config.sfplus_diagnostics_prediction_tokens = 0
    control = module_config.build(config.build(init_device="meta"), device=torch.device("cpu"))
    trainer, other_trainer = MagicMock(max_steps=10), MagicMock(max_steps=10)
    module._trainer, control._trainer = trainer, other_trainer
    batch = {"input_ids": torch.arange(16).reshape(2, 8)}
    for step in [1, 2, 3]:
        trainer.global_step = other_trainer.global_step = step
        for m in [module, control]:
            m.zero_grads()
            m.train_batch({k: v.clone() for k, v in batch.items()})
        rng = torch.get_rng_state().clone()
        module.optim_step()
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        control.optim_step()
        for p, q in zip(module.model.parameters(), control.model.parameters(), strict=False):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        assert module.model.training
        assert module.optim.train_mode
        assert module._sfplus_probe_input is None
    calls = [
        c
        for c in trainer.record_metric.call_args_list
        if c.kwargs.get("namespace") == "optim/sfplus"
    ]
    names = [c.args[0] for c in calls]
    assert names.count("denominator/quadratic") == 1
    assert names.count("movement/y/angle_deg") == 1
    assert names.count("prediction/kl_before_after") == 1
