from unittest.mock import MagicMock

from lobotomy.optimizer import MechanicOptimizer
from lobotomy.train.common import MetricMergeStrategy
from lobotomy.train.train_module.transformer import (
    TransformerTrainModule,
)


def test_transformer_train_module_records_mechanic_scale():
    module = object.__new__(TransformerTrainModule)
    trainer = MagicMock(max_steps=10)
    module._trainer = trainer
    optim = MagicMock(spec=MechanicOptimizer)
    optim.scale = 0.02
    module.max_grad_norm = None
    module.scheduler = None
    module.optim = optim
    module.model = MagicMock()

    module.optim_step()

    optim.step.assert_called_once_with()
    trainer.record_metric.assert_any_call(
        "mechanic scale",
        0.02,
        reduce_type=None,
        namespace="optim",
        merge_strategy=MetricMergeStrategy.warn,
    )
