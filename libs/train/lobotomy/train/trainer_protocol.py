"""Structural interface to the parts of the trainer used by train modules and schedulers."""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch
import torch.distributed as dist

from ..data.data_loader import DataLoaderBase
from ..modeling.metrics import ReduceType
from .common import MetricMergeStrategy

if TYPE_CHECKING:
    from .train_module import TrainModule


@runtime_checkable
class TrainerProtocol(Protocol):
    """The trainer surface consumed by :class:`TrainModule` implementations and schedulers.

    ``lobotomy.cli``'s ``Trainer`` satisfies this protocol without an adapter.
    """

    @property
    def global_step(self) -> int: ...

    @property
    def global_train_tokens_seen(self) -> int: ...

    @property
    def global_batch_size(self) -> int: ...

    @property
    def max_steps(self) -> int | None: ...

    @property
    def max_tokens(self) -> int | None: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def dp_process_group(self) -> dist.ProcessGroup | None: ...

    @property
    def data_loader(self) -> DataLoaderBase: ...

    @property
    def train_module(self) -> "TrainModule": ...

    @property
    def callbacks(self) -> dict[str, object]: ...

    def record_metric(
        self,
        name: str,
        value: float | torch.Tensor,
        reduce_type: ReduceType | None = None,
        namespace: str | None = None,
        merge_strategy: MetricMergeStrategy = MetricMergeStrategy.warn,
    ) -> None: ...

    def record_ce_loss(
        self, value: float | torch.Tensor, reduce_type: ReduceType | None = None
    ) -> None: ...
