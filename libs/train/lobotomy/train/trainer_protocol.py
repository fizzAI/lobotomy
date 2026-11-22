"""Structural interface to the parts of the trainer used by train modules and schedulers."""

from typing import TYPE_CHECKING, Dict, Optional, Protocol, Union, runtime_checkable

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
    def max_steps(self) -> Optional[int]: ...

    @property
    def max_tokens(self) -> Optional[int]: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def dp_process_group(self) -> Optional[dist.ProcessGroup]: ...

    @property
    def data_loader(self) -> DataLoaderBase: ...

    @property
    def train_module(self) -> "TrainModule": ...

    @property
    def callbacks(self) -> Dict[str, object]: ...

    def record_metric(
        self,
        name: str,
        value: Union[float, torch.Tensor],
        reduce_type: Optional[ReduceType] = None,
        namespace: Optional[str] = None,
        merge_strategy: MetricMergeStrategy = MetricMergeStrategy.warn,
    ) -> None: ...

    def record_ce_loss(
        self, value: Union[float, torch.Tensor], reduce_type: Optional[ReduceType] = None
    ) -> None: ...
