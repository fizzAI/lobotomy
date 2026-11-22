"""Move recorded metrics to one device and reduce them across ranks."""

import logging
import math
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import torch
import torch.distributed as dist
import torch.nn.functional as F

from lobotomy.runtime.device import cuda_sync_debug_mode
from lobotomy.runtime.distributed import (
    all_gather_object,
    get_local_tensor,
    get_reduce_divide_factor,
    get_world_size,
    is_distributed,
)
from lobotomy.runtime.tensor import move_to_device

from .common import ReduceType

log = logging.getLogger(__name__)


@torch.no_grad()
def move_metrics(
    source: Dict[int, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[int, Dict[str, torch.Tensor]]:
    # Collate all metrics together, then transfer to device all at once.
    metrics_to_move_list = [
        get_local_tensor(m)
        for step_metrics in source.values()
        for m in step_metrics.values()
        # NOTE: compare device type since 'torch.device("cuda") != torch.device("cuda:0")'
        # even when both point to the same physical device.
        if m.device.type != device.type
    ]
    metrics_to_move: Optional[torch.Tensor] = None
    if metrics_to_move_list:
        # NOTE: this is a known host-device sync (potentially) so we don't need the warning
        with cuda_sync_debug_mode(0):
            metrics_to_move = move_to_device(torch.stack(metrics_to_move_list), device)

    # Collect output with moved tensors.
    target: Dict[int, Dict[str, torch.Tensor]] = OrderedDict()
    idx = 0
    for step, step_metrics in source.items():
        for name, m in step_metrics.items():
            if step not in target:
                target[step] = OrderedDict()
            if metrics_to_move is not None and m.device.type != device.type:
                target[step][name] = metrics_to_move[idx]
                idx += 1
            else:
                target[step][name] = m

    return target


def get_metrics_reduce_type_by_step(
    metrics: Dict[int, Dict[str, torch.Tensor]],
    metrics_reduce_type: Dict[str, Optional[ReduceType]],
    process_group: Optional[dist.ProcessGroup] = None,
) -> Dict[int, Dict[str, Optional[ReduceType]]]:
    all_ranks_metrics_reduce_type = all_gather_object(metrics_reduce_type, group=process_group)

    out: Dict[int, Dict[str, Optional[ReduceType]]] = defaultdict(dict)
    for step in metrics.keys():
        for rank_metrics_reduce_type in all_ranks_metrics_reduce_type:
            for metric_name, reduce_type in rank_metrics_reduce_type.items():
                out[step][metric_name] = reduce_type

    return out


def get_metric_world_sizes_by_step(
    metrics: Dict[int, Dict[str, torch.Tensor]],
    metrics_reduce_type: Dict[str, Optional[ReduceType]],
    process_group: Optional[dist.ProcessGroup] = None,
) -> Dict[int, Dict[str, int]]:
    all_ranks_metrics_reduce_type: List[Dict[str, Optional[ReduceType]]] = all_gather_object(
        metrics_reduce_type, group=process_group
    )

    all_steps_world_sizes: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for step in metrics.keys():
        for rank_metrics_reduce_type in all_ranks_metrics_reduce_type:
            for metric_name in rank_metrics_reduce_type.keys():
                all_steps_world_sizes[step][metric_name] += 1

    return all_steps_world_sizes


def check_metrics_consistent(
    metrics_reduce_type: Dict[str, Optional[ReduceType]],
    process_group: Optional[dist.ProcessGroup] = None,
) -> bool:
    metrics_to_reduce: Set[str] = set(k for k, v in metrics_reduce_type.items() if v is not None)
    all_ranks_metrics_to_reduce = all_gather_object(metrics_to_reduce, group=process_group)
    for rank in range(get_world_size(process_group)):
        if metrics_to_reduce != all_ranks_metrics_to_reduce[rank]:
            return False
    return True


@dataclass
class _MetricPartition:
    """One step's metrics split by how they are combined across ranks."""

    sum_names: List[str] = field(default_factory=list)
    sum_values: List[torch.Tensor] = field(default_factory=list)
    max_names: List[str] = field(default_factory=list)
    max_values: List[torch.Tensor] = field(default_factory=list)
    unreduced: Dict[str, float] = field(default_factory=dict)

    def stacked_sum(self, device: torch.device) -> torch.Tensor:
        return _stack_or_empty(self.sum_values, device)

    def stacked_max(self, device: torch.device) -> torch.Tensor:
        return _stack_or_empty(self.max_values, device)


def _stack_or_empty(values: List[torch.Tensor], device: torch.device) -> torch.Tensor:
    if values:
        return torch.stack(values)
    return torch.tensor([]).to(device=device, non_blocking=True)


def _partition_by_reduce_type(
    step_metrics: Dict[str, torch.Tensor],
    step_reduce_type: Dict[str, Optional[ReduceType]],
    device: torch.device,
    *,
    names: List[str],
) -> _MetricPartition:
    """Sort one step's metrics into sums, maxima, and values that are reported as they are.

    A metric missing on this rank contributes nothing to a mean, sum, L2 norm, or max.
    """
    partition = _MetricPartition()
    for name in names:
        value = step_metrics.get(name)
        reduce_type = step_reduce_type[name]
        if reduce_type in (ReduceType.mean, ReduceType.sum):
            partition.sum_names.append(name)
            partition.sum_values.append(
                move_to_device(torch.tensor(0.0), device) if value is None else value
            )
        elif reduce_type == ReduceType.l2_norm:
            partition.sum_names.append(name)
            partition.sum_values.append(
                move_to_device(torch.tensor(0.0), device) if value is None else value.pow(2)
            )
        elif reduce_type == ReduceType.max:
            partition.max_names.append(name)
            partition.max_values.append(
                move_to_device(torch.tensor(float("-inf")), device) if value is None else value
            )
        elif reduce_type is None:
            if value is not None:
                partition.unreduced[name] = value.item()
        else:
            raise NotImplementedError(f"Unsupported reduce type: {reduce_type}")
    return partition


@torch.no_grad()
def reduce_metrics(
    metrics: Dict[int, Dict[str, torch.Tensor]],
    metrics_reduce_type: Dict[str, Optional[ReduceType]],
    device: torch.device,
    process_group: Optional[dist.ProcessGroup] = None,
    metrics_consistent: bool = True,
) -> Dict[int, Dict[str, float]]:
    metrics = move_metrics(metrics, device)
    out: Dict[int, Dict[str, float]] = defaultdict(dict)

    if not is_distributed():
        for step, step_metrics in metrics.items():
            for name, value in step_metrics.items():
                out[step][name] = value.item()
        return out

    world_size = get_world_size(process_group)
    divide_factor = get_reduce_divide_factor(world_size)
    all_steps_metric_world_sizes: Dict[int, Dict[str, int]] = {}
    all_steps_metrics_reduce_type: Dict[int, Dict[str, Optional[ReduceType]]] = {}
    if not metrics_consistent:
        all_steps_metric_world_sizes = get_metric_world_sizes_by_step(
            metrics,
            metrics_reduce_type,
            process_group=process_group,
        )
        all_steps_metrics_reduce_type = get_metrics_reduce_type_by_step(
            metrics,
            metrics_reduce_type,
            process_group=process_group,
        )

    # Flattened metrics by step and reduce type.
    sum_metric_names: List[List[str]] = []
    sum_metric_values: List[torch.Tensor] = []
    max_metric_names: List[List[str]] = []
    max_metric_values: List[torch.Tensor] = []

    for step in sorted(metrics.keys()):
        step_metrics_reduce_type: Dict[
            str, Optional[ReduceType]
        ] = all_steps_metrics_reduce_type.get(step, metrics_reduce_type)
        partition = _partition_by_reduce_type(
            metrics[step],
            step_metrics_reduce_type,
            device,
            names=sorted(
                all_steps_metric_world_sizes[step].keys()
                if not metrics_consistent
                else metrics[step].keys()
            ),
        )
        for name, value in partition.unreduced.items():
            out[step][name] = value
        sum_metric_names.append(partition.sum_names)
        sum_metric_values.append(partition.stacked_sum(device))
        max_metric_names.append(partition.max_names)
        max_metric_values.append(partition.stacked_max(device))

    max_num_sum_metrics = max(t.numel() for t in sum_metric_values)
    max_num_max_metrics = max(t.numel() for t in max_metric_values)

    all_sum_metrics = torch.stack(
        [F.pad(t, (0, max_num_sum_metrics - t.numel()), value=0.0) for t in sum_metric_values]
    )
    all_max_metrics = torch.stack(
        [F.pad(t, (0, max_num_max_metrics - t.numel()), value=0.0) for t in max_metric_values]
    )
    del sum_metric_values
    del max_metric_values

    all_sum_metrics.div_(divide_factor)

    dist.all_reduce(all_sum_metrics, op=dist.ReduceOp.SUM, group=process_group)
    dist.all_reduce(all_max_metrics, op=dist.ReduceOp.MAX, group=process_group)

    # Transfer to CPU all at once (if not already on CPU).
    all_sum_metrics = all_sum_metrics.cpu()
    all_max_metrics = all_max_metrics.cpu()

    for i, step in enumerate(sorted(metrics.keys())):
        step_metrics_reduce_type = all_steps_metrics_reduce_type.get(step, metrics_reduce_type)
        step_sum_metric_names = sum_metric_names[i]
        step_sum_metric_items = all_sum_metrics[i].tolist()
        step_max_metric_names = max_metric_names[i]
        step_max_metric_items = all_max_metrics[i].tolist()
        for name, item in zip(step_sum_metric_names, step_sum_metric_items):
            item = item * divide_factor
            reduce_type = step_metrics_reduce_type[name]
            if reduce_type == ReduceType.mean:
                item = item / all_steps_metric_world_sizes.get(step, {}).get(name, world_size)
            elif reduce_type == ReduceType.l2_norm:
                item = math.sqrt(item)
            out[step][name] = item
        for name, item in zip(step_max_metric_names, step_max_metric_items):
            out[step][name] = item

    return out
