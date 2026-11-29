from typing import Any

import torch

from lobotomy.config import StrEnum

from ..data.utils import get_labels
from ..modeling.metrics import ReduceType

__all__ = [
    "MetricMergeStrategy",
    "ReduceType",
    "get_inputs_for_loss",
    "reshape_inputs_for_loss",
]


class MetricMergeStrategy(StrEnum):
    """
    Determines how duplicate metrics are merged.
    """

    warn = "warn"
    """
    Warn when a duplicate is logged, keeping the current value.
    """

    latest = "latest"
    """
    The latest is used.
    """

    oldest = "oldest"
    """
    The oldest (first logged) is used.
    """

    mean = "mean"
    """
    When a duplicate is logged we take the average with the last value.
    """

    sum = "sum"
    """
    The sum of the duplicates is used.
    """

    max = "max"
    """
    Take the maximum value of the duplicates.
    """

    min = "min"
    """
    Take the minimum value of the duplicates.
    """


def reshape_inputs_for_loss(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # logits_for_loss has shape (B * S, V), and labels_for_loss is (B, S) flattened to (B * S,).
    logits_for_loss = logits.view(-1, logits.size(-1))
    labels_for_loss = labels.view(-1)
    return logits_for_loss, labels_for_loss


def get_inputs_for_loss(
    batch: dict[str, Any], logits: torch.Tensor, label_ignore_index: int = -100
) -> tuple[torch.Tensor, torch.Tensor]:
    return reshape_inputs_for_loss(
        logits, batch.get("labels", get_labels(batch, label_ignore_index=label_ignore_index))
    )
