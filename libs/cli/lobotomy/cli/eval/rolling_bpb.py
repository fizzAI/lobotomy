"""Score complete BPB answers that exceed the model's context window."""

import logging
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from lobotomy.runtime.distributed import all_gather_object

log = logging.getLogger(__name__)


class RollingBPBDataset(Dataset):
    """Turn gold-answer samples into overlapping context windows with explicit targets.

    Each continuation token is scored exactly once. Long answers advance by half
    the context length, retaining earlier answer tokens as context. Answers that
    fit use one window, preserving the original prompt truncation behavior.
    """

    metric_type = "bpb"

    def __init__(self, dataset: Any, context_length: int, fixed_length: bool = False):
        if context_length < 1:
            raise ValueError("Rolling BPB evaluation requires a positive context length")
        self.context_length = context_length
        self.fixed_length = fixed_length
        self.pad_token_id = dataset.tokenizer.pad_token_id
        self.samples: list[dict[str, Any]] = []
        for sample in dataset.samples:
            # lobotomy.eval's BPB metric scores continuation 0 only.
            if sample["cont_id"] != 0:
                continue
            context = sample["ctx"]
            continuation = sample["continuation"]
            if not context or not continuation:
                raise ValueError("Rolling BPB evaluation requires non-empty context and answer")
            stride = (
                max(1, context_length // 2)
                if len(continuation) > context_length
                else context_length
            )
            num_windows = math.ceil(len(continuation) / stride)
            for window, start in enumerate(range(0, len(continuation), stride)):
                targets = continuation[start : start + stride]
                prefix = (context + continuation[:start])[-(context_length - len(targets) + 1) :]
                self.samples.append(
                    {
                        "input_ids": torch.tensor(prefix + targets[:-1], dtype=torch.long),
                        "labels": torch.tensor(
                            [-100] * (len(prefix) - 1) + targets, dtype=torch.long
                        ),
                        "metadata": {
                            "doc_id": sample["doc_id"],
                            "window": window,
                            "num_windows": num_windows,
                            "byte_length": sample["cont_byte_len"],
                            "byte_length_no_leading_space": sample[
                                "cont_byte_len_no_leading_space"
                            ],
                        },
                    }
                )
        if not self.samples:
            raise ValueError("Rolling BPB evaluation produced no answer windows")

    def __len__(self) -> int:
        """Return the number of answer windows."""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one window and its original-answer metadata."""
        return self.samples[index]

    @property
    def max_sequence_length(self) -> int:
        """Return the maximum padded input length, bounded by the model context."""
        if self.fixed_length:
            return self.context_length
        longest = max(len(sample["input_ids"]) for sample in self.samples)
        return min(self.context_length, 128 * math.ceil(longest / 128))

    def collate_fn(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        """Pad inputs and explicit labels while preserving window metadata."""
        length = (
            self.context_length
            if self.fixed_length
            else min(
                self.context_length,
                128 * math.ceil(max(len(sample["input_ids"]) for sample in samples) / 128),
            )
        )
        return {
            "input_ids": torch.stack(
                [
                    F.pad(
                        s["input_ids"], (0, length - len(s["input_ids"])), value=self.pad_token_id
                    )
                    for s in samples
                ]
            ),
            "labels": torch.stack(
                [F.pad(s["labels"], (0, length - len(s["labels"])), value=-100) for s in samples]
            ),
            "metadata": [s["metadata"] for s in samples],
        }


class RollingBPBMetric(nn.Module):
    """Sum window losses before normalizing each complete answer by its original bytes.

    Distributed sampler duplicates are removed by document/window ID. Incomplete
    answers from an evaluation duration cap are excluded from the final average.
    """

    def __init__(self, process_group=None):
        super().__init__()
        self.process_group = process_group
        self.register_buffer("_device_anchor", torch.zeros(()), persistent=False)
        self.reset()

    def reset(self) -> None:
        """Clear all window scores."""
        self.scores: dict[tuple[int, int], tuple[float, int, int, int]] = {}

    def update(self, batch: dict[str, Any], ce_loss: torch.Tensor) -> None:
        """Record each window's summed negative log likelihood."""
        losses = ce_loss.detach().double().sum(-1).cpu().tolist()
        for metadata, loss in zip(batch["metadata"], losses, strict=False):
            self.scores[(metadata["doc_id"], metadata["window"])] = (
                loss,
                metadata["num_windows"],
                metadata["byte_length"],
                metadata["byte_length_no_leading_space"],
            )

    def compute(self) -> dict[str, torch.Tensor]:
        """Return original BPB v1/v2 averages over complete answers on all ranks."""
        scores: dict[tuple[int, int], tuple[float, int, int, int]] = {}
        for rank_scores in all_gather_object(self.scores, group=self.process_group):
            for key, value in rank_scores.items():
                scores.setdefault(key, value)
        documents: dict[int, list[tuple[float, int, int, int]]] = {}
        for (doc_id, _), value in scores.items():
            documents.setdefault(doc_id, []).append(value)
        v1, v2 = [], []
        for windows in documents.values():
            _, expected, byte_length, legacy_byte_length = windows[0]
            if len(windows) != expected:
                continue
            loss_bits = sum(window[0] for window in windows) / math.log(2)
            v1.append(
                loss_bits / legacy_byte_length
                if legacy_byte_length
                else (float("inf") if loss_bits else float("nan"))
            )
            v2.append(loss_bits / byte_length)
        if not v1:
            log.warning("No complete BPB answers were scored; increase the evaluation duration")
        return {
            "bpb_v1": torch.tensor(
                sum(v1) / len(v1) if v1 else float("nan"), device=self._device_anchor.device
            ),
            "bpb_v2": torch.tensor(
                sum(v2) / len(v2) if v2 else float("nan"), device=self._device_anchor.device
            ),
        }
