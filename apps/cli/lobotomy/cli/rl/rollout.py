"""Detached rollout data reused across policy updates."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class RolloutBatch:
    """CPU tensors for complete prompt groups and their frozen training targets.

    ``completion_mask`` and log probabilities align with ``input_ids[:, 1:]``.
    ``group_size`` adjacent sequences belong to the same prompt. No decoded texts
    or reward callables are required to resume optimization.
    OPD's optional ``token_advantages`` and ``teacher_log_probs`` align with the
    completion mask. Scalar ``advantages`` remain the outcome-reward RL targets.
    ``prompt_lengths`` preserves text boundaries even for fully masked completions;
    it is optional for compatibility with older checkpoints.
    """

    input_ids: torch.Tensor
    completion_mask: torch.Tensor
    old_log_probs: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    lengths: torch.Tensor
    truncated: torch.Tensor
    reward_components: dict[str, torch.Tensor]
    group_size: int
    pad_token_id: int
    reference_log_probs: torch.Tensor | None = None
    token_advantages: torch.Tensor | None = None
    teacher_log_probs: torch.Tensor | None = None
    prompt_lengths: torch.Tensor | None = None

    @property
    def num_groups(self) -> int:
        """Number of complete prompt groups."""
        return self.input_ids.shape[0] // self.group_size

    def select_groups(self, indices: Sequence[int]) -> "RolloutBatch":
        """Select groups without changing within-group ordering."""
        rows = torch.tensor(
            [i * self.group_size + j for i in indices for j in range(self.group_size)],
            dtype=torch.long,
            device="cpu",
        )
        data = self.state_dict()
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                data[key] = value[rows]
        data["reward_components"] = {k: v[rows] for k, v in self.reward_components.items()}
        return RolloutBatch(**data)

    def state_dict(self) -> dict[str, Any]:
        """Return only checkpointable CPU tensors and primitive values."""
        return dict(vars(self))

    @classmethod
    def concatenate(cls, batches: list["RolloutBatch"]) -> "RolloutBatch":
        """Combine rollout batches, right-padding their aligned tensors."""
        if not batches:
            raise ValueError("cannot concatenate empty rollouts")
        width = max(b.input_ids.shape[1] for b in batches)
        data = batches[0].state_dict()
        for b in batches:
            if b.group_size != data["group_size"] or b.pad_token_id != data["pad_token_id"]:
                raise ValueError("incompatible rollout groups or padding")
        for key in (
            "input_ids",
            "completion_mask",
            "old_log_probs",
            "reference_log_probs",
            "token_advantages",
            "teacher_log_probs",
        ):
            if any((getattr(b, key) is None) != (data[key] is None) for b in batches):
                raise ValueError(f"incompatible rollout field '{key}'")
            if data[key] is None:
                continue
            target = width if key == "input_ids" else width - 1
            pad = data["pad_token_id"] if key == "input_ids" else 0
            data[key] = torch.cat(
                [
                    F.pad(getattr(b, key), (0, target - getattr(b, key).shape[1]), value=pad)
                    for b in batches
                ]
            )
        for key in ("rewards", "advantages", "lengths", "truncated", "prompt_lengths"):
            if any((getattr(b, key) is None) != (data[key] is None) for b in batches):
                raise ValueError(f"incompatible rollout field '{key}'")
            if data[key] is None:
                continue
            data[key] = torch.cat([getattr(b, key) for b in batches])
        data["reward_components"] = {
            k: torch.cat([b.reward_components[k] for b in batches])
            for k in data["reward_components"]
        }
        return cls(**data)
