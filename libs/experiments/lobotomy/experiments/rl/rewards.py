"""Runtime reward interfaces for outcome-based reinforcement learning."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch


class RewardTokenizer(Protocol):
    """The decoding interface needed by reward functions."""

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        """Decode an unpadded sequence of token IDs."""
        ...


@dataclass
class RewardBatch:
    """Aligned completion records passed to a batched reward function.

    Each prompt and its metadata occur once per sampled completion. Token sequences
    are unpadded; completion IDs include their terminating token, when present.
    Termination reasons are ``eos``, ``stop``, or ``length``.
    """

    prompts: list[str]
    completions: list[str]
    prompt_ids: list[list[int]]
    completion_ids: list[list[int]]
    metadata: list[dict[str, Any]]
    group_ids: list[int]
    termination_reasons: list[str]


@dataclass
class RewardSpec:
    """A named, weighted runtime reward function.

    :param fn: Return one finite scalar per completion. Tensor results are detached.
    :param weight: Weight applied before within-group advantage normalization.
    """

    name: str
    fn: Callable[[RewardBatch], Sequence[float] | torch.Tensor]
    weight: float = 1.0


def evaluate_rewards(specs: Sequence[RewardSpec], batch: RewardBatch) -> dict[str, torch.Tensor]:
    """Evaluate rewards on CPU, annotating failures with the reward's name."""
    results = {}
    for spec in specs:
        try:
            results[spec.name] = _evaluate_reward(spec, batch)
        except Exception as exc:
            raise RuntimeError(f"Reward '{spec.name}' failed: {exc}") from exc
    return results


def _evaluate_reward(spec: RewardSpec, batch: RewardBatch) -> torch.Tensor:
    """Compute one reward's scores, rejecting the shapes and values a batch cannot use."""
    values = torch.as_tensor(spec.fn(batch), dtype=torch.float32, device="cpu").detach()
    if values.shape != (len(batch.completions),):
        raise ValueError(f"expected {len(batch.completions)} scores, got {values.shape}")
    if not torch.isfinite(values).all():
        raise ValueError("scores must be finite")
    return values
