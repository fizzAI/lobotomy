"""Inspect sampled policy trajectories without running extra inference."""

import logging
from dataclasses import dataclass
from typing import Any

from lobotomy.cli.callbacks import Callback, WandBCallback

from .rollout import RolloutBatch
from .train_module import RLTrainModule

log = logging.getLogger(__name__)


@dataclass
class RolloutLoggerCallback(Callback):
    """Log training prompts and student completions to the console and W&B.

    Logs on step 1 and every ``interval`` optimizer steps. ``num_samples`` limits
    sequences per snapshot; setting it or ``interval`` to zero disables logging.
    Text comes from the RL train module's tokenizer, with special tokens visible.
    Samples precede the current optimizer update and may be reused across updates.
    W&B receives ``rl/rollouts`` tables when an enabled :class:`WandBCallback` is
    attached. Console text is bounded by ``max_console_chars`` per field; tables
    retain the full text. No additional generation or model scoring is performed.
    """

    interval: int = 10
    num_samples: int = 2
    console: bool = True
    wandb: bool = True
    max_console_chars: int = 2000

    def __post_init__(self):
        if min(self.interval, self.num_samples, self.max_console_chars) < 0:
            raise ValueError("rollout logging limits must be nonnegative")

    def pre_step(self, batch: dict[str, Any]):
        """Decode a bounded selection of the rollout about to be optimized."""
        if (
            not self.interval
            or not self.num_samples
            or (self.step != 1 and self.step % self.interval)
            or not isinstance(rollout := batch.get("rollout"), RolloutBatch)
        ):
            return
        wandb_callbacks = [
            cb
            for cb in self.trainer.callbacks.values()
            if isinstance(cb, WandBCallback) and cb.enabled and self.wandb
        ]
        if not self.console and not wandb_callbacks:
            return
        module = self.trainer.train_module
        if not isinstance(module, RLTrainModule):
            raise TypeError("RolloutLoggerCallback requires an RLTrainModule")
        tokenizer = module.tokenizer
        records = []
        for i in range(min(self.num_samples, rollout.input_ids.shape[0])):
            if rollout.prompt_lengths is not None:
                prompt_length = int(rollout.prompt_lengths[i])
            else:
                # Older checkpoints did not store explicit prompt lengths. Fully
                # masked completions have no recoverable boundary in that format.
                eligible = rollout.completion_mask[i].nonzero().flatten()
                if not eligible.numel():
                    continue
                prompt_length = int(eligible[0]) + 1
            length = int(rollout.lengths[i])
            start, end = prompt_length - 1, prompt_length + length - 1
            ids = rollout.input_ids[i]
            student_logp = float(rollout.old_log_probs[i, start:end].mean())
            teacher_logp = (
                None
                if rollout.teacher_log_probs is None
                or not rollout.completion_mask[i, start:end].all()
                else float(rollout.teacher_log_probs[i, start:end].mean())
            )
            record: dict[str, Any] = {
                "step": self.step,
                "group": i // rollout.group_size,
                "sample": i % rollout.group_size,
                "prompt": tokenizer.decode(ids[:prompt_length].tolist(), skip_special_tokens=False),
                "completion": tokenizer.decode(
                    ids[prompt_length : prompt_length + length].tolist(), skip_special_tokens=False
                ),
                "reward": float(rollout.rewards[i]),
                "completion_tokens": length,
                "truncated": bool(rollout.truncated[i]),
                "student_logp": student_logp,
                "teacher_logp": teacher_logp,
                "sampled_reverse_kl": (
                    None if teacher_logp is None else student_logp - teacher_logp
                ),
            }
            records.append(record)
            if self.console:
                log.info(
                    "[step=%d] Rollout group=%d sample=%d reward=%.4f tokens=%d truncated=%s "
                    "student_logp=%.4f teacher_logp=%s sampled_reverse_kl=%s\n"
                    "Prompt:\n%s\nStudent completion:\n%s",
                    self.step,
                    record["group"],
                    record["sample"],
                    record["reward"],
                    length,
                    record["truncated"],
                    student_logp,
                    teacher_logp,
                    record["sampled_reverse_kl"],
                    self._preview(record["prompt"]),
                    self._preview(record["completion"]),
                )
        if records:
            for cb in wandb_callbacks:
                cb.log_table(
                    self.step,
                    "rl/rollouts",
                    list(records[0]),
                    [list(record.values()) for record in records],
                )

    def _preview(self, text: str) -> str:
        limit = self.max_console_chars
        return text if len(text) <= limit else text[:limit] + " … [clipped for console]"
