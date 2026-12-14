"""Off-policy KL distillation from a frozen teacher on corpus batches.

The student and teacher see the same batch. Teacher logits are detached, and the
objective is a weighted sum of a per-token KL divergence and optional next-token
cross entropy. All full-vocabulary work is chunked over positions so that only one
chunk of logits is materialized at a time.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lobotomy.config import Config, StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.lm_head import LMOutputWithLoss

__all__ = [
    "DistillationConfig",
    "DistillationDirection",
    "DistillationHeadLoss",
    "DistillationLoss",
    "distillation_ce",
    "distillation_kl",
]

#: Memory budget for logits in one distillation loss chunk. A chunk holds student
#: and teacher logits plus their float32 log-probability intermediates.
_LOGIT_CHUNK_BYTES = 256 << 20
_BYTES_PER_LOGIT = 24
_MIN_CHUNK_TOKENS = 128


class DistillationLoss(StrEnum):
    """The token support over which the KL divergence is computed."""

    full_kl = "full_kl"
    """KL over the full vocabulary."""
    topk_kl = "topk_kl"
    """KL over the teacher's top-k tokens, renormalizing both distributions over them."""


class DistillationDirection(StrEnum):
    """The direction of the KL divergence."""

    forward = "forward"
    """KL(teacher || student)."""
    reverse = "reverse"
    """KL(student || teacher)."""


@dataclass
class DistillationConfig(Config):
    """Configure off-policy KL distillation from a frozen teacher.

    The student and teacher logits are scaled by :data:`temperature` before the KL
    term. The optional cross-entropy term uses the unscaled student logits and the
    dataset labels. Both terms are normalized by the same token count as ordinary
    training cross entropy. ``topk_kl`` selects the teacher's top-k tokens and
    renormalizes both teacher and student probabilities over that support.
    """

    loss: DistillationLoss = DistillationLoss.full_kl
    direction: DistillationDirection = DistillationDirection.forward
    top_k: int = 64
    """Number of teacher tokens retained by ``topk_kl``."""
    temperature: float = 1.0
    kl_coef: float = 1.0
    """Weight of the per-token KL term."""
    ce_coef: float = 0.0
    """Weight of the optional per-token cross-entropy term."""

    def __post_init__(self):
        self.loss = DistillationLoss(self.loss)
        self.direction = DistillationDirection(self.direction)
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise OLMoConfigurationError("distillation top_k must be a positive integer")
        for name, value in (
            ("temperature", self.temperature),
            ("kl_coef", self.kl_coef),
            ("ce_coef", self.ce_coef),
        ):
            if not math.isfinite(value):
                raise OLMoConfigurationError(f"distillation {name} must be finite")
        if self.temperature <= 0:
            raise OLMoConfigurationError("distillation temperature must be positive")
        if self.kl_coef <= 0:
            raise OLMoConfigurationError("distillation kl_coef must be positive")
        if self.ce_coef < 0:
            raise OLMoConfigurationError("distillation ce_coef must be nonnegative")


def distillation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    loss: DistillationLoss,
    direction: DistillationDirection,
    top_k: int,
    temperature: float,
) -> torch.Tensor:
    """Per-position KL between temperature-scaled student and detached teacher logits.

    Both inputs have shape ``(..., vocab_size)``. The result has shape ``(...)`` and
    gradients flow only through ``student_logits``.
    """
    student = student_logits.float() / temperature
    teacher = teacher_logits.float() / temperature
    if loss == DistillationLoss.topk_kl:
        k = min(top_k, teacher.shape[-1])
        teacher, indices = torch.topk(teacher, k, dim=-1)
        student = student.gather(-1, indices)
    teacher_logp = F.log_softmax(teacher, dim=-1).detach()
    student_logp = F.log_softmax(student, dim=-1)
    if direction == DistillationDirection.forward:
        return (teacher_logp.exp() * (teacher_logp - student_logp)).sum(-1)
    return (student_logp.exp() * (student_logp - teacher_logp)).sum(-1)


def distillation_ce(
    student_logits: torch.Tensor, labels: torch.Tensor, *, ignore_index: int = -100
) -> torch.Tensor:
    """Per-position next-token cross entropy from unscaled student logits."""
    return F.cross_entropy(
        student_logits.float().reshape(-1, student_logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).reshape(labels.shape)


class DistillationHeadLoss:
    """Chunked objective applied to the student's final pre-head hidden states.

    This is passed to :meth:`Transformer.forward` through its ``hidden_loss``
    argument. It owns the teacher's hidden states for one training micro-batch and
    projects both models through their LM heads one bounded chunk at a time. The
    per-chunk loss is checkpointed so the backward pass recomputes logits instead of
    retaining them.
    """

    def __init__(
        self,
        *,
        student_lm_head: Callable[[torch.Tensor], torch.Tensor],
        teacher_lm_head: Callable[[torch.Tensor], torch.Tensor],
        teacher_hidden: torch.Tensor,
        labels: torch.Tensor,
        config: DistillationConfig,
        ignore_index: int,
        denominator: torch.Tensor | float,
        z_loss_multiplier: float | None,
        vocab_size: int,
    ):
        self.student_lm_head = student_lm_head
        self.teacher_lm_head = teacher_lm_head
        self.teacher_hidden = teacher_hidden
        self.labels = labels
        self.config = config
        self.ignore_index = ignore_index
        self.denominator = denominator
        self.z_loss_multiplier = z_loss_multiplier
        self.vocab_size = vocab_size
        self.kl_loss: torch.Tensor | None = None
        self._chunk_tokens = max(
            _MIN_CHUNK_TOKENS, _LOGIT_CHUNK_BYTES // (max(1, vocab_size) * _BYTES_PER_LOGIT)
        )

    def __call__(self, hidden_states: torch.Tensor) -> LMOutputWithLoss:
        if hidden_states.shape[:2] != self.teacher_hidden.shape[:2]:
            raise ValueError(
                "Student and teacher hidden states must have matching batch and length"
            )
        if self.labels.shape[:2] != hidden_states.shape[:2]:
            raise ValueError("Labels must match the student hidden-state batch and sequence shape")

        student_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        teacher_hidden = self.teacher_hidden.reshape(-1, self.teacher_hidden.shape[-1])
        labels = self.labels.reshape(-1)

        objective_total: torch.Tensor | None = None
        ce_total: torch.Tensor | None = None
        kl_total: torch.Tensor | None = None
        z_total: torch.Tensor | None = None
        for start in range(0, labels.numel(), self._chunk_tokens):
            stop = start + self._chunk_tokens
            label_chunk = labels[start:stop]
            if not bool((label_chunk != self.ignore_index).any()):
                continue
            student_chunk = student_hidden[start:stop]
            teacher_chunk = teacher_hidden[start:stop]
            if torch.is_grad_enabled():
                objective, ce, kl, z = checkpoint(
                    self._chunk_loss,
                    student_chunk,
                    teacher_chunk,
                    label_chunk,
                    use_reentrant=False,
                )
            else:
                objective, ce, kl, z = self._chunk_loss(student_chunk, teacher_chunk, label_chunk)
            objective_total = objective if objective_total is None else objective_total + objective
            ce_total = ce if ce_total is None else ce_total + ce
            kl_total = kl if kl_total is None else kl_total + kl
            z_total = z if z_total is None else z_total + z

        if objective_total is None or ce_total is None or kl_total is None or z_total is None:
            zero = hidden_states.sum() * 0.0
            self.kl_loss = zero.detach()
            return LMOutputWithLoss(
                logits=None,
                loss=zero,
                ce_loss=zero.detach(),
                z_loss=None if self.z_loss_multiplier is None else zero.detach(),
            )

        objective = objective_total / self.denominator
        ce_loss = (ce_total / self.denominator).detach()
        self.kl_loss = (kl_total / self.denominator).detach()
        z_loss = None if self.z_loss_multiplier is None else (z_total / self.denominator).detach()
        return LMOutputWithLoss(logits=None, loss=objective, ce_loss=ce_loss, z_loss=z_loss)

    def _chunk_loss(
        self,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = labels != self.ignore_index
        student_hidden = student_hidden[valid]
        teacher_hidden = teacher_hidden[valid]
        labels = labels[valid]

        student_logits = self.student_lm_head(student_hidden.unsqueeze(0)).squeeze(0)
        with torch.no_grad():
            teacher_logits = self.teacher_lm_head(teacher_hidden.unsqueeze(0)).squeeze(0)

        kl = distillation_kl(
            student_logits,
            teacher_logits,
            loss=self.config.loss,
            direction=self.config.direction,
            top_k=self.config.top_k,
            temperature=self.config.temperature,
        )
        ce = distillation_ce(student_logits, labels, ignore_index=self.ignore_index)
        kl_sum = kl.sum()
        ce_sum = ce.sum()
        if self.z_loss_multiplier is None:
            z_sum = student_logits.float().new_zeros(())
        else:
            log_z = torch.logsumexp(student_logits.float(), dim=-1)
            z_sum = log_z.square().sum() * self.z_loss_multiplier
        objective = self.config.kl_coef * kl_sum + self.config.ce_coef * ce_sum + z_sum
        return objective, ce_sum.detach(), kl_sum.detach(), z_sum.detach()
