"""GEM regularization for aligning final hidden states with vocabulary embeddings.

The regularizer forms a per-token target as the expected vocabulary embedding under the
model's top-k predictive distribution, then minimizes the squared distance between the
post-normalization hidden state and that target. The target is treated as fixed during
backpropagation: gradients flow into the hidden state through the alignment loss and into
the vocabulary embeddings through the ordinary cross-entropy term.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from lobotomy.config import Config
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.functional import cross_entropy_loss
from lobotomy.modeling.nn.lm_head import LMHead, LMOutputWithLoss

__all__ = ["GemConfig", "GemHeadLoss", "gem_alignment_loss"]

#: Memory budget for one chunk of GEM logits and gathered embedding targets.
_GEM_CHUNK_BYTES = 256 << 20
#: Logits, their float32 upcast, and top-k probability intermediates.
_BYTES_PER_LOGIT = 16
#: Byte budget for top-k embedding gathers includes a float32 target copy.
_BYTES_PER_EMBEDDING = 8


@dataclass
class GemConfig(Config):
    """Configure GEM embedding-mixture alignment regularization.

    The alignment term is ``coef`` times the mean squared distance between each unmasked
    position's post-normalization hidden state and the expected embedding of its top-k
    predictive distribution. The mixture weights are renormalized over the top-k logits
    and the target is detached from the gradient graph.
    """

    top_k: int = 64
    """Number of highest-logit vocabulary tokens included in the expected embedding."""
    coef: float = 0.1
    """Weight λ of the GEM alignment loss added to cross entropy."""

    def __post_init__(self):
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise OLMoConfigurationError("GEM top_k must be a positive integer")
        if not math.isfinite(self.coef) or self.coef < 0:
            raise OLMoConfigurationError("GEM coef must be finite and non-negative")


def gem_alignment_loss(
    hidden_states: torch.Tensor,
    logits: torch.Tensor,
    embedding: nn.Embedding,
    *,
    top_k: int,
) -> torch.Tensor:
    """Per-position squared distance to the top-k expected embedding target.

    ``hidden_states`` and ``logits`` have shape ``(..., d_model)`` and ``(..., vocab_size)``.
    The result has shape ``(...)`` and is the mean squared error over ``d_model``.
    """
    k = min(top_k, logits.shape[-1])
    with torch.no_grad():
        top_logits, indices = logits.detach().float().topk(k, dim=-1)
        weights = top_logits.softmax(dim=-1)
        target = (weights.unsqueeze(-1) * embedding(indices).float()).sum(-2)
    return (hidden_states.float() - target).square().mean(dim=-1)


class GemHeadLoss:
    """Chunked objective combining next-token cross entropy with GEM regularization.

    This is passed to :meth:`Transformer.forward` through its ``hidden_loss`` argument.
    It owns the LM head projection for one training micro-batch so that each chunk gets
    both the logits needed for the top-k distribution and the post-normalization hidden
    states consumed by the alignment term. Each chunk is checkpointed during training so
    backward recomputes logits instead of retaining them.
    """

    def __init__(
        self,
        *,
        lm_head: LMHead,
        embedding: nn.Embedding,
        labels: torch.Tensor,
        config: GemConfig,
        ignore_index: int,
        denominator: torch.Tensor | float,
        z_loss_multiplier: float | None,
        vocab_size: int,
    ):
        self.lm_head = lm_head
        self.embedding = embedding
        self.labels = labels
        self.config = config
        self.ignore_index = ignore_index
        self.denominator = denominator
        self.z_loss_multiplier = z_loss_multiplier
        self.vocab_size = vocab_size
        self.gem_loss: torch.Tensor | None = None
        d_model = getattr(lm_head, "d_model", 0)
        bytes_per_token = max(
            vocab_size * _BYTES_PER_LOGIT,
            config.top_k * d_model * _BYTES_PER_EMBEDDING,
            1,
        )
        self._chunk_tokens = max(1, _GEM_CHUNK_BYTES // bytes_per_token)

    def __call__(self, hidden_states: torch.Tensor) -> LMOutputWithLoss:
        if self.labels.shape[:2] != hidden_states.shape[:2]:
            raise ValueError("Labels must match the hidden-state batch and sequence shape")

        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        labels = self.labels.reshape(-1)

        objective_total: torch.Tensor | None = None
        ce_total: torch.Tensor | None = None
        gem_total: torch.Tensor | None = None
        z_total: torch.Tensor | None = None
        for start in range(0, labels.numel(), self._chunk_tokens):
            stop = start + self._chunk_tokens
            label_chunk = labels[start:stop]
            if not bool((label_chunk != self.ignore_index).any()):
                continue
            hidden_chunk = hidden[start:stop]
            if torch.is_grad_enabled():
                objective, ce, gem, z = checkpoint(
                    self._chunk_loss,
                    hidden_chunk,
                    label_chunk,
                    use_reentrant=False,
                )
            else:
                objective, ce, gem, z = self._chunk_loss(hidden_chunk, label_chunk)
            objective_total = objective if objective_total is None else objective_total + objective
            ce_total = ce if ce_total is None else ce_total + ce
            gem_total = gem if gem_total is None else gem_total + gem
            z_total = z if z_total is None else z_total + z

        if objective_total is None or ce_total is None or gem_total is None or z_total is None:
            zero = hidden_states.sum() * 0.0
            self.gem_loss = zero.detach()
            return LMOutputWithLoss(
                logits=None,
                loss=zero,
                ce_loss=zero.detach(),
                z_loss=None if self.z_loss_multiplier is None else zero.detach(),
            )

        objective = objective_total / self.denominator
        ce_loss = (ce_total / self.denominator).detach()
        self.gem_loss = (gem_total / self.denominator).detach()
        z_loss = None if self.z_loss_multiplier is None else (z_total / self.denominator).detach()
        return LMOutputWithLoss(logits=None, loss=objective, ce_loss=ce_loss, z_loss=z_loss)

    def _chunk_loss(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = labels != self.ignore_index
        hidden_states = hidden_states[valid]
        labels = labels[valid]

        logits, normalized_hidden = self.lm_head(hidden_states.unsqueeze(0), return_hidden=True)
        logits = logits.squeeze(0)
        normalized_hidden = normalized_hidden.squeeze(0)

        ce_sum, z_sum = cross_entropy_loss(
            logits,
            labels,
            ignore_index=self.ignore_index,
            reduction="sum",
            compute_z_loss=self.z_loss_multiplier is not None,
            z_loss_multiplier=self.z_loss_multiplier or 1e-4,
        )
        if z_sum is None:
            z_sum = ce_sum.new_zeros(())
        gem_sum = gem_alignment_loss(
            normalized_hidden,
            logits,
            self.embedding,
            top_k=self.config.top_k,
        ).sum()
        objective = ce_sum + z_sum + self.config.coef * gem_sum
        return objective, ce_sum.detach(), gem_sum.detach(), z_sum.detach()
