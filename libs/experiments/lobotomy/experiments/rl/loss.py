"""Group-relative policy objectives, independent of generation and trainer state.

Each algorithm has its own loss function so it can be read and modified in isolation.
``policy_loss`` dispatches to them and exists for callers that select the algorithm
from configuration.
"""

import torch

from lobotomy.config import StrEnum


class RLAlgorithm(StrEnum):
    """Supported group-relative and token-feedback policy objectives."""

    grpo = "grpo"
    gspo = "gspo"
    dapo = "dapo"
    opd = "opd"


def group_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Center and scale each prompt group, using population standard deviation."""
    grouped = rewards.float().reshape(-1, group_size)
    centered = grouped - grouped.mean(dim=-1, keepdim=True)
    return (centered / (grouped.std(dim=-1, correction=0, keepdim=True) + 1e-6)).flatten()


def _sampled_kl(
    log_probs: torch.Tensor, reference_log_probs: torch.Tensor | None, mask: torch.Tensor
) -> torch.Tensor:
    """Per-token sampled reference KL (k3 estimator), finite at masked positions."""
    if reference_log_probs is None:
        raise ValueError("reference_log_probs required when kl_coef > 0")
    ref_delta = torch.where(mask, reference_log_probs.detach().float() - log_probs, 0.0)
    return ref_delta.exp() - ref_delta - 1.0


def grpo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_low: float,
    clip_high: float,
    denominator: torch.Tensor | None = None,
    reference_log_probs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Clipped per-token importance ratios, averaged within each sequence (GRPO).

    :param advantages: One sequence advantage per row.
    :param denominator: Eligible sequences across the entire optimizer update,
        including other microbatches; defaults to this batch's eligible sequences.
    :returns: Loss and detached scalar sums, normalized by the same denominator.
    """
    log_probs = log_probs.float()
    mask = mask.bool()
    lengths = mask.sum(dim=-1)
    eligible = lengths > 0
    safe_lengths = lengths.clamp_min(1)
    # Mask *before* exponentiation so arbitrary padding never creates NaNs.
    delta = torch.where(mask, log_probs - old_log_probs.detach().float(), 0.0)
    ratio = delta.exp()
    clipped = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
    advantage = advantages.detach().float().unsqueeze(-1)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    pg_sum = -((surrogate * mask).sum(dim=-1) / safe_lengths).sum()
    kl_sum = log_probs.new_zeros(())
    if kl_coef:
        kl = _sampled_kl(log_probs, reference_log_probs, mask)
        kl_sum = ((kl * mask).sum(dim=-1) / safe_lengths).sum()
    if denominator is None:
        denominator = eligible.sum()
    denominator = denominator.clamp_min(1)
    loss = (pg_sum + kl_coef * kl_sum) / denominator
    metrics = {
        "policy loss": (pg_sum / denominator).detach(),
        "KL": (kl_sum / denominator).detach(),
        "clipped count": ((ratio != clipped) & mask).sum().detach(),
        "ratio count": mask.sum().detach(),
    }
    return loss, metrics


def gspo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_low: float,
    clip_high: float,
    denominator: torch.Tensor | None = None,
    reference_log_probs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Clipped sequence-level importance ratios (GSPO).

    The ratio is the geometric mean of the per-token ratios, so clipping applies
    to whole sequences rather than individual tokens.

    :param advantages: One sequence advantage per row.
    :param denominator: Eligible sequences across the entire optimizer update,
        including other microbatches; defaults to this batch's eligible sequences.
    :returns: Loss and detached scalar sums, normalized by the same denominator.
    """
    log_probs = log_probs.float()
    mask = mask.bool()
    lengths = mask.sum(dim=-1)
    eligible = lengths > 0
    safe_lengths = lengths.clamp_min(1)
    # Mask *before* exponentiation so arbitrary padding never creates NaNs.
    delta = torch.where(mask, log_probs - old_log_probs.detach().float(), 0.0)
    ratio = (delta.sum(dim=-1) / safe_lengths).exp()
    clipped = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
    advantage = advantages.detach().float()
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    pg_sum = -(surrogate * eligible).sum()
    kl_sum = log_probs.new_zeros(())
    if kl_coef:
        kl = _sampled_kl(log_probs, reference_log_probs, mask)
        kl_sum = ((kl * mask).sum(dim=-1) / safe_lengths).sum()
    if denominator is None:
        denominator = eligible.sum()
    denominator = denominator.clamp_min(1)
    loss = (pg_sum + kl_coef * kl_sum) / denominator
    metrics = {
        "policy loss": (pg_sum / denominator).detach(),
        "KL": (kl_sum / denominator).detach(),
        "clipped count": ((ratio != clipped) & eligible).sum().detach(),
        "ratio count": eligible.sum().detach(),
    }
    return loss, metrics


def dapo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_low: float,
    clip_high: float,
    denominator: torch.Tensor | None = None,
    reference_log_probs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Clipped per-token importance ratios, summed over all valid tokens (DAPO).

    :param advantages: One sequence advantage per row.
    :param denominator: Total valid tokens across the entire optimizer update,
        including other microbatches; defaults to this batch's valid tokens.
    :returns: Loss and detached scalar sums, normalized by the same denominator.
    """
    log_probs = log_probs.float()
    mask = mask.bool()
    # Mask *before* exponentiation so arbitrary padding never creates NaNs.
    delta = torch.where(mask, log_probs - old_log_probs.detach().float(), 0.0)
    ratio = delta.exp()
    clipped = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
    advantage = advantages.detach().float().unsqueeze(-1)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    pg_sum = -(surrogate * mask).sum()
    kl_sum = log_probs.new_zeros(())
    if kl_coef:
        kl = _sampled_kl(log_probs, reference_log_probs, mask)
        kl_sum = (kl * mask).sum()
    if denominator is None:
        denominator = mask.sum()
    denominator = denominator.clamp_min(1)
    loss = (pg_sum + kl_coef * kl_sum) / denominator
    metrics = {
        "policy loss": (pg_sum / denominator).detach(),
        "KL": (kl_sum / denominator).detach(),
        "clipped count": ((ratio != clipped) & mask).sum().detach(),
        "ratio count": mask.sum().detach(),
    }
    return loss, metrics


def opd_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    denominator: torch.Tensor | None = None,
    reference_log_probs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unclipped per-token importance sampling with per-token advantages (OPD).

    :param advantages: Per-token advantages, shaped like ``log_probs``.
    :param denominator: Total valid tokens across the entire optimizer update,
        including other microbatches; defaults to this batch's valid tokens.
    :returns: Loss and detached scalar sums, normalized by the same denominator.
    """
    log_probs = log_probs.float()
    mask = mask.bool()
    if advantages.shape != log_probs.shape:
        raise ValueError("OPD advantages must align with per-token log probabilities")
    # Mask *before* exponentiation so arbitrary padding never creates NaNs.
    delta = torch.where(mask, log_probs - old_log_probs.detach().float(), 0.0)
    ratio = delta.exp()
    advantage = torch.where(mask, advantages.detach().float(), 0.0)
    pg_sum = -(ratio * advantage).sum()
    kl_sum = log_probs.new_zeros(())
    if kl_coef:
        kl = _sampled_kl(log_probs, reference_log_probs, mask)
        kl_sum = (kl * mask).sum()
    if denominator is None:
        denominator = mask.sum()
    denominator = denominator.clamp_min(1)
    loss = (pg_sum + kl_coef * kl_sum) / denominator
    metrics = {
        "policy loss": (pg_sum / denominator).detach(),
        "KL": (kl_sum / denominator).detach(),
        "clipped count": log_probs.new_zeros(()),
        "ratio count": mask.sum().detach(),
    }
    return loss, metrics


def policy_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    algorithm: RLAlgorithm,
    clip_low: float,
    clip_high: float,
    denominator: torch.Tensor | None = None,
    reference_log_probs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Dispatch to the loss function for ``algorithm``.

    :param denominator: Total valid tokens (DAPO/OPD) or eligible sequences (GRPO/GSPO)
        across the entire optimizer update, including other microbatches.
    :param advantages: Sequence advantages for GRPO/GSPO/DAPO; aligned per-token
        advantages for OPD.
    :param clip_low: Ignored by OPD, which is unclipped.
    :param clip_high: Ignored by OPD, which is unclipped.
    :returns: Loss and detached scalar sums, normalized by the same denominator.
    """
    algorithm = RLAlgorithm(algorithm)
    if algorithm == RLAlgorithm.opd:
        return opd_loss(
            log_probs,
            old_log_probs,
            advantages,
            mask,
            denominator=denominator,
            reference_log_probs=reference_log_probs,
            kl_coef=kl_coef,
        )
    loss_fn = {
        RLAlgorithm.grpo: grpo_loss,
        RLAlgorithm.gspo: gspo_loss,
        RLAlgorithm.dapo: dapo_loss,
    }[algorithm]
    return loss_fn(
        log_probs,
        old_log_probs,
        advantages,
        mask,
        clip_low=clip_low,
        clip_high=clip_high,
        denominator=denominator,
        reference_log_probs=reference_log_probs,
        kl_coef=kl_coef,
    )


def overlong_penalty(lengths: torch.Tensor, max_length: int, buffer: int) -> torch.Tensor:
    """Linearly penalize the final ``buffer`` tokens of the completion budget."""
    if not 0 < buffer <= max_length:
        raise ValueError("overlong buffer must lie between 1 and max_length")
    return ((max_length - buffer - lengths.float()) / buffer).clamp(-1.0, 0.0)
