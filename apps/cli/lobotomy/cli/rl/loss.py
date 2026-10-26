"""Group-relative policy objectives, independent of generation and trainer state."""

import torch

from lobotomy.modeling.config import StrEnum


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
    """Compute a policy surrogate and optional sampled reference KL.

    :param denominator: Total valid tokens (DAPO/OPD) or eligible sequences (GRPO/GSPO)
        across the entire optimizer update, including other microbatches.
    :param advantages: Sequence advantages for GRPO/GSPO/DAPO; aligned per-token
        advantages for OPD. OPD uses unclipped importance sampling.
    :returns: Loss and detached scalar sums, normalized by the same denominator.
    """
    log_probs = log_probs.float()
    mask = mask.bool()
    lengths = mask.sum(dim=-1)
    eligible = lengths > 0
    safe_lengths = lengths.clamp_min(1)
    # Mask *before* exponentiation so arbitrary padding never creates NaNs.
    delta = torch.where(mask, log_probs - old_log_probs.detach().float(), 0.0)
    if algorithm == RLAlgorithm.gspo:
        ratio = (delta.sum(dim=-1) / safe_lengths).exp()
        advantage = advantages.detach().float()
        active = eligible
    else:
        ratio = delta.exp()
        if algorithm == RLAlgorithm.opd:
            if advantages.shape != log_probs.shape:
                raise ValueError("OPD advantages must align with per-token log probabilities")
            advantage = torch.where(mask, advantages.detach().float(), 0.0)
        else:
            advantage = advantages.detach().float().unsqueeze(-1)
        active = mask
    clipped = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
    surrogate = (
        ratio * advantage
        if algorithm == RLAlgorithm.opd
        else torch.minimum(ratio * advantage, clipped * advantage)
    )
    if algorithm == RLAlgorithm.gspo:
        pg_sum = -(surrogate * eligible).sum()
    elif algorithm == RLAlgorithm.grpo:
        pg_sum = -((surrogate * mask).sum(dim=-1) / safe_lengths).sum()
    else:
        pg_sum = -(surrogate * mask).sum()
    if denominator is None:
        denominator = (
            mask.sum() if algorithm in (RLAlgorithm.dapo, RLAlgorithm.opd) else eligible.sum()
        )
    denominator = denominator.clamp_min(1)
    kl_sum = torch.where(mask, log_probs, 0.0).sum() * 0.0
    if kl_coef:
        if reference_log_probs is None:
            raise ValueError("reference_log_probs required when kl_coef > 0")
        ref_delta = torch.where(mask, reference_log_probs.detach().float() - log_probs, 0.0)
        kl = ref_delta.exp() - ref_delta - 1.0
        if algorithm in (RLAlgorithm.dapo, RLAlgorithm.opd):
            kl_sum = (kl * mask).sum()
        else:
            kl_sum = ((kl * mask).sum(dim=-1) / safe_lengths).sum()
    loss = (pg_sum + kl_coef * kl_sum) / denominator
    metrics = {
        "policy loss": (pg_sum / denominator).detach(),
        "KL": (kl_sum / denominator).detach(),
        "clipped count": (
            torch.zeros((), device=log_probs.device)
            if algorithm == RLAlgorithm.opd
            else ((ratio != clipped) & active).sum().detach()
        ),
        "ratio count": active.sum().detach(),
    }
    return loss, metrics


def overlong_penalty(lengths: torch.Tensor, max_length: int, buffer: int) -> torch.Tensor:
    """Linearly penalize the final ``buffer`` tokens of the completion budget."""
    if not 0 < buffer <= max_length:
        raise ValueError("overlong buffer must lie between 1 and max_length")
    return ((max_length - buffer - lengths.float()) / buffer).clamp(-1.0, 0.0)
