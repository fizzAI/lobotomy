"""The scalar learning-rate tuner from Mechanic, Algorithm 1.

Reference: https://arxiv.org/abs/2306.00144. The maximum tracks the magnitude
of the inner product, as in the authors' implementations. An epsilon floor
bootstraps the first nonzero scale when the initial displacement is zero.
"""

from __future__ import annotations

import torch

DEFAULT_MECHANIC_BETAS = (0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999)


@torch.no_grad()
def mechanic_tuner_step(
    inner_product: torch.Tensor,
    *,
    betas: torch.Tensor,
    s_init: float,
    eps: float,
    max_product: torch.Tensor,
    sum_squared_products: torch.Tensor,
    reward: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Advance the tuner in place and return its summed scale.

    ``inner_product`` uses the displacement *before* the current base update.
    Each vector has one entry per beta. The initial wealth is shared across
    the tuners; ``s_init`` is the initial total scale, rather than each entry.
    The reward is clamped as in Algorithm 1; no later reward-clipping variant
    is applied.
    """
    max_product.copy_(torch.maximum(betas * max_product, inner_product.abs() + eps))
    sum_squared_products.mul_(betas.square()).add_(inner_product.square())
    reward.mul_(betas).sub_(scale * inner_product).clamp_(min=0)
    wealth = max_product * (s_init / betas.numel()) + reward
    scale.copy_(wealth / (sum_squared_products.sqrt() + eps))
    return scale.sum()
