"""Dropout rules for masking a branch input.

Masking the input of a linear layer is not free: a mask that preserves the mean still adds
variance, which is what ordinary inverted dropout does, and the added variance is larger the
further the activation is from zero mean. Layers that follow an RMSNorm are exactly such a
non-centered case, because RMSNorm scales by the root mean square without subtracting the
mean. :class:`VariancePreservingDropout` corrects for that, so the masked activation has both
the mean and the variance of the unmasked one.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from lobotomy.config import StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError

from .config import ModuleConfig

__all__ = ["DropoutConfig", "DropoutType", "VariancePreservingDropout"]


class DropoutType(StrEnum):
    """
    An enumeration of the supported dropout rules.
    """

    standard = "standard"
    """
    ➡️ ``torch.nn.Dropout``: inverted dropout, which preserves the mean of its input and
    increases its variance.
    """
    vpad = "vpad"
    """
    ➡️ :class:`VariancePreservingDropout`: an affine correction of the masked activation
    that preserves the mean and the variance of its input.
    """


@dataclass
class DropoutConfig(ModuleConfig):
    """
    A config for building a dropout module.
    """

    name: DropoutType = DropoutType.standard
    """
    The dropout rule.
    """
    p: float = 0.0
    """
    The probability of dropping each element. ``0`` builds a module that returns its input.
    """

    def __post_init__(self):
        if not 0.0 <= self.p < 1.0:
            raise OLMoConfigurationError(f"Dropout probability must be in [0, 1), got {self.p}")

    def build(self) -> nn.Module:
        if self.p == 0.0:
            return nn.Identity()
        if self.name == DropoutType.standard:
            return nn.Dropout(self.p)
        return VariancePreservingDropout(self.p)


class VariancePreservingDropout(nn.Module):
    """
    Variance-Preserving Affine Dropout from https://arxiv.org/abs/2610.04518.

    Inverted dropout multiplies each element by :math:`m_i = b_i / (1 - p)` with
    :math:`b_i \\sim \\mathrm{Bernoulli}(1 - p)`. That leaves the mean of the input alone but
    changes its variance from :math:`\\sigma^2` to
    :math:`(\\sigma^2 + p \\mu^2) / (1 - p)`, where :math:`\\mu` and :math:`\\sigma^2` are the
    per-token mean and variance of the activation. The paper corrects this with an affine map

    .. math::

        z_i = a \\, m_i x_i + c, \\quad
        a = \\sigma \\sqrt{\\frac{1 - p}{\\sigma^2 + p \\mu^2}}, \\quad
        c = \\mu (1 - a),

    which gives :math:`\\mathbb{E}[z_i] = \\mu` and :math:`\\mathrm{Var}[z_i] = \\sigma^2`
    (Proposition 3 of the paper; its eq. (12) writes the same coefficients for an unscaled
    mask, so :math:`\\alpha = a / (1 - p)` and :math:`\\beta = c` there). For a centered,
    unit-variance input this is Alpha Dropout with the dropped value set to zero, which is
    why a non-zero mean, the case RMSNorm produces, is the interesting one.

    The statistics are estimated per token from the token itself, so the correction never
    crosses the sequence dimension and the module is compatible with tensor and sequence
    parallelism. They are computed in float32 and the result is cast back to the input dtype,
    because the correction is only as accurate as the estimated variance.

    Two details follow the paper's own implementation rather than the derivation.
    :math:`c` is detached from autograd by default, so the gradient cannot move a token's
    coordinates by pushing its mean; :math:`a` keeps its gradient. The variance is floored at
    ``eps`` so that a token whose coordinates are all equal, where the derivative of
    :math:`\\sqrt{\\cdot}` diverges, keeps a finite gradient instead of producing ``nan``.

    The module corrects the tensor it is handed, which for a branch input is the whole norm
    output including its elementwise weight. The paper's released implementation instead
    corrects the normalized activation before that weight is applied, so the two differ
    wherever the weight is not all ones; correcting after the weight is what makes the
    preserved moments the moments of the tensor the linear layer actually reads.

    :param p: The probability of dropping each element.
    :param eps: Floors the variance and is added to the variance denominator, so that a token
        whose coordinates are all equal maps to its own mean instead of dividing by zero.
    :param detach_beta: Whether to treat the shift as a constant for autograd. Defaults to
        ``True``, which is what the paper's released runs train with.

    .. warning::
        This is a beta feature! The API is subject to change even with minor and patch
        releases.
    """

    def __init__(self, p: float, eps: float = 1e-6, *, detach_beta: bool = True):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Dropout probability must be in [0, 1), got {p}")
        self.p = p
        self.eps = eps
        self.detach_beta = detach_beta

    def extra_repr(self) -> str:
        return f"p={self.p}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply dropout, correcting the masked result to the moments of the input.

        :param x: The activation, with features on the last dimension.
        """
        if not self.training or self.p == 0.0:
            return x
        with torch.autocast(device_type=x.device.type, enabled=False):
            activation = x.float()
            mean = activation.mean(dim=-1, keepdim=True)
            variance = activation.var(dim=-1, keepdim=True, unbiased=False).clamp_min(self.eps)
            scale = torch.sqrt(
                (1.0 - self.p) * variance / (variance + self.p * mean.square() + self.eps)
            )
            shift = mean * (1.0 - scale)
            if self.detach_beta:
                shift = shift.detach()
            masked = F.dropout(activation, self.p, self.training)
            return (masked * scale + shift).to(x.dtype)
