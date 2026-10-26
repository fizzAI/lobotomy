"""Residual gating across loop iterations for looped transformers."""

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from lobotomy.modeling.config import Registrable
from lobotomy.modeling.exceptions import OLMoConfigurationError

from ..config import ModuleConfig
from .init import _apply_init


class LoopResidualGate(nn.Module):
    """
    Base class for gating what each loop iteration writes into the residual stream of a
    looped transformer. See :class:`LoopResidualGateConfig` for implementations.
    """

    def start(self, h: torch.Tensor) -> torch.Tensor:
        """
        Initialize any cross-iteration state from the residual entering the first loop
        iteration.

        :param h: The residual entering the first loop iteration.
        """
        return h

    def step(self, h_prev: torch.Tensor, h_body: torch.Tensor) -> torch.Tensor:
        """
        Combine the residual entering a loop iteration with the loop body's output.

        :param h_prev: The residual entering the loop iteration.
        :param h_body: The output of the loop body for the same iteration.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """Release any cross-iteration state. Called after every forward pass."""
        pass

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        """Initialize the gate parameters."""
        raise NotImplementedError


class InfiLoopResidualGate(LoopResidualGate):
    """
    The loop-native residual connection from https://arxiv.org/abs/2610.11570 (InfiLoop).

    Every residual the gate sees (the residual entering the first loop iteration and each
    loop body's output after that) enters a running aggregate weighted by a learned
    content-based score

    .. math::

        s(x) = \\exp(\\mathrm{clamp}(w^{\\top} \\mathrm{rmsnorm}(x), -c, c))

    and decayed by a learned :math:`\\beta \\in (0, 1)`. The aggregate returned after
    iteration :math:`t` is

    .. math::

        \\frac{\\sum_{i \\le t} \\beta^{t-i} s(x_i) x_i}
              {\\sum_{i \\le t} \\beta^{t-i} s(x_i)},

    which is exactly attention over all previous residuals with logits
    :math:`\\log s(x_i) + (t-i) \\log \\beta`, computed exactly with state that stays
    constant as the loop count grows. Scores and accumulators are computed in float32.

    :param d_model: The model dimensionality.
    :param beta_init: The initial decay applied to the aggregate at each update.
    :param eps: The epsilon of the RMS normalization inside the score.
    :param clamp: The clamp applied to the score logits before exponentiation.
    """

    def __init__(
        self,
        d_model: int,
        beta_init: float = 0.55,
        eps: float = 1e-6,
        clamp: float = 8.0,
        init_device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        InfiLoopResidualGateConfig(beta_init=beta_init, eps=eps, clamp=clamp)
        self.beta_init = beta_init
        self.eps = eps
        self.clamp = clamp
        self.score_weight = nn.Parameter(torch.zeros(d_model, device=init_device, dtype=dtype))
        self.beta_logit = nn.Parameter(torch.zeros((), device=init_device, dtype=dtype))
        self._numerator: Optional[torch.Tensor] = None
        self._denominator: Optional[torch.Tensor] = None
        self.reset_parameters()

    def reset_parameters(self, generator: Optional[torch.Generator] = None):
        del generator
        nn.init.zeros_(self.score_weight)
        nn.init.constant_(self.beta_logit, math.log(self.beta_init / (1 - self.beta_init)))

    def score(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            value = x.float()
            value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
            return (
                (value @ self.score_weight.float())
                .clamp(-self.clamp, self.clamp)
                .exp()
                .unsqueeze(-1)
            )

    def start(self, h: torch.Tensor) -> torch.Tensor:
        score = self.score(h)
        self._numerator = score * h.float()
        self._denominator = score
        return h

    def step(self, h_prev: torch.Tensor, h_body: torch.Tensor) -> torch.Tensor:
        del h_prev
        if self._numerator is None or self._denominator is None:
            raise RuntimeError(f"{self.__class__.__name__}.start() must be called before step()")
        score = self.score(h_body)
        beta = self.beta_logit.float().sigmoid()
        self._numerator = beta * self._numerator + score * h_body.float()
        self._denominator = beta * self._denominator + score
        return (self._numerator / self._denominator).to(h_body.dtype)

    def reset(self) -> None:
        self._numerator = None
        self._denominator = None


class SigmoidResidualGate(LoopResidualGate):
    """
    A learned elementwise sigmoid gate on each loop iteration's residual update:

    .. math::

        h_{t+1} = h_t + \\sigma(w) \\odot (B(h_t) - h_t)

    where :math:`B` is one pass of the loop body and the parameter vector :math:`w` is
    shared across all loop iterations.

    :param d_model: The model dimensionality.
    :param init_value: The initial value of the gate.
    """

    def __init__(
        self,
        d_model: int,
        init_value: float = 0.99,
        init_device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        SigmoidResidualGateConfig(init_value=init_value)
        self.init_value = init_value
        self.weight = nn.Parameter(torch.empty(d_model, device=init_device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self, generator: Optional[torch.Generator] = None):
        del generator
        nn.init.constant_(self.weight, math.log(self.init_value / (1 - self.init_value)))

    def step(self, h_prev: torch.Tensor, h_body: torch.Tensor) -> torch.Tensor:
        gate = self.weight.float().sigmoid()
        return (h_prev.float() + gate * (h_body.float() - h_prev.float())).to(h_body.dtype)


class DynamicSigmoidResidualGate(LoopResidualGate):
    """
    A state-dependent elementwise sigmoid gate shared across loop iterations.

    The previous state and loop body's proposal are RMS-normalized independently,
    concatenated, and passed through a low-rank MLP with a tanh activation. Its sigmoid
    output interpolates between the previous state and the proposal, independently for
    each token and channel. Gate computation uses float32 even under autocast.

    The down-projection is initialized randomly and the up-projection to zero, so the
    initial gate equals ``init_value`` while the dynamic branch can learn.

    :param d_model: The model dimensionality.
    :param rank: The intermediate dimensionality of the gate MLP.
    :param init_value: The initial acceptance fraction for every channel.
    :param eps: The epsilon used in RMS normalization.
    """

    def __init__(
        self,
        d_model: int,
        rank: int = 16,
        init_value: float = 0.5,
        eps: float = 1e-6,
        init_device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        DynamicSigmoidResidualGateConfig(rank=rank, init_value=init_value, eps=eps)
        self.init_value = init_value
        self.eps = eps
        self.down_weight = nn.Parameter(
            torch.empty(rank, 2 * d_model, device=init_device, dtype=dtype)
        )
        self.up_weight = nn.Parameter(torch.empty(d_model, rank, device=init_device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(d_model, device=init_device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        """Initialize a constant gate with a trainable dynamic branch."""
        _apply_init(
            nn.init.normal_,
            self.down_weight,
            std=self.down_weight.shape[1] ** -0.5,
            generator=generator,
        )
        nn.init.zeros_(self.up_weight)
        nn.init.constant_(self.bias, math.log(self.init_value / (1 - self.init_value)))

    def step(self, h_prev: torch.Tensor, h_body: torch.Tensor) -> torch.Tensor:
        with torch.autocast(h_body.device.type, enabled=False):
            previous, proposal = h_prev.float(), h_body.float()
            inputs = torch.cat(
                [
                    value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
                    for value in (previous, proposal)
                ],
                dim=-1,
            )
            hidden = torch.nn.functional.linear(inputs, self.down_weight.float()).tanh()
            gate = torch.nn.functional.linear(
                hidden, self.up_weight.float(), self.bias.float()
            ).sigmoid()
            return (previous + gate * (proposal - previous)).to(h_body.dtype)


@dataclass
class LoopResidualGateConfig(ModuleConfig, Registrable):
    """
    Base configuration class for :class:`LoopResidualGate` implementations.
    """

    def __post_init__(self, *args):
        del args  # Registrable supplies its 'type' InitVar.

    def num_params(self, d_model: int) -> int:
        """
        The number of parameters the gate will have once built.

        :param d_model: The model dimensionality.
        """
        raise NotImplementedError

    def build(
        self,
        d_model: int,
        *,
        init_device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> LoopResidualGate:
        """
        Build the gate corresponding to this config.

        :param d_model: The model dimensionality.
        :param init_device: The device to put the parameters on during initialization.
        :param dtype: The parameter dtype.
        """
        raise NotImplementedError


@LoopResidualGateConfig.register("infiloop")
@dataclass
class InfiLoopResidualGateConfig(LoopResidualGateConfig):
    """
    Configure the InfiLoop residual gate from https://arxiv.org/abs/2610.11570.

    :param beta_init: The initial decay applied to the aggregation memory at each update.
    :param eps: The epsilon of the RMS normalization inside the content score.
    :param clamp: The clamp applied to the score logits before exponentiation.
    """

    beta_init: float = 0.55
    eps: float = 1e-6
    clamp: float = 8.0

    def __post_init__(self, *args):
        del args  # Registrable supplies its 'type' InitVar.
        if not 0 < self.beta_init < 1:
            raise OLMoConfigurationError(
                "InfiLoopResidualGateConfig 'beta_init' must be between 0 and 1"
            )
        if not 0 < self.eps < float("inf"):
            raise OLMoConfigurationError(
                "InfiLoopResidualGateConfig 'eps' must be finite and positive"
            )
        if not 0 < self.clamp < float("inf"):
            raise OLMoConfigurationError(
                "InfiLoopResidualGateConfig 'clamp' must be finite and positive"
            )

    def num_params(self, d_model: int) -> int:
        return d_model + 1

    def build(
        self,
        d_model: int,
        *,
        init_device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> InfiLoopResidualGate:
        return InfiLoopResidualGate(
            d_model,
            beta_init=self.beta_init,
            eps=self.eps,
            clamp=self.clamp,
            init_device=init_device,
            dtype=dtype,
        )


@LoopResidualGateConfig.register("sigmoid")
@dataclass
class SigmoidResidualGateConfig(LoopResidualGateConfig):
    """
    Configure the learned elementwise sigmoid gate on each loop iteration's residual update.

    :param init_value: The initial value of the gate.
    """

    init_value: float = 0.99

    def __post_init__(self, *args):
        del args  # Registrable supplies its 'type' InitVar.
        if not 0 < self.init_value < 1:
            raise OLMoConfigurationError(
                "SigmoidResidualGateConfig 'init_value' must be between 0 and 1"
            )

    def num_params(self, d_model: int) -> int:
        return d_model

    def build(
        self,
        d_model: int,
        *,
        init_device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> SigmoidResidualGate:
        return SigmoidResidualGate(
            d_model, init_value=self.init_value, init_device=init_device, dtype=dtype
        )


@LoopResidualGateConfig.register("dynamic_sigmoid")
@dataclass
class DynamicSigmoidResidualGateConfig(LoopResidualGateConfig):
    """
    Configure a low-rank sigmoid gate conditioned on the previous and proposed states.

    :param rank: The intermediate dimensionality of the gate MLP.
    :param init_value: The initial acceptance fraction for every channel.
    :param eps: The epsilon used in RMS normalization.
    """

    rank: int = 16
    init_value: float = 0.5
    eps: float = 1e-6

    def __post_init__(self, *args):
        del args
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise OLMoConfigurationError(
                "DynamicSigmoidResidualGateConfig 'rank' must be a positive integer"
            )
        if not 0 < self.init_value < 1:
            raise OLMoConfigurationError(
                "DynamicSigmoidResidualGateConfig 'init_value' must be between 0 and 1"
            )
        if not 0 < self.eps < float("inf"):
            raise OLMoConfigurationError(
                "DynamicSigmoidResidualGateConfig 'eps' must be finite and positive"
            )

    def num_params(self, d_model: int) -> int:
        return 3 * d_model * self.rank + d_model

    def build(
        self,
        d_model: int,
        *,
        init_device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> DynamicSigmoidResidualGate:
        return DynamicSigmoidResidualGate(
            d_model,
            rank=self.rank,
            init_value=self.init_value,
            eps=self.eps,
            init_device=init_device,
            dtype=dtype,
        )
