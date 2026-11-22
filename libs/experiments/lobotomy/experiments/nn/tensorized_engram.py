"""
Tensorized Engram (TN-gram), from https://arxiv.org/abs/2606.08347.

Implements equations (9), (10), (12), (18), and (19), without materializing
an n-gram tensor or using hash tables. Factors are shared across orders within
one memory layer, and can optionally be shared across transformer layers.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from lobotomy.config import Config
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.dtypes import DType

from .engram import EngramMemory


@dataclass
class TensorizedEngramConfig(Config):
    """Configure TN-gram memory at selected, zero-based transformer layer indices.

    :param layers: Layers receiving a memory residual before their transformer block.
    :param max_order: Largest suffix n-gram order; all orders from 2 are included.
    :param rank: CP latent rank.
    :param kernel_size: Depthwise causal convolution width; dilation is ``max_order``.
    :param padding_token_id: Token used for missing context at sequence/document starts.
        This is a learned vocabulary row, not a frozen or zero embedding.
    :param eps: RMS normalization and signed square-root stabilization epsilon.
    :param dtype: Parameter datatype.
    :param share_factors: Share position factors and absorption across selected transformer layers.
    """

    layers: tuple[int, ...] = (0,)
    max_order: int = 5
    rank: int = 1200
    kernel_size: int = 3
    padding_token_id: int = 0
    eps: float = 1e-6
    dtype: DType = DType.float32
    share_factors: bool = False

    def __post_init__(self):
        if self.max_order < 2 or self.rank < 1 or self.kernel_size < 1 or self.eps <= 0:
            raise OLMoConfigurationError(
                "TN-gram requires order >= 2 and positive rank, kernel, eps"
            )
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise OLMoConfigurationError("TN-gram layers must be nonempty and unique")
        if any(layer < 0 for layer in self.layers):
            raise OLMoConfigurationError("TN-gram layer indices must be nonnegative")

    def validate_dimensions(self, vocab_size: int, n_layers: Optional[int] = None):
        """Validate vocabulary and optional transformer layer bounds."""
        if not 0 <= self.padding_token_id < vocab_size:
            raise OLMoConfigurationError("TN-gram padding token must be in the vocabulary")
        if n_layers is not None and any(layer >= n_layers for layer in self.layers):
            raise OLMoConfigurationError("TN-gram layer index exceeds the transformer depth")

    def num_params(self, d_model: int, vocab_size: int) -> int:
        """Return the parameter count of one memory layer."""
        return (
            self.max_order * vocab_size * self.rank
            + (self.max_order - 2) * self.rank
            + self.max_order
            - 1
            + 2 * (self.max_order - 1) * self.rank * d_model
            + self.kernel_size * d_model
        )

    def factor_num_params(self, vocab_size: int) -> int:
        """Return the parameter count of the token-position and absorption factors."""
        return self.max_order * vocab_size * self.rank + (self.max_order - 2) * self.rank

    def build(self, d_model: int, vocab_size: int, init_device: str = "cpu"):
        """Build one independent memory layer."""
        self.validate_dimensions(vocab_size)
        return TensorizedEngram(d_model, vocab_size, self, init_device=init_device)


class TensorizedEngramFactors(EngramMemory):
    """Token-position and absorption factors, independent of transformer hidden states.

    A transformer may own one bank and reuse its normalized latents across readers.
    The bank has no projections, order scales, or convolution parameters.
    """

    def __init__(
        self, vocab_size: int, config: TensorizedEngramConfig, *, init_device: str = "cpu"
    ):
        super().__init__()
        config.validate_dimensions(vocab_size)
        self.max_order = config.max_order
        self.rank = config.rank
        self.padding_token_id = config.padding_token_id
        self.eps = config.eps
        kwargs = {"device": init_device, "dtype": config.dtype.as_pt()}
        self.factors = nn.ModuleList(
            nn.Embedding(vocab_size, config.rank, **kwargs) for _ in range(config.max_order)
        )
        self.absorption = nn.Parameter(torch.empty(config.max_order - 2, config.rank, **kwargs))
        TensorizedEngramFactors.reset_parameters(self)

    @torch.no_grad()
    def reset_parameters(self, generator: Optional[torch.Generator] = None):
        """Initialize unit-variance position factors and unit absorption vectors."""
        for factor in self.factors:
            nn.init.normal_(factor.weight, std=1.0, generator=generator)
        nn.init.ones_(self.absorption)

    def normalized_token_latents(
        self, input_ids: torch.Tensor, document_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Return normalized, unscaled order-2 through order-N latents in float32.

        :param input_ids: Integer tokens of shape ``(batch, sequence)``.
        :param document_ids: Optional same-shaped, unique IDs for contiguous documents.
            Context outside each document is replaced with the padding token.
        :returns: A tensor of shape ``(batch, sequence, (N-1)*rank)``.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("TN-gram expects a nonempty (batch, sequence) token tensor")
        if document_ids is not None and document_ids.shape != input_ids.shape:
            raise ValueError("document_ids must have the same shape as input_ids")
        suffix = torch.ones((*input_ids.shape, self.rank), device=input_ids.device)
        latents = []
        # Newest-to-oldest traversal reuses suffix products without dividing by factors.
        for offset in range(self.max_order):
            index = self.max_order - offset - 1
            tokens = self._shift(input_ids, offset, self.padding_token_id) if offset else input_ids
            if document_ids is not None and offset:
                tokens = torch.where(
                    self._same_document(document_ids, offset), tokens, self.padding_token_id
                )
            suffix = suffix * self.factors[index](tokens).float()
            if offset >= 1:
                absorbed = self.absorption[:index].float().prod(dim=0)
                latent = self._norm(suffix * absorbed)
                latents.append(latent)
        return torch.cat(latents, dim=-1)


class TensorizedEngram(TensorizedEngramFactors):
    """Context-aware TN-gram reader, optionally owning its own memory factors.

    Returns a memory residual. A reader without local factors consumes normalized
    latents supplied by its transformer's shared factor bank. Projections, learned
    order scales, and convolution are always independent per reader.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        config: TensorizedEngramConfig,
        *,
        init_device: str = "cpu",
        with_factors: bool = True,
    ):
        self.with_factors = with_factors
        if with_factors:
            super().__init__(vocab_size, config, init_device=init_device)
        else:
            EngramMemory.__init__(self)
            config.validate_dimensions(vocab_size)
            self.max_order = config.max_order
            self.rank = config.rank
            self.padding_token_id = config.padding_token_id
            self.eps = config.eps
        self.d_model = d_model
        kwargs = {"device": init_device, "dtype": config.dtype.as_pt()}
        self.log_scales = nn.Parameter(torch.empty(config.max_order - 1, **kwargs))
        self.key = nn.Linear((config.max_order - 1) * config.rank, d_model, bias=False, **kwargs)
        self.value = nn.Linear((config.max_order - 1) * config.rank, d_model, bias=False, **kwargs)
        self.conv = nn.Conv1d(
            d_model,
            d_model,
            config.kernel_size,
            groups=d_model,
            dilation=config.max_order,
            bias=False,
            **kwargs,
        )
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, generator: Optional[torch.Generator] = None):
        """Initialize local factors if present, reader projections, scales, and convolution."""
        if self.with_factors:
            TensorizedEngramFactors.reset_parameters(self, generator=generator)
        nn.init.zeros_(self.log_scales)
        std = ((self.max_order - 1) * self.rank) ** -0.5
        nn.init.normal_(self.key.weight, std=std, generator=generator)
        nn.init.normal_(self.value.weight, std=std, generator=generator)
        nn.init.normal_(self.conv.weight, std=self.conv.kernel_size[0] ** -0.5, generator=generator)

    def num_flops_per_token(self, seq_len: int) -> int:
        """Estimate projection/convolution forward/backward FLOPs, excluding elementwise work."""
        del seq_len
        return 6 * (self.key.weight.numel() + self.value.weight.numel() + self.conv.weight.numel())

    def scale_token_latents(self, normalized_latents: torch.Tensor) -> torch.Tensor:
        """Apply this reader's learned order scales to normalized memory latents."""
        latents = normalized_latents.unflatten(-1, (self.max_order - 1, self.rank))
        latents = latents * self.log_scales.float().exp().unsqueeze(-1)
        return latents.flatten(-2).to(self.key.weight.dtype)

    def token_latents(self, input_ids: torch.Tensor, document_ids: Optional[torch.Tensor] = None):
        """Return normalized, scaled token latents when this reader owns its factors."""
        if not self.with_factors:
            raise ValueError("Shared TN-gram readers do not own token factors")
        return self.scale_token_latents(self.normalized_token_latents(input_ids, document_ids))

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        document_ids: Optional[torch.Tensor] = None,
        *,
        normalized_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the memory residual for tokens and ``(batch, sequence, d_model)`` states."""
        if hidden_states.shape != (*input_ids.shape, self.d_model):
            raise ValueError("hidden_states must match token batch/sequence and model dimension")
        if normalized_latents is None:
            if not self.with_factors:
                raise ValueError("Shared TN-gram readers require normalized_latents")
            normalized_latents = self.normalized_token_latents(input_ids, document_ids)
        latent = self.scale_token_latents(normalized_latents)
        key, value = self.key(latent), self.value(latent)
        score = (self._norm(hidden_states) * self._norm(key)).sum(-1, keepdim=True)
        score = score / math.sqrt(self.d_model)
        gate = torch.sigmoid(score.sign() * score.abs().clamp_min(self.eps).sqrt())
        gated = (gate * value).to(value.dtype)
        normalized = self._norm(gated).to(value.dtype)
        return self._convolve(gated, normalized, document_ids).to(hidden_states.dtype)
