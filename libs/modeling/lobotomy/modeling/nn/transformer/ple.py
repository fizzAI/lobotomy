"""Shared low-rank per-layer embeddings (PLE).

A single token table is looked up once per forward pass and reused by a configurable
set of transformer blocks. Each participating block owns a bias-free projection into
the residual stream. The projection is initialized to zero so enabling PLE preserves
the initial forward pass.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from lobotomy.config import Config, StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError

from ..attention import AttentionConfig
from ..param import mark_hyperball_exempt


class PerLayerEmbeddingLayerPreset(StrEnum):
    """Layer selection presets for :class:`PerLayerEmbeddingConfig`."""

    all = "all"
    """Every transformer block."""
    first = "first"
    """The first transformer block."""
    last = "last"
    """The last transformer block."""
    global_attention = "global_attention"
    """Attention blocks that do not use sliding-window attention."""


@dataclass
class PerLayerEmbeddingConfig(Config):
    """Configure shared low-rank per-layer embeddings.

    :param rank: Width of the shared token table and per-block input projection.
    :param layers: Explicit zero-based layer indices. Mutually exclusive with ``preset``.
    :param preset: Layer selection preset. Defaults to ``all`` when neither field is set.
    """

    rank: int = 64
    layers: tuple[int, ...] | None = None
    preset: PerLayerEmbeddingLayerPreset | None = None

    def __post_init__(self):
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise OLMoConfigurationError("Per-layer embedding rank must be a positive integer")
        if self.preset is not None:
            try:
                self.preset = PerLayerEmbeddingLayerPreset(self.preset)
            except ValueError as exc:
                raise OLMoConfigurationError(
                    f"Unknown per-layer embedding layer preset: {self.preset!r}"
                ) from exc
        if self.layers is not None:
            if isinstance(self.layers, list):
                self.layers = tuple(self.layers)
            if not isinstance(self.layers, tuple):
                raise OLMoConfigurationError(
                    "Per-layer embedding layers must be a tuple of layer indices or null"
                )
            if not self.layers:
                raise OLMoConfigurationError("Per-layer embedding layers must not be empty")
            if any(
                isinstance(layer, bool) or not isinstance(layer, int) or layer < 0
                for layer in self.layers
            ):
                raise OLMoConfigurationError(
                    "Per-layer embedding layer indices must be non-negative integers"
                )
            if len(set(self.layers)) != len(self.layers):
                raise OLMoConfigurationError("Per-layer embedding layer indices must be unique")
        if self.layers is not None and self.preset is not None:
            raise OLMoConfigurationError(
                "Specify either per-layer embedding layers or preset, not both"
            )

    def resolve_layers(
        self,
        *,
        n_layers: int,
        block_configs: Sequence[Any],
    ) -> tuple[int, ...]:
        """Resolve the selected layer indices for a model layout."""
        if n_layers < 1:
            raise OLMoConfigurationError("Per-layer embeddings require at least one layer")
        if len(block_configs) != n_layers:
            raise OLMoConfigurationError(
                f"Expected {n_layers} block configs for per-layer embeddings, "
                f"got {len(block_configs)}"
            )
        if self.layers is not None:
            selected = self.layers
            if any(layer >= n_layers for layer in selected):
                raise OLMoConfigurationError(
                    f"Per-layer embedding layer index exceeds transformer depth {n_layers}"
                )
            return selected

        preset = self.preset or PerLayerEmbeddingLayerPreset.all
        if preset == PerLayerEmbeddingLayerPreset.all:
            selected = tuple(range(n_layers))
        elif preset == PerLayerEmbeddingLayerPreset.first:
            selected = (0,)
        elif preset == PerLayerEmbeddingLayerPreset.last:
            selected = (n_layers - 1,)
        elif preset == PerLayerEmbeddingLayerPreset.global_attention:
            selected = tuple(
                layer_idx
                for layer_idx, block in enumerate(block_configs)
                if _is_global_attention(block, layer_idx=layer_idx, n_layers=n_layers)
            )
        else:
            raise OLMoConfigurationError(f"Unsupported per-layer embedding preset: {preset!r}")
        if not selected:
            raise OLMoConfigurationError(
                f"Per-layer embedding preset {preset!s} selected no layers"
            )
        return selected

    def num_params(self, d_model: int, vocab_size: int, num_selected_layers: int) -> int:
        return self.rank * (vocab_size + num_selected_layers * d_model)


def _is_global_attention(block: Any, *, layer_idx: int, n_layers: int) -> bool:
    mixer = getattr(block, "sequence_mixer", None)
    if not isinstance(mixer, AttentionConfig):
        return False
    sliding_window = mixer.sliding_window
    return sliding_window is None or not sliding_window.should_use_swa(layer_idx, n_layers)


class PLEProjection(nn.Linear):
    """Bias-free per-block PLE projection, initialized to zero.

    The ``(d_model, rank)`` weight orientation keeps FOAM's input-side covariance
    ``rank x rank`` instead of ``d_model x d_model``.
    """

    def __init__(
        self,
        d_model: int,
        rank: int,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ):
        super().__init__(rank, d_model, bias=False, dtype=dtype, device=device)
        # Hyperball fixes a matrix's norm at its initial value, so a zero matrix
        # would never leave zero without this exemption.
        mark_hyperball_exempt(self, "weight")
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)

    def num_flops_per_token(self, seq_len: int) -> int:
        del seq_len
        return 2 * self.in_features * self.out_features


__all__ = [
    "PLEProjection",
    "PerLayerEmbeddingConfig",
    "PerLayerEmbeddingLayerPreset",
]
