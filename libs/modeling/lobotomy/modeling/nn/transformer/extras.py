"""Extension hook for optional extra modules attached to a :class:`Transformer`.

Mainline modeling ships no concrete implementations of this hook. The experiments
package implements the Engram memory through it; importing :mod:`lobotomy.experiments`
registers the Engram extra, allowing configs like ``model.engram.*`` to build.

An extra owns modules that are registered directly on the transformer (so their
parameter names in checkpoints stay stable) and implements the memory-shaped hooks
the transformer needs: computing per-document IDs, precomputing shared latents, adding
per-block memory updates, and reporting flops and compilation behavior.
"""

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from lobotomy.config.exceptions import OLMoConfigurationError


class TransformerExtra:
    """Base interface for transformer extras (e.g. experimental Engram memory).

    Subclasses must set :attr:`engrams` and :attr:`factors` before returning from
    ``__init__``. ``engrams`` is a module dict keyed by block index as a string;
    ``factors`` holds any shared parameter tank shared across blocks (or ``None``).
    """

    engrams: nn.ModuleDict
    factors: nn.Module | None

    def document_ids(self, input_ids: torch.Tensor, all_block_kwargs: dict) -> torch.Tensor | None:
        """Compute the document ID per token, or ``None`` when documents aren't tracked."""
        raise NotImplementedError

    def mark_dynamic_inputs(
        self, input_ids: torch.Tensor, document_ids: torch.Tensor | None
    ) -> None:
        """Mark input tensors dynamic for ``torch.compile``."""
        raise NotImplementedError

    def shared_latents(
        self,
        input_ids: torch.Tensor,
        document_ids: torch.Tensor | None,
        compile_enabled: bool,
    ) -> torch.Tensor | None:
        """Precompute shared per-token latents used by the blocks, if any."""
        raise NotImplementedError

    def add_memory(
        self,
        block_key: str,
        input_ids: torch.Tensor,
        h: torch.Tensor,
        document_ids: torch.Tensor | None,
        shared_latents: torch.Tensor | None,
        residual_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        """Apply this extra's update for a block, returning the new hidden state."""
        raise NotImplementedError

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        raise NotImplementedError

    def num_flops_per_token(self, seq_len: int) -> int:
        del seq_len  # An extra's own parameters are all the FLOPs it needs to report.
        return 0

    def apply_compile(self, mode: str = "default") -> None:
        raise NotImplementedError


ExtraBuilder = Callable[[Any, nn.Module, str], TransformerExtra]
ExtraPredicate = Callable[[Any], bool]

_BUILDERS: list[tuple[str, ExtraPredicate, ExtraBuilder]] = []


def register_transformer_extra(name: str, predicate: ExtraPredicate, builder: ExtraBuilder) -> None:
    """Register an extra provider.

    :param name: Human-readable name used in error messages.
    :param predicate: Accepts the decoded ``model.engram`` (or similar) sub-config and
        returns whether this provider handles it.
    :param builder: ``builder(config, transformer, init_device) -> TransformerExtra``.
    """
    _BUILDERS.append((name, predicate, builder))


def build_transformer_extra(
    config: Any, transformer: nn.Module, init_device: str
) -> TransformerExtra:
    """Build the extra for ``config`` using the registered providers."""
    for name, predicate, builder in _BUILDERS:
        if predicate(config):
            try:
                return builder(config, transformer, init_device)
            except Exception as e:
                raise OLMoConfigurationError(
                    f"Failed to build transformer extra {name!r}: {e}"
                ) from e
    raise OLMoConfigurationError(
        f"Unsupported transformer extra configuration {type(config).__name__!r}. Extra modules "
        "such as Engram live in the experiments package; install and import "
        "`lobotomy.experiments` to enable them."
    )
