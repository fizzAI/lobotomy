"""Original hashed Engram memory and common configuration for Engram variants.

See https://arxiv.org/abs/2601.07372. Hash construction and vocabulary
canonicalization follow the authors' ``engram_demo_v1.py``; the default gate
follows equation (4) of the paper rather than the demo's signed square root.
"""

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lobotomy.config import Config, StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.dtypes import DType


class EngramType(StrEnum):
    """Memory implementations available through :class:`EngramConfig`."""

    hashed = "hashed"
    tensorized = "tensorized"


def build_engram_token_id_map(tokenizer: Any) -> list[int]:
    """Build the original Engram tokenizer compression map offline.

    :param tokenizer: A tokenizer with ``len``, ``decode`` (including special
        tokens), and ``convert_ids_to_tokens`` methods, such as a Hugging Face
        tokenizer. It must match the model's token IDs. No tokenizer is downloaded.
    :returns: One canonical ID per raw vocabulary token. Normalization applies
        NFKC, NFD, accent removal, lowercasing, and whitespace collapse/stripping.
        Whitespace-only tokens retain a single space. Tokens decoding to a
        replacement character retain their raw token spelling as in the demo.
    """
    canonical: dict[str, int] = {}
    mapping = []
    for token_id in range(len(tokenizer)):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tokenizer.convert_ids_to_tokens(token_id)
        else:
            normalized = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
            normalized = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
            normalized = re.sub(r"[ \t\r\n]+", " ", normalized.lower())
            normalized = " " if normalized == " " else normalized.strip()
            key = normalized or text
        if key not in canonical:
            canonical[key] = len(canonical)
        mapping.append(canonical[key])
    return mapping


def _next_prime(start: int) -> int:
    candidate = max(2, start)
    while True:
        if candidate == 2 or (
            candidate % 2 and all(candidate % d for d in range(3, math.isqrt(candidate) + 1, 2))
        ):
            return candidate
        candidate += 1


@dataclass
class EngramConfig(Config):
    """Enable Engram memory; original hashed Engram is the default implementation.

    :param type: ``hashed`` (original Engram) or ``tensorized`` (TN-gram).
    :param layers: Selected zero-based transformer layers.
    :param max_order: Include every suffix order from 2 through this value.
    :param num_heads: Hash heads per order (hashed only).
    :param embedding_dim: Total embedding width per order, divisible by heads.
    :param table_size: Minimum rows per hash head. May be a tuple per order.
        Actual sizes are distinct primes across orders, heads, and selected layers.
    :param token_id_map: Optional offline canonicalization map from
        :func:`build_engram_token_id_map`. ``None`` uses raw token IDs.
    :param hash_seed: Seed of deterministic, layer-specific hash multipliers.
    :param rank: CP rank (tensorized only).
    :param kernel_size: Causal convolution width; defaults to 4 for hashed and
        3 for tensorized. Dilation equals ``max_order``.
    :param padding_token_id: Raw vocabulary token used for missing context.
    :param eps: RMS normalization epsilon.
    :param signed_sqrt_gate: Use the original authors' demo gate instead of
        the paper's sigmoid gate (hashed only). TN-gram always uses its paper's
        signed square-root gate.
    :param dtype: Memory parameter datatype.
    :param share_factors: Share hashed tables or TN-gram factors across selected layers.
        Shared hashed memory uses the first configured layer's hash addressing.
    """

    type: EngramType = EngramType.hashed
    layers: tuple[int, ...] = (0,)
    max_order: int = 3
    num_heads: int = 8
    embedding_dim: int = 512
    table_size: int | tuple[int, ...] = 16384
    token_id_map: Optional[list[int]] = None
    hash_seed: int = 0
    rank: int = 1200
    kernel_size: Optional[int] = None
    padding_token_id: int = 0
    eps: float = 1e-6
    signed_sqrt_gate: bool = False
    dtype: DType = DType.float32
    share_factors: bool = False

    def __post_init__(self):
        if self.type not in (EngramType.hashed, EngramType.tensorized):
            raise OLMoConfigurationError(f"Unknown Engram implementation: {self.type}")
        if self.max_order < 2 or self.rank < 1 or self.eps <= 0:
            raise OLMoConfigurationError("Engram requires order >= 2 and positive rank and eps")
        if self.kernel_size is not None and self.kernel_size < 1:
            raise OLMoConfigurationError("Engram kernel size must be positive")
        if not self.layers or len(set(self.layers)) != len(self.layers) or min(self.layers) < 0:
            raise OLMoConfigurationError("Engram layers must be nonempty, unique, and nonnegative")
        if self.type == EngramType.hashed:
            if self.num_heads < 1 or self.embedding_dim < 1 or self.embedding_dim % self.num_heads:
                raise OLMoConfigurationError(
                    "Engram embedding width must be divisible by hash heads"
                )
            sizes = self._order_table_sizes()
            if len(sizes) != self.max_order - 1 or min(sizes) < 2:
                raise OLMoConfigurationError("Engram requires one table size >= 2 per n-gram order")
            if self.hash_seed < 0:
                raise OLMoConfigurationError("Engram hash seed must be nonnegative")
        elif self.token_id_map is not None or self.signed_sqrt_gate:
            raise OLMoConfigurationError(
                "Token compression and gate override are hashed-only options"
            )

    def validate_dimensions(self, vocab_size: int, n_layers: Optional[int] = None):
        """Validate configuration against the model vocabulary and layer count."""
        self.__post_init__()
        if not 0 <= self.padding_token_id < vocab_size:
            raise OLMoConfigurationError("Engram padding token must be in the vocabulary")
        if n_layers is not None and max(self.layers) >= n_layers:
            raise OLMoConfigurationError("Engram layer index exceeds transformer depth")
        if self.token_id_map is not None and (
            len(self.token_id_map) != vocab_size
            or any(not isinstance(i, int) or i < 0 or i >= vocab_size for i in self.token_id_map)
        ):
            raise OLMoConfigurationError(
                "Engram token map must contain one valid canonical ID per token"
            )

    def _order_table_sizes(self) -> tuple[int, ...]:
        if isinstance(self.table_size, int):
            return (self.table_size,) * (self.max_order - 1)
        return tuple(self.table_size)

    def table_sizes_for_layer(self, layer_idx: int) -> tuple[int, ...]:
        """Return deterministic, distinct prime sizes in order/head concatenation order."""
        if layer_idx not in self.layers:
            raise OLMoConfigurationError("Engram layer must occur in configured layers")
        if self.share_factors:
            layer_idx = self.layers[0]
        seen: set[int] = set()
        for layer in self.layers:
            sizes = []
            for start in self._order_table_sizes():
                candidate = start
                for _ in range(self.num_heads):
                    prime = _next_prime(candidate)
                    while prime in seen:
                        prime = _next_prime(prime + 1)
                    seen.add(prime)
                    sizes.append(prime)
                    candidate = prime + 1
            if layer == layer_idx:
                return tuple(sizes)
        raise AssertionError("unreachable")

    def _tensorized_config(self):
        from .tensorized_engram import TensorizedEngramConfig

        return TensorizedEngramConfig(
            layers=self.layers,
            max_order=self.max_order,
            rank=self.rank,
            kernel_size=self.kernel_size if self.kernel_size is not None else 3,
            padding_token_id=self.padding_token_id,
            eps=self.eps,
            dtype=self.dtype,
            share_factors=self.share_factors,
        )

    def num_params(self, d_model: int, vocab_size: int, *, layer_idx: Optional[int] = None) -> int:
        """Return parameters for one memory layer (the first layer by default)."""
        if self.type == EngramType.tensorized:
            return self._tensorized_config().num_params(d_model, vocab_size)
        layer = self.layers[0] if layer_idx is None else layer_idx
        sparse = sum(self.table_sizes_for_layer(layer)) * (self.embedding_dim // self.num_heads)
        memory_dim = (self.max_order - 1) * self.embedding_dim
        return sparse + 2 * memory_dim * d_model + (self.kernel_size or 4) * d_model + 3 * d_model

    def factor_num_params(self, vocab_size: int) -> int:
        """Return the shareable table or factor parameter count."""
        if self.type == EngramType.hashed:
            return sum(self.table_sizes_for_layer(self.layers[0])) * (
                self.embedding_dim // self.num_heads
            )
        return self._tensorized_config().factor_num_params(vocab_size)

    def num_active_params(self, d_model: int, vocab_size: int) -> int:
        """Return parameters touched by one token, counting only retrieved embedding rows."""
        if self.type == EngramType.tensorized:
            # Preserve the existing TN-gram accounting convention.
            return self.num_params(d_model, vocab_size)
        memory_dim = (self.max_order - 1) * self.embedding_dim
        return (
            memory_dim + 2 * memory_dim * d_model + (self.kernel_size or 4) * d_model + 3 * d_model
        )

    def build(
        self,
        d_model: int,
        vocab_size: int,
        init_device: str = "cpu",
        *,
        layer_idx: Optional[int] = None,
    ):
        """Build the selected memory implementation for one transformer layer."""
        self.validate_dimensions(vocab_size)
        if self.type == EngramType.tensorized:
            return self._tensorized_config().build(d_model, vocab_size, init_device)
        return Engram(d_model, vocab_size, self, layer_idx=layer_idx, init_device=init_device)


class EngramMemory(nn.Module):
    """Common causal residual operations for hashed Engram and TN-gram."""

    max_order: int
    d_model: int
    eps: float
    conv: nn.Conv1d

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)

    def _shift(self, x: torch.Tensor, offset: int, fill: float = 0) -> torch.Tensor:
        length = x.shape[1]
        if offset >= length:
            return torch.full_like(x, fill)
        return torch.cat((torch.full_like(x[:, :offset], fill), x[:, : length - offset]), dim=1)

    def _same_document(self, document_ids: torch.Tensor, offset: int) -> torch.Tensor:
        positions = torch.arange(document_ids.shape[1], device=document_ids.device)
        return (positions >= offset) & (document_ids == self._shift(document_ids, offset, -1))

    def _convolve(self, gated: torch.Tensor, normalized: torch.Tensor, document_ids=None):
        if document_ids is None:
            padding = (self.conv.kernel_size[0] - 1) * self.max_order
            conv = self.conv(F.pad(normalized.transpose(1, 2), (padding, 0))).transpose(1, 2)
        else:
            conv = torch.zeros_like(gated, dtype=torch.float32)
            for tap in range(self.conv.kernel_size[0]):
                offset = (self.conv.kernel_size[0] - 1 - tap) * self.max_order
                shifted = self._shift(normalized, offset) if offset else normalized
                if offset:
                    shifted = shifted * self._same_document(document_ids, offset).unsqueeze(-1)
                conv = conv + shifted.float() * self.conv.weight[:, 0, tap].float()
            conv = conv.to(gated.dtype)
        return gated + F.silu(conv)


class EngramTables(EngramMemory):
    """Hashed n-gram tables and addressing, independent of layer-specific readers."""

    def __init__(
        self,
        vocab_size: int,
        config: EngramConfig,
        *,
        layer_idx: Optional[int] = None,
        init_device: str = "cpu",
    ):
        super().__init__()
        config.validate_dimensions(vocab_size)
        self.max_order = config.max_order
        self.padding_token_id = config.padding_token_id
        self.eps = config.eps
        self.layer_idx = (
            config.layers[0] if config.share_factors or layer_idx is None else layer_idx
        )
        self._mapping = (
            tuple(range(vocab_size)) if config.token_id_map is None else tuple(config.token_id_map)
        )
        self._sizes = config.table_sizes_for_layer(self.layer_idx)
        compressed_size = max(self._mapping) + 1
        bound = max(1, ((2**63 - 1) // compressed_size) // 2)
        rng = np.random.default_rng(config.hash_seed + 10007 * self.layer_idx)
        self._multipliers = tuple(
            int(i) for i in rng.integers(0, bound, size=self.max_order) * 2 + 1
        )
        for name, values in (
            ("token_id_map", self._mapping),
            ("hash_multipliers", self._multipliers),
        ):
            self.register_buffer(name, torch.tensor(values, dtype=torch.long, device=init_device))
        kwargs = {"device": init_device, "dtype": config.dtype.as_pt()}
        self.tables = nn.ModuleList(
            nn.Embedding(size, config.embedding_dim // config.num_heads, **kwargs)
            for size in self._sizes
        )
        self.num_heads = config.num_heads
        self.reset_table_parameters()

    @torch.no_grad()
    def reset_table_parameters(self, generator: Optional[torch.Generator] = None):
        """Restore addressing buffers and initialize the embedding tables."""
        self.token_id_map.copy_(torch.tensor(self._mapping, device=self.token_id_map.device))
        self.hash_multipliers.copy_(
            torch.tensor(self._multipliers, device=self.hash_multipliers.device)
        )
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.02, generator=generator)

    def reset_parameters(self, generator: Optional[torch.Generator] = None):
        """Initialize the shared table bank."""
        self.reset_table_parameters(generator)

    def hash_indices(self, input_ids: torch.Tensor, document_ids: Optional[torch.Tensor] = None):
        """Return per-order/head table indices of shape ``(batch, sequence, (N-1)*K)``.

        :param input_ids: Raw integer token IDs, shape ``(batch, sequence)``.
        :param document_ids: Optional unique IDs for contiguous documents, matching tokens.
            Missing suffix context is replaced by the configured raw padding token.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("Engram expects a nonempty (batch, sequence) token tensor")
        if document_ids is not None and document_ids.shape != input_ids.shape:
            raise ValueError("document_ids must have the same shape as input_ids")
        indices: list[torch.Tensor] = []
        mix = self.token_id_map[input_ids.long()] * self.hash_multipliers[0]
        for offset in range(1, self.max_order):
            tokens = self._shift(input_ids, offset, self.padding_token_id)
            if document_ids is not None:
                tokens = torch.where(
                    self._same_document(document_ids, offset), tokens, self.padding_token_id
                )
            mix = mix ^ (self.token_id_map[tokens.long()] * self.hash_multipliers[offset])
            head_start = (offset - 1) * self.num_heads
            indices.extend(
                mix.remainder(size)
                for size in self._sizes[head_start : head_start + self.num_heads]
            )
        return torch.stack(indices, dim=-1)

    def normalized_token_latents(
        self, input_ids: torch.Tensor, document_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Retrieve concatenated embeddings once for all readers (without normalization)."""
        indices = self.hash_indices(input_ids, document_ids)
        return torch.cat([table(indices[..., i]) for i, table in enumerate(self.tables)], dim=-1)


class Engram(EngramTables):
    """Original single-stream Engram: hashed suffix memory, scalar gating, and convolution.

    Returns a residual with the same shape as the hidden states. Hashing runs on
    the token device using signed int64 arithmetic with overflow-free multipliers.
    Mapping and hash buffers are included in checkpoints and restored after meta
    initialization. Tables are resident on the module's device; this implementation
    does not implement the paper's table sharding, prefetching, or mHC backbone.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        config: EngramConfig,
        *,
        layer_idx: Optional[int] = None,
        init_device: str = "cpu",
        with_tables: bool = True,
    ):
        if with_tables:
            super().__init__(vocab_size, config, layer_idx=layer_idx, init_device=init_device)
        else:
            nn.Module.__init__(self)
            config.validate_dimensions(vocab_size)
        self.d_model = d_model
        self.max_order = config.max_order
        self.eps = config.eps
        self.signed_sqrt_gate = config.signed_sqrt_gate
        kwargs = {"device": init_device, "dtype": config.dtype.as_pt()}
        memory_dim = (self.max_order - 1) * config.embedding_dim
        self.num_heads = config.num_heads
        self.key = nn.Linear(memory_dim, d_model, bias=False, **kwargs)
        self.value = nn.Linear(memory_dim, d_model, bias=False, **kwargs)
        self.query_norm = nn.RMSNorm(d_model, eps=self.eps, **kwargs)
        self.key_norm = nn.RMSNorm(d_model, eps=self.eps, **kwargs)
        self.value_norm = nn.RMSNorm(d_model, eps=self.eps, **kwargs)
        self.conv = nn.Conv1d(
            d_model,
            d_model,
            config.kernel_size or 4,
            groups=d_model,
            dilation=self.max_order,
            bias=False,
            **kwargs,
        )
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, generator: Optional[torch.Generator] = None):
        """Restore deterministic addressing, initialize weights, and zero the convolution."""
        if hasattr(self, "tables"):
            self.reset_table_parameters(generator)
        nn.init.normal_(self.key.weight, std=self.key.in_features**-0.5, generator=generator)
        nn.init.normal_(self.value.weight, std=self.value.in_features**-0.5, generator=generator)
        for norm in (self.query_norm, self.key_norm, self.value_norm):
            norm.reset_parameters()
        nn.init.zeros_(self.conv.weight)

    def num_flops_per_token(self, seq_len: int) -> int:
        """Estimate forward/backward projection and convolution FLOPs; excludes lookups and gates."""
        del seq_len
        return 6 * (self.key.weight.numel() + self.value.weight.numel() + self.conv.weight.numel())

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        document_ids: Optional[torch.Tensor] = None,
        *,
        normalized_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the original Engram residual for ``(batch, sequence, d_model)`` states."""
        if hidden_states.shape != (*input_ids.shape, self.d_model):
            raise ValueError("hidden_states must match token batch/sequence and model dimension")
        embeddings = normalized_latents
        if embeddings is None:
            embeddings = self.normalized_token_latents(input_ids, document_ids)
        key, value = self.key(embeddings), self.value(embeddings)
        query = self._norm(hidden_states) * self.query_norm.weight.float()
        key = self._norm(key) * self.key_norm.weight.float()
        score = (query * key).sum(-1, keepdim=True) / math.sqrt(self.d_model)
        if self.signed_sqrt_gate:
            score = score.sign() * score.abs().clamp_min(1e-6).sqrt()
        gated = (score.sigmoid() * value).to(value.dtype)
        normalized = (self._norm(gated) * self.value_norm.weight.float()).to(value.dtype)
        return self._convolve(gated, normalized, document_ids).to(hidden_states.dtype)
