"""Depth-wise attention from https://arxiv.org/abs/2603.15031."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from lobotomy.modeling.config import Config
from lobotomy.modeling.exceptions import OLMoConfigurationError

from ._attention_residual_fla import (
    attention_residual_fla,
    attention_residual_fla_optimized,
    attention_residual_fla_sources,
)
from .layer_norm import LayerNorm, RMSNorm


@dataclass
class AttentionResidualConfig(Config):
    """Configure Full or Block Attention Residuals.

    :param block_size: Number of attention/MLP sublayers per residual block. One
        gives Full AttnRes. The embedding is always a separate source, and the
        last residual block may be shorter.
    :param eps: Epsilon for key RMS normalization.
    :param backend: Aggregation backend. ``fla`` uses fused CUDA kernels, with the
        PyTorch implementation retained for other devices and float64 inputs.
    :param fla_checkpoint_level: FLA memory/recompute trade-off: zero saves the
        mixed residual in float32, one recomputes it during backward.
    :param fla_fuse_norm: Fuse eligible full-precision RMSNorm consumers into FLA
        aggregation, preserving the residual dtype rounding before normalization.
        Experimental; requires CUDA validation for the target workload.
    :param fla_reuse_rms: Reuse unchanged sources' RMS statistics within a model
        forward pass. Experimental; does not cache across batches or optimizer steps.
    """

    block_size: int = 1
    eps: float = 1e-6
    backend: Literal["torch", "fla"] = "torch"
    fla_checkpoint_level: int = 1
    fla_fuse_norm: bool = False
    fla_reuse_rms: bool = False

    def __post_init__(self):
        if (
            isinstance(self.block_size, bool)
            or not isinstance(self.block_size, int)
            or self.block_size < 1
        ):
            raise OLMoConfigurationError("attention residual block_size must be a positive integer")
        if not 0 < self.eps < float("inf"):
            raise OLMoConfigurationError("attention residual eps must be finite and positive")
        if self.backend not in ("torch", "fla"):
            raise OLMoConfigurationError("attention residual backend must be 'torch' or 'fla'")
        if type(self.fla_checkpoint_level) is not int or self.fla_checkpoint_level not in (0, 1):
            raise OLMoConfigurationError("attention residual fla_checkpoint_level must be 0 or 1")
        for name in ("fla_fuse_norm", "fla_reuse_rms"):
            if not isinstance(getattr(self, name), bool):
                raise OLMoConfigurationError(f"attention residual {name} must be a boolean")
            if getattr(self, name) and self.backend != "fla":
                raise OLMoConfigurationError(f"attention residual {name} requires backend='fla'")


class AttentionResidual(nn.Module):
    """Attend over unnormalized values using RMS-normalized keys and a learned query.

    Logits and reductions use float32 for low precision inputs. Zero-initialized
    queries give uniform depth weights; no inverse-square-root scaling is used.

    :param dtype: Parameter dtype for the learned query and key scale.
    :param fla_fuse_norm: Enable experimental RMSNorm fusion with the FLA backend.
    :param fla_reuse_rms: Enable experimental source RMS reuse with the FLA backend.
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-6,
        init_device: str = "cpu",
        *,
        backend: Literal["torch", "fla"] = "torch",
        fla_checkpoint_level: int = 1,
        fla_fuse_norm: bool = False,
        fla_reuse_rms: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        AttentionResidualConfig(
            eps=eps,
            backend=backend,
            fla_checkpoint_level=fla_checkpoint_level,
            fla_fuse_norm=fla_fuse_norm,
            fla_reuse_rms=fla_reuse_rms,
        )
        self.eps = eps
        self.backend = backend
        self.fla_checkpoint_level = fla_checkpoint_level
        self.fla_fuse_norm = fla_fuse_norm
        self.fla_reuse_rms = fla_reuse_rms
        self.query = nn.Parameter(torch.zeros(d_model, device=init_device, dtype=dtype))
        self.key_scale = nn.Parameter(torch.ones(d_model, device=init_device, dtype=dtype))

    def reset_parameters(self):
        """Restore uniform attention and unit RMSNorm scale."""
        nn.init.zeros_(self.query)
        nn.init.ones_(self.key_scale)

    def forward(
        self,
        sources: torch.Tensor | tuple[torch.Tensor, ...],
        *,
        norm: LayerNorm | None = None,
        cached_rms: torch.Tensor | None = None,
        return_rms: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Aggregate a ``(depth, batch, sequence, hidden)`` tensor or tuple of sources.

        The tensor form allows compiled blocks to share graphs across depths.
        If supplied, ``norm`` is applied to the mixed residual, using fusion when eligible.
        ``cached_rms`` may contain statistics for an unchanged prefix of the sources,
        computed with this module's epsilon. ``return_rms`` additionally returns the
        current statistics when reuse is enabled, or ``None`` on fallback paths.
        """
        output, rstd = self._forward_with_rms(sources, norm=norm, cached_rms=cached_rms)
        return (output, rstd) if return_rms else output

    def _forward_with_rms(self, sources, *, norm=None, cached_rms=None):
        if self.fla_fuse_norm or self.fla_reuse_rms:
            values = tuple(sources.unbind(0)) if isinstance(sources, torch.Tensor) else sources
            if self._can_use_fla_sources(values):
                fuse_norm = (
                    self.fla_fuse_norm
                    and type(norm) is RMSNorm
                    and norm.full_precision
                    and norm.normalized_shape == self.query.shape
                    and all(
                        param is None
                        or (
                            param.device == values[0].device
                            and param.dtype
                            in (
                                torch.float16,
                                torch.bfloat16,
                                torch.float32,
                            )
                        )
                        for param in (norm.weight, norm.bias)
                    )
                )
                if fuse_norm or self.fla_reuse_rms:
                    output, rstd = attention_residual_fla_optimized(
                        values,
                        self.query,
                        self.key_scale,
                        self.eps,
                        self.fla_checkpoint_level,
                        cached_rms=cached_rms if self.fla_reuse_rms else None,
                        output_weight=norm.weight if fuse_norm else None,
                        output_bias=norm.bias if fuse_norm else None,
                        norm_eps=norm.eps if fuse_norm else None,
                    )
                    if norm is not None and not fuse_norm:
                        output = norm(output)
                    return output, rstd if self.fla_reuse_rms else None
        output = self._aggregate(sources)
        return (norm(output) if norm is not None else output), None

    def _can_use_fla_sources(self, sources):
        return (
            self.backend == "fla"
            and bool(sources)
            and sources[0].is_cuda
            and sources[0].dtype in (torch.float16, torch.bfloat16, torch.float32)
            and self.query.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and self.key_scale.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and all(
                source.shape == sources[0].shape
                and source.dtype == sources[0].dtype
                and source.device == sources[0].device
                for source in sources
            )
            and sources[0].numel() > 0
        )

    def _aggregate(self, sources):
        if isinstance(sources, tuple) and self._can_use_fla_sources(sources):
            return attention_residual_fla_sources(
                sources, self.query, self.key_scale, self.eps, self.fla_checkpoint_level
            )
        values = sources if isinstance(sources, torch.Tensor) else torch.stack(sources)
        if (
            self.backend == "fla"
            and values.is_cuda
            and values.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and self.query.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and self.key_scale.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and values.numel() > 0
        ):
            return attention_residual_fla(
                values, self.query, self.key_scale, self.eps, self.fla_checkpoint_level
            )
        work = values.to(torch.float64 if values.dtype == torch.float64 else torch.float32)
        # The RMS factor is scalar per source/token. Apply it after the dot
        # product, and combine the learned vectors before broadcasting over the
        # history. This avoids materializing scaled, normalized keys and their
        # full-size intermediates in the backward pass.
        query = self.key_scale.to(work.dtype) * self.query.to(work.dtype)
        logits = (work * query).sum(-1) * torch.rsqrt(work.square().mean(-1) + self.eps)
        return (logits.softmax(dim=0).unsqueeze(-1) * work).sum(0).to(values.dtype)
