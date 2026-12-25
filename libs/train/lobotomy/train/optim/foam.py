from dataclasses import dataclass
from typing import Literal

import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.optimizer import FOAM, KLFOAM, SkipStepKLFOAM, WeightDecayMode
from lobotomy.runtime.dtypes import DType

from .config import MatrixAwareOptimConfig, OptimConfig, OptimGroupOverride

__all__ = [
    "FOAM",
    "KLFOAM",
    "FOAMConfig",
    "KLFOAMConfig",
    "SkipStepKLFOAM",
    "SkipStepKLFOAMConfig",
]


@dataclass
class _FOAMConfig:
    lr: float = 2.5e-3
    """Base learning rate for FOAM matrix updates."""

    aux_lr: float | None = None
    """Learning rate for auxiliary AdamW groups (embeddings, output head, and vectors).

    ``None`` inherits :attr:`lr`. The learning rate scheduler applies to each group's
    learning rate independently.
    """

    betas: tuple[float, float] = (0.95, 0.95)
    """Exponential decay rates for the first moment and second-moment statistics."""

    eps: float = 1e-8
    """Numerical stability constant for matrix and AdamW updates."""

    weight_decay: float = 1e-2
    """Weight decay factor for non-embedding parameters."""

    embedding_weight_decay: float = 0.0
    """Weight decay factor for embeddings, including a tied output weight."""

    weight_decay_mode: WeightDecayMode = "adamw"
    """Select AdamW, AdamC, Hyperball (fixed initial matrix norm), or no decay."""

    adam_weight_decay_mode: WeightDecayMode | None = None
    """Override decay for auxiliary AdamW groups.

    ``None`` inherits :attr:`weight_decay_mode`. Set to ``"none"`` to disable
    both weight decay and Hyperball projection for these groups.
    """

    precondition_frequency: int = 10
    """Number of FOAM updates between scheduled eigenbasis checks."""

    tolerance: float = 0.1
    """Off-diagonal ratio below which scheduled eigendecompositions are skipped."""

    dtype: DType | Literal["float64"] | None = None
    """Optional first-moment and factored second-moment state precision."""

    preconditioner_dtype: Literal["float32", "float64"] | None = None
    """Covariance and eigenbasis precision; defaults to FP32, or FP64 for FP64 state."""

    mode: Literal["foam", "partial_kl", "full_kl"] = "foam"
    """Covariance and second-moment estimation variant.

    ``foam`` uses the original unweighted estimates. ``partial_kl`` uses the
    KL-Shampoo input covariance with the original second moment and a separate
    raw trace EMA. ``full_kl`` jointly estimates both factored second-moment
    vectors using the restricted KL-Shampoo stationary conditions.
    """

    correct_trace_bias: bool = True
    """Divide the trace-matching scalar by the second-moment bias correction.

    Applies to standard FOAM and partial KL-FOAM. Full KL-FOAM does not use
    trace normalization, so this flag has no effect there.
    """

    refresh_column_moments: bool = True
    """Reconstruct column second moments from refreshed covariance eigenvalues.

    This reconstruction is defined only for standard FOAM (``mode='foam'``),
    where the covariance is the unweighted Gram EMA. Partial and full KL-FOAM
    use different covariance definitions, so this option is unsupported there.
    """

    def __post_init__(self, *args):
        del args
        if not isinstance(self.correct_trace_bias, bool):
            raise OLMoConfigurationError("correct_trace_bias must be a boolean")
        if not isinstance(self.refresh_column_moments, bool):
            raise OLMoConfigurationError("refresh_column_moments must be a boolean")
        if self.refresh_column_moments and self.mode != "foam":
            raise OLMoConfigurationError(
                "refresh_column_moments is only supported for mode='foam'"
            )

    def _optimizer_kwargs(self) -> dict:
        options = super()._optimizer_kwargs()  # type: ignore[missing-attribute]
        options.pop("aux_lr")
        options.pop("embedding_weight_decay")
        options.pop("adam_weight_decay_mode")
        for key in ("dtype", "preconditioner_dtype"):
            if isinstance(options[key], str):
                options[key] = getattr(torch, options[key])
        return options

    def default_group_overrides(self, model: torch.nn.Module) -> list[OptimGroupOverride]:
        """Use FOAM for hidden matrices and AdamW for all other parameters."""
        params = self.categorize_parameters(model)  # type: ignore[missing-attribute]
        matrix_override = OptimGroupOverride(params=params["matrix"], opts={"algorithm": "foam"})
        adam_groups = [
            OptimGroupOverride(params=params["vector"], opts={"algorithm": "adamw"}),
            OptimGroupOverride(
                params=params["embed"],
                opts={"algorithm": "adamw", "weight_decay": self.embedding_weight_decay},
            ),
            OptimGroupOverride(params=params["lm_head"], opts={"algorithm": "adamw"}),
        ]
        for group in adam_groups:
            if self.aux_lr is not None:
                group.opts["lr"] = self.aux_lr
            if self.adam_weight_decay_mode is not None:
                group.opts["weight_decay_mode"] = self.adam_weight_decay_mode
                if self.adam_weight_decay_mode == "none":
                    group.opts["weight_decay"] = 0.0
        return [matrix_override, *adam_groups]


@OptimConfig.register("foam")
@dataclass
class FOAMConfig(_FOAMConfig, MatrixAwareOptimConfig[FOAM]):
    """
    Configuration class for building :class:`lobotomy.optimizer.FOAM`.

    Hidden matrices use FOAM's one-sided factored preconditioning. Embeddings,
    output heads, and vectors use auxiliary AdamW updates. Supports ordinary
    tensors and DDP; FSDP/HSDP and other DTensor parameters are unsupported.
    """

    @classmethod
    def optimizer(cls) -> type[FOAM]:
        """Get the optimizer class associated with this config."""
        return FOAM


@OptimConfig.register("kl_foam")
@dataclass
class KLFOAMConfig(_FOAMConfig, MatrixAwareOptimConfig[KLFOAM]):
    """
    Configuration for :class:`lobotomy.optimizer.KLFOAM`.

    Defaults to full KL-FOAM. Set ``mode='partial_kl'`` for the ablation that
    uses the KL-weighted input covariance with FOAM's original second-moment
    estimation and trace normalization.
    """

    mode: Literal["foam", "partial_kl", "full_kl"] = "full_kl"
    refresh_column_moments: bool = False
    """Column-moment reconstruction is unsupported for KL-FOAM modes."""

    @classmethod
    def optimizer(cls) -> type[KLFOAM]:
        """Get the optimizer class associated with this config."""
        return KLFOAM


@OptimConfig.register("skip_step_kl_foam")
@dataclass
class SkipStepKLFOAMConfig(_FOAMConfig, MatrixAwareOptimConfig[SkipStepKLFOAM]):
    """KL-FOAM configuration with loss/gradient-norm spike step skipping."""

    mode: Literal["foam", "partial_kl", "full_kl"] = "full_kl"
    refresh_column_moments: bool = False
    """Column-moment reconstruction is unsupported for KL-FOAM modes."""
    rolling_interval_length: int = 128
    """The rolling window used to compute loss and gradient-norm statistics."""

    sigma_factor: int = 6
    """The number of standard deviations above the mean at which to skip a step."""

    @classmethod
    def optimizer(cls) -> type[SkipStepKLFOAM]:
        """Get the optimizer class associated with this config."""
        return SkipStepKLFOAM
