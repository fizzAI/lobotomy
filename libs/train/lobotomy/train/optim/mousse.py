from dataclasses import dataclass
from typing import Literal

import torch

from lobotomy.optimizer import Mousse, WeightDecayMode

from .config import MatrixAwareOptimConfig, OptimConfig, OptimGroupOverride
from .muon import MuonAdjustLRStrategy

__all__ = ["Mousse", "MousseConfig"]


@OptimConfig.register("mousse")
@dataclass
class MousseConfig(MatrixAwareOptimConfig[Mousse]):
    """
    Configuration class for building :class:`lobotomy.optimizer.Mousse`.

    Hidden matrices use curvature-aware Muon updates. Embeddings, output heads,
    and vectors use AdamW, with no weight decay on embeddings. Supports ordinary
    tensors and DDP; FSDP/HSDP and other DTensor parameters are unsupported.
    """

    lr: float = 0.02
    """Base learning rate, scaled by ``adjust_lr`` for matrix updates."""

    aux_lr: float | None = None
    """Learning rate for auxiliary AdamW groups (embeddings, output head, and vectors).

    ``None`` inherits :attr:`lr`. The learning rate scheduler applies to each group's
    learning rate independently.
    """

    mu: float = 0.95
    """Matrix momentum coefficient."""

    nesterov: bool = False
    """Whether to use Nesterov momentum."""

    ns_steps: int = 5
    """Number of Newton-Schulz iterations."""

    epsilon: float = 1e-8
    """Numerical stability constant for matrix and AdamW updates."""

    adjust_lr: MuonAdjustLRStrategy | None = MuonAdjustLRStrategy.rms_norm
    """Learning rate scaling strategy for matrix updates."""

    betas: tuple[float, float] = (0.9, 0.95)
    """Momentum coefficients for AdamW groups."""

    weight_decay: float = 0.01
    """Weight decay factor for non-embedding parameters."""

    ns_method: Literal["reference", "gram", "standard"] = "reference"
    """Orthogonalization backend; ``reference`` uses the authors' BF16 NS5 kernel."""

    weight_decay_mode: WeightDecayMode = "adamw"
    """Select AdamW, AdamC, Hyperball (fixed initial matrix norm), or no decay."""

    adam_weight_decay_mode: WeightDecayMode | None = None
    """Override decay for AdamW groups (embeddings, output head, and vectors).

    ``None`` inherits :attr:`weight_decay_mode`. Set to ``"none"`` to disable
    both weight decay and Hyperball projection for these groups.
    """

    preconditioner_beta: float = 0.95
    """Exponential averaging coefficient for covariance statistics."""

    precondition_frequency: int = 10
    """Refresh factors at updates 1, 1+T, 1+2T, where T is this frequency."""

    preconditioner_epsilon: float = 1e-5
    """Spectral damping for the preconditioner."""

    curvature_exponent: float = 0.125
    """Exponent for curvature preconditioning; zero disables it."""

    graft: bool = True
    """Whether to graft the update norm from the unpreconditioned direction."""

    dtype: Literal["float32", "float64"] | None = None
    """Optional momentum and AdamW state precision."""

    precondition_side: Literal["both", "left", "right"] = "both"
    """Which matrix sides to precondition."""

    factor_method: Literal["eigh", "qr"] = "qr"
    """Factor decomposition method."""

    qr_iterations: int = 1
    """Power/QR iterations per factor refresh when using QR tracking."""

    batch_size: int | None = None
    """Matrix batch size; None uses upstream device defaults, and one disables batching."""

    factor_workers: int = 8
    """Maximum concurrent factor solves."""

    preconditioner_precision: Literal["auto", "float32", "bfloat16"] = "auto"
    """Precision for preconditioner products; auto selects BF16 on supported CUDA tensors."""

    @classmethod
    def optimizer(cls) -> type[Mousse]:
        """Get the optimizer class associated with this config."""
        return Mousse

    def _optimizer_kwargs(self) -> dict:
        options = super()._optimizer_kwargs()
        options.pop("aux_lr")
        options.pop("adam_weight_decay_mode")
        if self.dtype is not None:
            options["dtype"] = getattr(torch, self.dtype)
        return options

    def default_group_overrides(self, model: torch.nn.Module) -> list[OptimGroupOverride]:
        """Use Mousse for hidden matrices and AdamW for all other parameters."""
        params = self.categorize_parameters(model)
        matrix_override = OptimGroupOverride(params=params["matrix"], opts={"algorithm": "mousse"})
        adam_groups = [
            OptimGroupOverride(params=params["vector"], opts={"algorithm": "adamw"}),
            OptimGroupOverride(
                params=params["embed"], opts={"algorithm": "adamw", "weight_decay": 0.0}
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
