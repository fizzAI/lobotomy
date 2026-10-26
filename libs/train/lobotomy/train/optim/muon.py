import logging
from dataclasses import dataclass
from typing import Literal, Tuple

import torch
from prejac import Muon, WeightDecayMode
from torch.distributed.device_mesh import DeviceMesh

from lobotomy.modeling.config import StrEnum
from lobotomy.modeling.distributed.parallel import (
    MeshDimName,
    get_dp_model_mesh,
    get_dp_shard_mesh,
    get_world_mesh,
)
from lobotomy.modeling.nn.transformer import Transformer

from .config import MatrixAwareOptimConfig, OptimConfig, OptimGroupOverride

log = logging.getLogger(__name__)


class MuonAdjustLRStrategy(StrEnum):
    spectral_norm = "spectral_norm"
    """Adjust based on spectral norm, for learning rate transfer across model scale."""

    rms_norm = "rms_norm"
    """Adjust based on RMS norm, for learning rate compatibility with Adam/AdamW (Kimi/Moonlight style: https://arxiv.org/abs/2502.16982)"""


@OptimConfig.register("muon")
@dataclass
class MuonConfig(MatrixAwareOptimConfig):
    """
    Configuration class for building a :class:`prejac.Muon` optimizer.

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix.

    Muon is only used for hidden weight layers. The input embedding, final output layer,
    and any internal gains or biases are optimized using AdamW.

    Muon supports FSDP and HSDP parallelism strategies. Flattened mesh dimensions (eg. "dp_ep"
    and "dp_cp") can be supported but are currently not implemented.
    """

    lr: float = 0.01
    """
    Base learning rate. For Muon, this will be scaled based on the matrix dimensions. For AdamW,
    this is the actual learning rate unless :attr:`aux_lr` is set, with no additional scaling.
    """

    aux_lr: float | None = None
    """Learning rate for auxiliary AdamW groups (embeddings, output head, and vectors).

    ``None`` inherits :attr:`lr`. The learning rate scheduler applies to each group's
    learning rate independently.
    """

    mu: float = 0.95
    """Momentum for Muon"""

    betas: Tuple[float, float] = (0.9, 0.95)
    """Betas for AdamW"""

    weight_decay: float = 0.1
    """Weight decay factor for non-embedding parameters"""

    embedding_weight_decay: float = 0.0
    """Weight decay factor for embeddings, including a tied output weight.

    Uses the auxiliary group's decay mode selected by :attr:`adam_weight_decay_mode`.
    Set this to :attr:`weight_decay` to apply the same decay coefficient to all parameters.
    """

    weight_decay_mode: WeightDecayMode = "adamw"
    """Select AdamW, AdamC, Hyperball (fixed initial matrix norm), or no decay."""

    adam_weight_decay_mode: WeightDecayMode | None = None
    """Override decay for Adam groups (embeddings, output head, and vectors).

    ``None`` inherits :attr:`weight_decay_mode`. Set to ``"none"`` to disable
    both weight decay and Hyperball projection for these groups.
    """

    ns_steps: int = 5
    """Number of Newton-Schulz iterations."""

    ns_method: Literal["gram", "standard"] = "gram"
    """Newton-Schulz implementation used to orthogonalize matrix updates."""

    epsilon: float = 1e-8
    """Numerical stability constant for matrix and AdamW updates."""

    nesterov: bool = False
    """Whether to use Nesterov momentum."""

    adjust_lr: MuonAdjustLRStrategy | None = MuonAdjustLRStrategy.rms_norm
    """How to adjust the learning rate for Muon updates."""

    @classmethod
    def optimizer(cls) -> type:
        return Muon

    def default_group_overrides(self, model: torch.nn.Module) -> list[OptimGroupOverride]:
        """
        Split the model parameters into Adam and Muon groups.
        Only >=2d, internal parameters are meant to be optimized with Muon.
        """
        assert isinstance(model, Transformer)
        params = self.categorize_parameters(model)

        # Matrix parameters are optimized with Muon.
        matrix_override = OptimGroupOverride(params=params["matrix"], opts=dict(algorithm="muon"))

        # Vector, embedding, and lm_head parameters are optimized with AdamW.
        embed_override = OptimGroupOverride(
            params=params["embed"],
            opts=dict(algorithm="adamw", weight_decay=self.embedding_weight_decay),
        )
        vector_override = OptimGroupOverride(params=params["vector"], opts=dict(algorithm="adamw"))
        lm_head_override = OptimGroupOverride(
            params=params["lm_head"], opts=dict(algorithm="adamw")
        )

        adam_groups = [vector_override, embed_override, lm_head_override]
        if self.aux_lr is not None:
            for group in adam_groups:
                group.opts["lr"] = self.aux_lr
        if self.adam_weight_decay_mode is not None:
            for group in adam_groups:
                group.opts["weight_decay_mode"] = self.adam_weight_decay_mode
                if self.adam_weight_decay_mode == "none":
                    group.opts["weight_decay"] = 0.0
        return [matrix_override, *adam_groups]

    def _optimizer_kwargs(self):
        kwargs = super()._optimizer_kwargs()
        kwargs.pop("aux_lr")
        kwargs.pop("embedding_weight_decay")
        kwargs.pop("adam_weight_decay_mode")
        return kwargs

    def build_parallelism_config(self) -> dict[str, DeviceMesh | None]:
        """
        Prepare device mesh for Muon optimizer based on the parallelism configuration.

        Muon requires a single 1D DeviceMesh for distributed training:
        - Single-device: Returns None
        - FSDP: Returns the DP mesh (parameter sharding mesh)
        - HSDP: Returns the DP shard mesh (the 1D sharded sub-mesh)

        Note: TP is not directly supported by Muon. For TP configurations,
        you may need to handle tensor parallelism separately.

        :returns: 1D DeviceMesh for distributed Muon, or None for single-device.
        """
        world_mesh = get_world_mesh()
        if world_mesh is None:
            return {"distributed_mesh": None}

        dim_names = world_mesh.mesh_dim_names
        if dim_names is None:
            raise RuntimeError("world mesh has no dimension names")

        # Check for HSDP (has both dp_replicate and dp_shard)
        has_dp_replicate = MeshDimName.dp_replicate in dim_names
        has_dp_shard = MeshDimName.dp_shard in dim_names
        has_tp = MeshDimName.tp in dim_names
        if has_tp:
            raise NotImplementedError("Tensor parallelism is not supported for Muon")

        parallelism_config: dict[str, DeviceMesh | None] = {}

        if has_dp_replicate and has_dp_shard:
            # HSDP configuration: use the shard mesh (1D sharded sub-mesh)
            parallelism_config["distributed_mesh"] = get_dp_shard_mesh(world_mesh)
        elif MeshDimName.dp in dim_names or any(d.startswith("dp") for d in dim_names):
            # FSDP configuration: use the DP mesh
            parallelism_config["distributed_mesh"] = get_dp_model_mesh(world_mesh)

        log.info(f"Muon parallelism_config: {parallelism_config}")
        return parallelism_config

    def create_optimizer(self, model: torch.nn.Module, strict: bool = True, **kwargs):
        """Create prejac Muon using this model's parameter groups and data-parallel mesh."""
        options = self._optimizer_kwargs()
        options.update(kwargs)
        parallelism_config = self.build_parallelism_config()
        optim = self.optimizer()(
            self.build_groups(model, strict=strict),
            **parallelism_config,
            **options,
        )
        return optim
