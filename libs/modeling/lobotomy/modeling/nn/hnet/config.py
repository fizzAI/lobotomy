from dataclasses import dataclass, field
from typing import Any

import torch

from lobotomy.modeling.nn.config import ModelConfig
from lobotomy.config import Config
from lobotomy.runtime.dtypes import DType


@dataclass
class HNetStageConfig(Config):
    width: int
    compression_ratio: float = 4.0
    ratio_loss_weight: float = 0.03
    encoder: list[dict[str, Any]] = field(
        default_factory=lambda: [{"kind": "mamba2"} for _ in range(4)]
    )
    decoder: list[dict[str, Any]] = field(
        default_factory=lambda: [{"kind": "mamba2"} for _ in range(4)]
    )


@dataclass
class HNetConfig(ModelConfig):
    vocab_size: int = 259
    stages: list[HNetStageConfig] = field(default_factory=lambda: [HNetStageConfig(256)])
    backbone_width: int = 512
    backbone: list[dict[str, Any]] = field(
        default_factory=lambda: [{"kind": "attention", "n_heads": 8} for _ in range(8)]
    )
    dtype: DType = DType.float32
    tie_word_embeddings: bool = True
    init_seed: int = 12536
    special_tokens: dict[str, int] = field(default_factory=dict)
    stage_lr_multipliers: list[float] | None = None
    routing_version: str = "chunk_end_v1"

    def core_config(self):
        from dataclasses import asdict

        if not self.stages or self.routing_version != "chunk_end_v1":
            raise ValueError("H-Net requires stages and chunk_end_v1 routing")
        return {
            "vocab_size": self.vocab_size,
            "stages": [asdict(s) for s in self.stages],
            "backbone": {"width": self.backbone_width, "blocks": self.backbone},
            "tie_word_embeddings": self.tie_word_embeddings,
            "routing_version": self.routing_version,
        }

    def build(self, *, init_device="cpu"):
        from .model import HNet

        with torch.device(init_device):
            model = HNet(self)
        return model.to(dtype=self.dtype.as_pt())

    @property
    def num_params(self):
        return self.build(init_device="meta").num_params

    @property
    def num_non_embedding_params(self):
        return self.num_params - self.vocab_size * self.stages[0].width

    @property
    def mtp(self):
        return None
