from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from lobotomy.config import Config
from lobotomy.config.exceptions import OLMoConfigurationError


@dataclass
class GatedResidualConfig(Config):
    num_streams: int = 4
    rank: int | None = None
    eps: float = 1e-6

    def __post_init__(self):
        for name, value in (("num_streams", self.num_streams), ("rank", self.rank)):
            if value is None and name == "rank":
                continue
            if type(value) is not int or value < 1:
                raise OLMoConfigurationError(f"gated residual {name} must be a positive integer")
        if not 0 < self.eps < float("inf"):
            raise OLMoConfigurationError("gated residual eps must be finite and positive")

    def resolved_rank(self, d_model: int) -> int:
        return self.rank if self.rank is not None else max(1, d_model // 8)

    def num_params(self, d_model: int, *, write: bool = True) -> int:
        width = self.num_streams * d_model
        return width * (1 + 2 * self.resolved_rank(d_model) + (self.num_streams if write else 0))


class GatedResidual(nn.Module):
    def __init__(
        self,
        d_model: int,
        config: GatedResidualConfig,
        *,
        write: bool = True,
        init_device: str = "cpu",
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_streams = config.num_streams
        self.rank = config.resolved_rank(d_model)
        self.eps = config.eps
        width = self.num_streams * d_model
        self.weight = nn.Parameter(torch.zeros(width, device=init_device, dtype=dtype))
        self.down = nn.Linear(width, self.rank, bias=False, device=init_device, dtype=dtype)
        self.up = nn.Linear(self.rank, width, bias=False, device=init_device, dtype=dtype)
        self.inject = (
            nn.Linear(width, self.num_streams, bias=False, device=init_device, dtype=dtype)
            if write
            else None
        )

    def reset_parameters(self, *, generator: torch.Generator | None = None, std: float = 0.02):
        nn.init.zeros_(self.weight)
        for projection in (self.down, self.up, self.inject):
            if projection is not None:
                nn.init.normal_(projection.weight, std=std, generator=generator)

    def forward(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        branches = residual.unflatten(-1, (self.num_streams, self.d_model)).float()
        normalized = branches * torch.rsqrt(branches.square().mean(-1, keepdim=True) + self.eps)
        normalized = (normalized.flatten(-2) * (1 + self.weight.float())).to(self.down.weight.dtype)
        gates = torch.sigmoid(self.up(F.silu(self.down(normalized) / self.num_streams)))
        mixed = (gates * normalized).unflatten(-1, (self.num_streams, self.d_model)).mean(-2)
        injection = (
            2 * torch.sigmoid(self.inject(normalized) / self.num_streams)
            if self.inject is not None
            else None
        )
        return mixed, injection

    def write(
        self, residual: torch.Tensor, output: torch.Tensor, injection: torch.Tensor
    ) -> torch.Tensor:
        update = (output.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
        return residual + update.to(residual.dtype)
