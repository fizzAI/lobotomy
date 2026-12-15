import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from lobotomy.config import Config
from lobotomy.config.exceptions import OLMoConfigurationError

from ..param import mark_hyperball_exempt


@dataclass
class DynamicConvConfig(Config):
    """Input-dependent, causal Q/K/V convolutions.

    ``rank`` is the rank of the input-dependent weight generator, and ``width``
    includes the current position. Separate generators are used for Q, K, and V.
    """

    width: int = 4
    rank: int = 16

    def num_params(self, d_model: int, channels: int) -> int:
        if self.width < 1 or self.rank < 1:
            raise OLMoConfigurationError("dynamic convolution width and rank must be positive")
        return d_model * self.rank + (self.rank + 1) * self.width * channels


class DynamicShortConv(nn.Module):
    def __init__(
        self,
        d_model: int,
        channels: int,
        config: DynamicConvConfig,
        *,
        dtype: torch.dtype,
        init_device: str,
    ):
        super().__init__()
        config.num_params(d_model, channels)
        self.width = config.width
        self.rank = config.rank
        self.channels = channels
        self.proj_in = nn.Linear(d_model, config.rank, bias=False, dtype=dtype, device=init_device)
        self.proj_out = nn.Parameter(
            torch.empty(config.rank, config.width * channels, dtype=dtype, device=init_device)
        )
        mark_hyperball_exempt(self, "proj_out")
        self.filter_bias = nn.Parameter(
            torch.empty(config.width, channels, dtype=dtype, device=init_device)
        )
        self.reset_parameters()

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        with torch.no_grad():
            nn.init.normal_(
                self.proj_in.weight, std=self.proj_in.in_features**-0.5, generator=generator
            )
            nn.init.zeros_(self.proj_out)
            bound = self.width**-0.5
            nn.init.uniform_(self.filter_bias, -bound, bound, generator=generator)

    def forward(
        self,
        values: torch.Tensor,
        context: torch.Tensor,
        cu_doc_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = self.proj_in(context)
        if (
            values.is_cuda
            and cu_doc_lens is None
            and values.dtype in (torch.bfloat16, torch.float32)
        ):
            return self._triton(values, z)
        return self._reference(values, z, cu_doc_lens)

    def _triton(self, values: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        try:
            from lobotomy.modeling.kernels.cuda.dynamic_conv1d.lowrank import (
                lowrank_dynamic_convolution,
            )
        except ImportError as exc:
            raise RuntimeError("Dynamic convolution on CUDA requires Triton") from exc
        _, length, channels = values.shape
        z = z.to(values.dtype)
        padded_length = (length + 127) // 128 * 128
        padded_channels = (channels + 127) // 128 * 128
        padded_rank = max(16, 2 ** math.ceil(math.log2(self.rank + 1))) - 1
        x = F.pad(values, (0, padded_channels - channels, 0, padded_length - length))
        z = F.pad(z, (0, padded_rank - self.rank, 0, padded_length - length))
        weights = F.pad(
            self.proj_out.to(z.dtype).reshape(self.rank, self.width, channels),
            (0, padded_channels - channels, 0, 0, 0, padded_rank - self.rank),
        )
        bias = F.pad(self.filter_bias.to(z.dtype), (0, padded_channels - channels))
        out = lowrank_dynamic_convolution(
            x.contiguous(),
            z.contiguous(),
            weights.reshape(padded_rank, -1).contiguous(),
            bias.contiguous(),
            residual=True,
        )
        return out[:, :length, :channels].contiguous()

    def _reference(
        self, values: torch.Tensor, z: torch.Tensor, cu_doc_lens: torch.Tensor | None
    ) -> torch.Tensor:
        batch, length, _ = values.shape
        doc_ids = None
        if cu_doc_lens is not None:
            positions = torch.arange(batch * length, device=values.device)
            doc_ids = torch.bucketize(positions, cu_doc_lens.to(values.device)[1:], right=True)
            doc_ids = doc_ids.reshape(batch, length)
        result = values.float()
        for tap in range(self.width):
            shifted = F.pad(values[:, : max(length - tap, 0)], (0, 0, tap, 0))[:, :length]
            if doc_ids is not None and tap:
                previous = F.pad(doc_ids[:, : max(length - tap, 0)], (tap, 0), value=-1)[:, :length]
                shifted = shifted * (doc_ids == previous).unsqueeze(-1)
            weight = F.linear(
                z.float(),
                self.proj_out.view(self.rank, self.width, self.channels)[:, tap].float().T,
                self.filter_bias[tap].float(),
            )
            result = result + shifted.float() * weight
        return result.to(values.dtype)
