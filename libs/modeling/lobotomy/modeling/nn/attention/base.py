from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

import torch
from torch import nn

from lobotomy.config import Registrable

from ..buffer_cache import BufferCache
from ..config import ModuleConfig

if TYPE_CHECKING:
    from lobotomy.modeling.nn.transformer.init import InitMethod


class SequenceMixer(nn.Module):
    """
    Base class for sequence mixing modules (e.g. attention, recurrent, convolution, etc.).
    """

    @abstractmethod
    def num_flops_per_token(self, seq_len: int) -> int:
        raise NotImplementedError

    @abstractmethod
    def init_weights(
        self,
        *,
        init_method: "InitMethod",
        d_model: int,
        block_idx: int,
        num_blocks: int,
        std: float = 0.02,
        generator: torch.Generator | None = None,
    ) -> None:
        raise NotImplementedError


SeqMixer = TypeVar("SeqMixer", bound=SequenceMixer)


@dataclass
class SequenceMixerConfig[SeqMixer: SequenceMixer](ModuleConfig, Registrable):
    def num_params(self, d_model: int) -> int:
        raise NotImplementedError

    def build(
        self,
        d_model: int,
        *,
        layer_idx: int,
        n_layers: int,
        init_device: str = "cpu",
        cache: BufferCache | None = None,
    ) -> SeqMixer:
        raise NotImplementedError
