import itertools
from dataclasses import dataclass

import torch

from lobotomy.runtime.dtypes import DType

from ..mamba_core import Mamba2 as Mamba2Core
from .base import SequenceMixer, SequenceMixerConfig


class Mamba2(SequenceMixer):
    def __init__(self, d_model, **kwargs):
        super().__init__()
        self.mixer = Mamba2Core(d_model, **kwargs)

    def forward(self, x, cu_doc_lens=None, **kwargs):
        if cu_doc_lens is None:
            return self.mixer(x)[0]
        flat = x.reshape(1, -1, x.shape[-1])
        cuts = cu_doc_lens.tolist()
        pieces = [
            self.mixer(flat[:, start:end])[0]
            for start, end in itertools.pairwise(cuts)
            if end > start
        ]
        return torch.cat(pieces, 1).view_as(x) if pieces else x

    def init_weights(self, **kwargs):
        self.mixer.reset_parameters()
        torch.nn.init.normal_(self.mixer.in_proj.weight, std=kwargs.get("std", 0.02))
        torch.nn.init.normal_(self.mixer.out_proj.weight, std=kwargs.get("std", 0.02))

    def num_flops_per_token(self, seq_len):
        return 6 * sum(p.numel() for p in self.parameters())

    def apply_tp(self, *args, **kwargs):
        raise NotImplementedError("Mamba-2 tensor parallelism is not supported")

    def apply_cp(self, *args, **kwargs):
        raise NotImplementedError("Mamba-2 context parallelism is not supported")


@SequenceMixerConfig.register("mamba2")
@dataclass
class Mamba2Config(SequenceMixerConfig[Mamba2]):
    state_size: int = 128
    head_dim: int = 64
    expand: int = 2
    groups: int = 1
    conv_size: int = 4
    backend: str = "auto"
    dtype: DType = DType.float32

    def build(self, d_model, *, layer_idx=0, n_layers=1, init_device="cpu", cache=None):
        kwargs = self.as_dict(recurse=False)
        kwargs.pop("type", None)
        kwargs.pop("dtype")
        with torch.device(init_device):
            model = Mamba2(d_model, **kwargs)
        return model.to(dtype=self.dtype.as_pt())

    def num_params(self, d_model):
        return sum(p.numel() for p in self.build(d_model, init_device="meta").parameters())
