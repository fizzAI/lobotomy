"""Fixed-shape replay of a dense transformer stack during single-NPU or replicated training."""

import logging

import torch
from torch import nn

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.accelerator import resolve

from ..attention.backend import NPUFusionAttentionBackend
from ..dropout import VariancePreservingDropout
from ..feed_forward import FeedForward, UngatedFeedForward
from .block import TransformerBlock
from .model import Transformer


class NPUBlockGraph:
    """Capture just the blocks, leaving embeddings, label checks and the loss outside.

    The training loop must use persistent gradient buffers: the gradients returned
    by make_graphed_callables live in storage reused on the next backward pass.
    The sequential view shares the original parameters but isn't registered on the
    model, so it doesn't add checkpoint keys or change the optimizer's inputs.
    """

    def __init__(self, model: Transformer):
        if (
            type(model) is not Transformer
            or model.engrams
            or model.mtp is not None
            or model.final_attention_residual is not None
        ):
            raise OLMoConfigurationError("npu_graph requires a plain dense transformer stack")
        if model.ple_embeddings is not None:
            raise OLMoConfigurationError("npu_graph does not support per-layer embeddings")
        backends = []
        for block in model.blocks.values():
            if type(block) is not TransformerBlock or not isinstance(
                block.feed_forward, (FeedForward, UngatedFeedForward)
            ):
                raise OLMoConfigurationError(
                    "npu_graph requires dense blocks without token lookups"
                )
            backend = getattr(block.attention, "backend", None)
            if not isinstance(backend, NPUFusionAttentionBackend) or backend.dropout_p:
                raise OLMoConfigurationError("npu_graph requires npu_fusion without dropout")
            backends.append(backend)
        for module in model.blocks.modules():
            if isinstance(module, VariancePreservingDropout) or (
                isinstance(module, nn.Dropout) and module.p
            ):
                raise OLMoConfigurationError("npu_graph does not support dropout")
        for backend in backends:
            backend.sync_streams = True
        self.blocks = model.blocks
        self._replay: nn.Module | None = None
        self._shape: torch.Size | None = None

    # FIXME: we should (somehow?) avoid graphing a custom nn.Sequential() executor
    # to avoid disconnect between this and the actual transformer impl
    def __call__(
        self,
        model: Transformer,
        h: torch.Tensor,
        token_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if model.blocks is not self.blocks or not model.training or not h.requires_grad:
            raise RuntimeError("NPU block replay requires the original model in training mode")
        if h.dtype != torch.bfloat16 or h.device.type != "npu":
            raise RuntimeError("NPU block replay requires native BF16 residuals on Ascend")
        if self._replay is None:
            # Capture uses its sample input as a permanent staging buffer. Do not
            # let later replays overwrite an embedding activation needed by autograd.
            sample = h.detach().clone().requires_grad_()
            if token_embeddings is not None:
                sample_te = token_embeddings.detach().clone()
                if token_embeddings.requires_grad:
                    sample_te.requires_grad_()
                self._te_shape = token_embeddings.shape
                executor = _Blocks(self.blocks)
                self._replay = resolve(h.device).module.make_graphed_callables(
                    executor,
                    (sample, sample_te),
                    num_warmup_iters=2,
                    allow_unused_input=True,
                )
            else:
                self._te_shape = None
                self._replay = resolve(h.device).module.make_graphed_callables(
                    nn.Sequential(*self.blocks.values()), (sample,), num_warmup_iters=2
                )
            self._shape = h.shape
            logging.getLogger(__name__).info(
                "Captured %d Ascend blocks for residual shape %s", len(self.blocks), h.shape
            )
        if h.shape != self._shape:
            raise ValueError(f"NPU graph expected residual shape {self._shape}, got {h.shape}")
        if self._te_shape is None:
            return self._replay(h)
        if token_embeddings is None or token_embeddings.shape != self._te_shape:
            raise ValueError(
                f"NPU graph expected token embeddings shape {self._te_shape}, "
                f"got {None if token_embeddings is None else token_embeddings.shape}"
            )
        return self._replay(h, token_embeddings)


class _Blocks(nn.Module):
    """Pass token embeddings to every block so FiLM can read them during replay."""

    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(list(blocks.values()))

    def forward(self, h: torch.Tensor, token_embeddings: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            h = block(h, token_embeddings=token_embeddings)
        return h
