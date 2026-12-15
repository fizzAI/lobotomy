"""Read and write gates for a hyperconnected residual stream."""

import torch
import torch.nn.functional as F
from torch import nn

from ..param import mark_hyperball_exempt


@torch.library.custom_op("lobotomy::hyper_gate_scalar_sigmoid", mutates_args=())
def _scalar_sigmoid(logits: torch.Tensor) -> torch.Tensor:
    """Materialize a gate before it broadcasts across the residual channels."""
    return logits.sigmoid()


@_scalar_sigmoid.register_fake
def _fake_scalar_sigmoid(logits):
    return torch.empty_like(logits)


def _save_scalar_sigmoid(ctx, inputs, output):
    del inputs
    ctx.save_for_backward(output)


def _scalar_sigmoid_backward(ctx, grad):
    return torch.ops.aten.sigmoid_backward.default(grad, ctx.saved_tensors[0])


_scalar_sigmoid.register_autograd(_scalar_sigmoid_backward, setup_context=_save_scalar_sigmoid)


class HyperGate(nn.Module):
    """Per-stream gate weights produced from the normalized stream state.

    Three ways of producing the gate logits are supported, and they differ in
    which parameters exist:

    * ``static``: only a learned ``base``, no dependence on the input.
    * ``linear``: ``base`` plus ``scale * projection(input)``.
    * ``low_rank_mlp``: like ``linear``, but the projection is factored through
      a ``down`` linear of size ``rank`` followed by ``silu``.

    The logits are shaped ``(..., streams, channels)`` where ``channels`` is 1
    for scalar granularity and the model width for elementwise granularity.
    ``context`` decides whether the gate for each stream sees only that stream
    (``per_stream``) or the whole flattened state (``all_streams``).
    """

    def __init__(self, width, streams, config, *, role, index, device, dtype):
        super().__init__()
        self.width, self.streams, self.config = width, streams, config
        self.role, self.index = role, index
        self.channels = width if config.granularity == "elementwise" else 1
        output_size = self.channels if config.context == "per_stream" else streams * self.channels
        input_size = width if config.context == "per_stream" else streams * width
        self.base = (
            nn.Parameter(torch.zeros(streams, self.channels, device=device, dtype=dtype))
            if config.learned_base
            else None
        )
        self.scale = (
            nn.Parameter(torch.full((1,), 0.01, device=device, dtype=dtype))
            if config.generator != "static" and config.scale_mode == "learned"
            else None
        )
        self.down = None
        self.projection = None
        if config.generator == "low_rank_mlp":
            rank = config.rank or max(1, width // 8)
            self.down = nn.Linear(input_size, rank, bias=False, device=device, dtype=dtype)
            self.projection = nn.Linear(rank, output_size, bias=False, device=device, dtype=dtype)
        elif config.generator == "linear":
            self.projection = nn.Linear(
                input_size, output_size, bias=False, device=device, dtype=dtype
            )
        self.reset_parameters()

    def reset_parameters(self, *, generator=None, std=0.02):
        with torch.no_grad():
            if self.base is not None:
                self.base.zero_()
            if self.base is not None and self.config.activation in ("identity", "base_plus_tanh"):
                if self.role == "write":
                    self.base.fill_(1)
                else:
                    self.base[self.index % self.streams].fill_(1)
            if self.base is not None and self.config.activation not in (
                "identity",
                "base_plus_tanh",
            ):
                mark_hyperball_exempt(self, "base")
            if self.scale is not None:
                self.scale.fill_(0.01)
        for linear in (self.down, self.projection):
            if linear is not None:
                if self.config.activation == "base_plus_tanh" and linear is self.projection:
                    nn.init.zeros_(linear.weight)
                    mark_hyperball_exempt(self, "projection.weight")
                else:
                    nn.init.normal_(linear.weight, std=std, generator=generator)

    def forward(self, normalized, *, projected=None):
        """Compute gate weights.

        ``projected`` lets a caller that already ran the projection (possibly
        fused with another gate's projection) skip it here.
        """
        if self.projection is None:
            if self.config.activation == "base_plus_tanh":
                return self.base
            return self._activate(self.base)
        logits = self._logits(normalized, projected)
        if self.config.activation == "base_plus_tanh":
            dynamic = logits.tanh()
            if self.scale is not None:
                dynamic = self.scale * dynamic
            return self.base + dynamic
        if self.scale is not None:
            logits = self.scale * logits
        if self.base is not None:
            logits = logits + self.base
        return self._activate(logits)

    def _logits(self, normalized, projected):
        if projected is not None:
            logits = projected
        else:
            x = _gate_input(normalized, self.config).to(self.projection.weight.dtype)
            if self.down is not None:
                x = F.silu(self._scale_down(self.down(x)))
            logits = self.projection(x)
        if self.down is None and self.config.scale_mode == "divide_streams":
            logits = logits / self.streams
        if self.config.context == "all_streams":
            logits = logits.unflatten(-1, (self.streams, self.channels))
        return logits

    def _scale_down(self, x):
        return x / self.streams if self.config.scale_mode == "divide_streams" else x

    def _activate(self, logits):
        if self.config.activation == "identity":
            return logits
        if (
            torch.compiler.is_compiling()
            and logits.device.type == "npu"
            and logits.dtype == torch.bfloat16
            and logits.shape[-2:] == (4, 1)
        ):
            # DVM otherwise fuses sigmoid into the stream update after broadcasting,
            # evaluating it across the full residual width rather than once per gate.
            gate = _scalar_sigmoid(logits)
        else:
            gate = logits.sigmoid()
        return 2 * gate if self.config.activation == "sigmoid_x2" else gate


def _gate_input(normalized, config):
    return normalized if config.context == "per_stream" else normalized.flatten(-2)
