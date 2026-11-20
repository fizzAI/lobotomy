"""Hyperconnections: parallel residual streams with learned read and write gates."""

import torch
import torch.nn.functional as F
from torch import nn

from . import fusion
from .config import HyperConnectionConfig
from .gate import HyperGate


class HyperConnection(nn.Module):
    """Carries ``config.streams`` copies of the residual stream.

    ``forward`` reads the stream state that a branch will consume and returns
    the write gate and stream mixer matrix the branch must pass back to
    :meth:`update`. Splitting it this way lets the caller run the branch between
    the two calls without keeping the stream state alive.

    The whole computation is a handful of steps (normalize, gate, read-reduce,
    mix) but each step has a fused kernel variant that skips the others, so
    :mod:`.fusion` owns the fast paths and this class owns the general path.
    """

    def __init__(self, d_model, config, *, index=0, write=True, init_device="cpu", dtype=None):
        super().__init__()
        self.d_model, self.config = d_model, config
        streams = config.streams
        self.read = HyperGate(
            d_model, streams, config.read, role="read", index=index,
            device=init_device, dtype=dtype,
        )
        self.write_gate = (
            HyperGate(
                d_model, streams, config.write, role="write", index=index,
                device=init_device, dtype=dtype,
            ) if write else None
        )
        self.stream_weight = (
            nn.Parameter(torch.zeros(streams * d_model, device=init_device, dtype=dtype))
            if config.stream_affine else None
        )
        self.gate_layer_norm = (
            nn.LayerNorm(d_model, eps=config.eps, device=init_device, dtype=dtype)
            if config.gate_norm == "per_stream_layer_norm" else None
        )
        self.mixer_base = None
        self.mixer_scale = None
        self.mixer_projection = None
        if write and config.mixer.kind == "unconstrained":
            self.mixer_base = nn.Parameter(torch.eye(streams, device=init_device, dtype=dtype))
            if config.mixer.generator == "linear":
                self.mixer_scale = (
                    self.read.scale if config.uses_shared_scale
                    else nn.Parameter(torch.full((1,), 0.01, device=init_device, dtype=dtype))
                )
                in_size = d_model if config.mixer.context == "per_stream" else streams * d_model
                out_size = streams if config.mixer.context == "per_stream" else streams * streams
                self.mixer_projection = nn.Linear(
                    in_size, out_size, bias=False, device=init_device, dtype=dtype
                )
                nn.init.zeros_(self.mixer_projection.weight)

    def reset_parameters(self, *, generator=None, std=0.02):
        self.read.reset_parameters(generator=generator, std=std)
        if self.write_gate is not None:
            self.write_gate.reset_parameters(generator=generator, std=std)
        if self.stream_weight is not None:
            nn.init.zeros_(self.stream_weight)
        if self.gate_layer_norm is not None:
            self.gate_layer_norm.reset_parameters()
        if self.mixer_base is not None:
            with torch.no_grad():
                self.mixer_base.copy_(torch.eye(
                    self.config.streams, device=self.mixer_base.device, dtype=self.mixer_base.dtype
                ))
                if self.mixer_scale is not None:
                    self.mixer_scale.fill_(0.01)
                    nn.init.zeros_(self.mixer_projection.weight)

    def forward(self, residual):
        """Return ``(mixed, write, matrix)`` for the next branch.

        ``mixed`` is the residual-width input the branch should use, ``write``
        is the gate to pass to :meth:`update`, and ``matrix`` recombines the
        streams, or is ``None`` when the streams are not mixed or a fused kernel
        already did it.
        """
        config = self.config
        state = residual.unflatten(-1, (config.streams, self.d_model))

        fused = fusion.run_identity_mix(self, residual)
        if fused is not None:
            mixed, write = fused
            return mixed, write, None

        normalized, values = gate_features(
            state,
            config=config,
            layer_norm=self.gate_layer_norm,
            stream_weight=self.stream_weight,
            needs_gate_input=self._needs_gate_input,
        )
        gate, write, mixed = self._read_and_write_gates(residual, normalized)
        if mixed is None:
            mixed = fusion.read_streams(
                values, gate,
                streams=config.streams,
                reduction=config.read_reduction,
                kernel_backend=config.kernel_backend,
            )
        matrix = self._mixer_matrix(normalized)
        if self.stream_weight is None:
            mixed = mixed.to(state.dtype)
        return mixed, write, matrix

    def update(self, residual, output, write, matrix):
        """Write a branch ``output`` back into every stream."""
        return fusion.update_streams(
            residual, output, write, matrix,
            streams=self.config.streams,
            kernel_backend=self.config.kernel_backend,
        )

    @property
    def _needs_gate_input(self) -> bool:
        return (
            self.read.projection is not None
            or (self.write_gate is not None and self.write_gate.projection is not None)
            or self.mixer_projection is not None
        )

    def _read_and_write_gates(self, residual, normalized):
        """Return ``(gate, write, mixed)``; ``mixed`` is set only when fused."""
        if not fusion.combined_gate_ready(self, residual):
            gate = self.read(normalized)
            write = self.write_gate(normalized) if self.write_gate is not None else None
            return gate, write, None
        read_projection = self.read.projection
        write_projection = self.write_gate.projection
        gate_input = (
            normalized if self.read.config.context == "per_stream" else normalized.flatten(-2)
        )
        weights = torch.cat((read_projection.weight, write_projection.weight), dim=0)
        projections = F.linear(gate_input.to(read_projection.weight.dtype), weights)
        fused = fusion.run_identity_read(self, residual, projections)
        if fused is not None:
            mixed, write = fused
            return None, write, mixed
        read_logits, write_logits = projections.split(
            (read_projection.out_features, write_projection.out_features), dim=-1
        )
        gate = self.read(normalized, projected=read_logits)
        write = self.write_gate(normalized, projected=write_logits)
        return gate, write, None

    def _mixer_matrix(self, normalized):
        matrix = self.mixer_base
        if self.mixer_projection is None:
            return matrix
        streams = self.config.streams
        context = self.config.mixer.context
        x = normalized if context == "per_stream" else normalized.flatten(-2)
        dynamic = self.mixer_projection(x.to(self.mixer_projection.weight.dtype))
        if context == "all_streams":
            dynamic = dynamic.unflatten(-1, (streams, streams))
        return matrix + self.mixer_scale * dynamic.tanh()


def gate_features(state, *, config, layer_norm, stream_weight, needs_gate_input):
    """Normalize the stream state for the gates and for the read reduction.

    Returns ``(normalized, values)``. ``normalized`` feeds the gate and mixer
    projections, and is ``None`` when no projection exists. ``values`` are the
    streams the read gate multiplies; they can differ from ``normalized``
    because ``read_norm`` and ``stream_affine`` affect the read but not the
    gates.
    """
    normalized = _normalize_state(state, config, layer_norm) if needs_gate_input else None
    if stream_weight is not None:
        if normalized is None:
            normalized = _per_stream_rms(state, config.eps)
        scaled = (normalized.flatten(-2) * (1 + stream_weight.float())).to(stream_weight.dtype)
        values = scaled.unflatten(-1, state.shape[-2:])
        return values, values
    if config.read_norm != "per_stream_rms":
        return normalized, state
    if normalized is not None and config.gate_norm == "per_stream_rms":
        return normalized, normalized.to(state.dtype)
    return normalized, _per_stream_rms(state, config.eps).to(state.dtype)


def _normalize_state(state, config, layer_norm):
    if config.gate_norm == "per_stream_layer_norm":
        return layer_norm(state.to(layer_norm.weight.dtype))
    if config.gate_norm == "per_stream_rms":
        return _per_stream_rms(state, config.eps)
    streams, width = state.shape[-2], state.shape[-1]
    return F.rms_norm(
        state.flatten(-2).float(), (streams * width,), eps=config.eps
    ).unflatten(-1, (streams, width))


def _per_stream_rms(state, eps):
    return F.rms_norm(state.float(), (state.shape[-1],), eps=eps)