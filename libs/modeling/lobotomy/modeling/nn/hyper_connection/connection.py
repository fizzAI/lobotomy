"""Hyperconnections: parallel residual streams with learned read and write gates."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from lobotomy.runtime.accelerator import resolve

from ...kernels._triton import npu_triton_ready
from ..param import mark_hyperball_exempt
from ..residual_stream import ResidualConnection
from . import fusion
from .gate import HyperGate


class HyperWrite(NamedTuple):
    """What a hyperconnection hands back for the write half of a branch.

    The handle type for :class:`HyperConnection`. A caller only ever passes it
    back to :meth:`HyperConnection.update`.

    ``residual`` is set when :meth:`read` fused the stream read and left the residual
    gradient to be completed by the matching update. :meth:`update` must then use it as
    the residual, which is why it carries ``source``, the state the caller read from.
    """

    gate: torch.Tensor
    matrix: torch.Tensor | None
    residual: torch.Tensor | None = None
    source: torch.Tensor | None = None


class StreamRead(ResidualConnection):
    """Reduces parallel streams back to one residual-width vector.

    Used at the end of a model that carries hyperconnected streams, so the LM
    head sees a single residual width. It only reads: there is no state to write
    back, so :meth:`update` is not implemented.
    """

    def __init__(self, d_model, config, *, index=0, init_device="cpu", dtype=None):
        super().__init__()
        self.d_model, self.config = d_model, config
        streams = config.streams
        self.read_gate = HyperGate(
            d_model,
            streams,
            config.read,
            role="read",
            index=index,
            device=init_device,
            dtype=dtype,
        )
        self.stream_weight = (
            nn.Parameter(torch.zeros(streams * d_model, device=init_device, dtype=dtype))
            if config.stream_affine
            else None
        )
        self.gate_layer_norm = (
            nn.LayerNorm(d_model, eps=config.eps, device=init_device, dtype=dtype)
            if config.gate_norm == "per_stream_layer_norm"
            else None
        )

    def reset_parameters(self, *, generator=None, std=0.02):
        self.read_gate.reset_parameters(generator=generator, std=std)
        if self.stream_weight is not None:
            nn.init.zeros_(self.stream_weight)
        if self.gate_layer_norm is not None:
            self.gate_layer_norm.reset_parameters()

    def read(self, residual):
        """Return ``(mixed, None)`` for the state read off every stream."""
        config = self.config
        state = residual.unflatten(-1, (config.streams, self.d_model))
        normalized, values = gate_features(
            state,
            config=config,
            layer_norm=self.gate_layer_norm,
            stream_weight=self.stream_weight,
            needs_gate_input=self.read_gate.projection is not None,
        )
        mixed = fusion.read_streams(
            values,
            self.read_gate(normalized),
            streams=config.streams,
            reduction=config.read_reduction,
            kernel_backend=config.kernel_backend,
        )
        if self.stream_weight is None:
            mixed = mixed.to(state.dtype)
        return mixed, None


class HyperConnection(ResidualConnection):
    """Carries ``config.streams`` copies of the residual stream.

    :meth:`read` returns the stream state that a branch will consume and the
    :class:`HyperWrite` the branch must pass back to :meth:`update`. Splitting it
    this way lets the caller run the branch between the two calls without keeping
    the stream state alive.

    The whole computation is a handful of steps (normalize, gate, read-reduce,
    mix) but each step has a fused kernel variant that skips the others, so
    :mod:`.fusion` owns the fast paths and this class owns the general path.

    ``alpha`` and ``dropout`` configure how a branch output enters the streams,
    the same way they do for a plain :class:`..residual_stream.ResidualStream`.
    """

    def __init__(
        self,
        d_model,
        config,
        *,
        index=0,
        init_device="cpu",
        dtype=None,
        alpha: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model, self.config = d_model, config
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        streams = config.streams
        self.read_gate = HyperGate(
            d_model,
            streams,
            config.read,
            role="read",
            index=index,
            device=init_device,
            dtype=dtype,
        )
        self.write_gate = HyperGate(
            d_model,
            streams,
            config.write,
            role="write",
            index=index,
            device=init_device,
            dtype=dtype,
        )
        self.stream_weight = (
            nn.Parameter(torch.zeros(streams * d_model, device=init_device, dtype=dtype))
            if config.stream_affine
            else None
        )
        self.gate_layer_norm = (
            nn.LayerNorm(d_model, eps=config.eps, device=init_device, dtype=dtype)
            if config.gate_norm == "per_stream_layer_norm"
            else None
        )
        self.mixer_base = None
        self.mixer_scale = None
        self.mixer_projection = None
        if config.mixer.kind == "unconstrained":
            self.mixer_base = nn.Parameter(torch.eye(streams, device=init_device, dtype=dtype))
            if config.mixer.generator == "linear":
                self.mixer_scale = (
                    self.read_gate.scale
                    if config.uses_shared_scale
                    else nn.Parameter(torch.full((1,), 0.01, device=init_device, dtype=dtype))
                )
                in_size = d_model if config.mixer.context == "per_stream" else streams * d_model
                out_size = streams if config.mixer.context == "per_stream" else streams * streams
                self.mixer_projection = nn.Linear(
                    in_size, out_size, bias=False, device=init_device, dtype=dtype
                )
                mark_hyperball_exempt(self, "mixer_projection.weight")
                nn.init.zeros_(self.mixer_projection.weight)

    def reset_parameters(self, *, generator=None, std=0.02):
        self.read_gate.reset_parameters(generator=generator, std=std)
        self.write_gate.reset_parameters(generator=generator, std=std)
        if self.stream_weight is not None:
            nn.init.zeros_(self.stream_weight)
        if self.gate_layer_norm is not None:
            self.gate_layer_norm.reset_parameters()
        if self.mixer_base is not None:
            with torch.no_grad():
                self.mixer_base.copy_(
                    torch.eye(
                        self.config.streams,
                        device=self.mixer_base.device,
                        dtype=self.mixer_base.dtype,
                    )
                )
                if self.mixer_scale is not None:
                    self.mixer_scale.fill_(0.01)
                    nn.init.zeros_(self.mixer_projection.weight)

    def read(self, residual):
        """Return ``(mixed, HyperWrite)`` for the next branch."""
        config = self.config
        state = residual.unflatten(-1, (config.streams, self.d_model))

        fused = fusion.run_identity_mix(self, residual)
        if fused is not None:
            mixed, write, passthrough = fused
            return mixed, HyperWrite(write, None, passthrough, residual)

        projections = fusion.run_gate_projection(self, state)
        if projections is not None:
            fused = fusion.run_identity_read(self, residual, projections)
            if fused is not None:
                mixed, write = fused
                return mixed, HyperWrite(write, None)
            read_projection = self.read_gate.projection
            write_projection = self.write_gate.projection
            assert read_projection is not None
            assert write_projection is not None
            read_logits, write_logits = projections.split(
                (read_projection.out_features, write_projection.out_features), dim=-1
            )
            gate = self.read_gate(state, projected=read_logits)
            write = self.write_gate(state, projected=write_logits)
            mixed = fusion.read_streams(
                state,
                gate,
                streams=config.streams,
                reduction=config.read_reduction,
                kernel_backend=config.kernel_backend,
            )
            if self.stream_weight is None:
                mixed = mixed.to(state.dtype)
            return mixed, HyperWrite(write, None)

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
                values,
                gate,
                streams=config.streams,
                reduction=config.read_reduction,
                kernel_backend=config.kernel_backend,
            )
        matrix = self._mixer_matrix(normalized)
        if self.stream_weight is None:
            mixed = mixed.to(state.dtype)
        return mixed, HyperWrite(write, matrix)

    def update(self, residual, output, handle: HyperWrite):
        """Write a branch ``output`` back into every stream."""
        if handle.residual is not None and residual is handle.source:
            residual = handle.residual
        return fusion.update_streams(
            residual,
            self.dropout(output) * self.alpha,
            handle.gate,
            handle.matrix,
            streams=self.config.streams,
            kernel_backend=self.config.kernel_backend,
        )

    @property
    def _needs_gate_input(self) -> bool:
        return (
            self.read_gate.projection is not None
            or self.write_gate.projection is not None
            or self.mixer_projection is not None
        )

    def _read_and_write_gates(self, residual, normalized):
        """Return ``(gate, write, mixed)``; ``mixed`` is set only when fused."""
        if not fusion.combined_gate_ready(self, residual):
            return self.read_gate(normalized), self.write_gate(normalized), None
        read_projection = self.read_gate.projection
        write_projection = self.write_gate.projection
        gate_input = (
            normalized if self.read_gate.config.context == "per_stream" else normalized.flatten(-2)
        )
        weights = torch.cat((read_projection.weight, write_projection.weight), dim=0)
        device_type = gate_input.device.type
        # A BF16 input widened to FP32 would just be cast back by BF16 autocast.
        if not (
            gate_input.dtype == torch.bfloat16
            and weights.dtype == torch.float32
            and torch.amp.is_autocast_available(device_type)
            and torch.is_autocast_enabled(device_type)
            and torch.get_autocast_dtype(device_type) == gate_input.dtype
        ):
            gate_input = gate_input.to(weights.dtype)
        projections = F.linear(gate_input, weights)
        fused = fusion.run_identity_read(self, residual, projections)
        if fused is not None:
            mixed, write = fused
            return None, write, mixed
        read_logits, write_logits = projections.split(
            (read_projection.out_features, write_projection.out_features), dim=-1
        )
        gate = self.read_gate(normalized, projected=read_logits)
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
    fused = _fused_full_state_rms(state, streams * width, config.eps)
    if fused is not None:
        return fused.unflatten(-1, (streams, width))
    return F.rms_norm(state.flatten(-2).float(), (streams * width,), eps=config.eps).unflatten(
        -1, (streams, width)
    )


def _fused_full_state_rms(state, width, eps):
    """The gate RMS norm in the residual dtype, when the device prefers the fused kernel.

    Returns ``None`` to keep the native fp32 path. The fused kernel accumulates in fp32
    and rounds to the residual dtype, which is what the gate projection consumes anyway
    (it casts the normalized state to the weight dtype), so the fp32 materialisation and
    its slow backward on some devices are skipped without a meaningful numerical change.
    """
    if (
        state.dtype not in (torch.float32, torch.bfloat16)
        or not resolve(state.device).prefers_fused_rms_norm
        or not npu_triton_ready("the fused gate RMS norm")
    ):
        return None
    try:
        from ...kernels.npu.rms_norm import fused_rms_norm
    except ImportError:
        return None
    return fused_rms_norm(state.flatten(-2), (width,), eps)


def _per_stream_rms(state, eps):
    return F.rms_norm(state.float(), (state.shape[-1],), eps=eps)
