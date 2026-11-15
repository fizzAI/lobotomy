from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from lobotomy.config import Config
from lobotomy.config.exceptions import OLMoConfigurationError


@dataclass
class HyperGateConfig(Config):
    granularity: Literal["scalar", "elementwise"] = "scalar"
    generator: Literal["static", "linear", "low_rank_mlp"] = "linear"
    context: Literal["per_stream", "all_streams"] = "all_streams"
    activation: Literal["identity", "sigmoid", "sigmoid_x2", "base_plus_tanh"] = "sigmoid"
    rank: int | None = None
    learned_base: bool = True
    scale_mode: Literal["learned", "divide_streams", "none"] = "learned"

    def validate(self):
        for name, allowed in (
            ("granularity", ("scalar", "elementwise")),
            ("generator", ("static", "linear", "low_rank_mlp")),
            ("context", ("per_stream", "all_streams")),
            ("activation", ("identity", "sigmoid", "sigmoid_x2", "base_plus_tanh")),
            ("scale_mode", ("learned", "divide_streams", "none")),
        ):
            if getattr(self, name) not in allowed:
                raise OLMoConfigurationError(
                    f"Invalid hyperconnection gate {name}: {getattr(self, name)}"
                )
        if self.rank is not None and (type(self.rank) is not int or self.rank < 1):
            raise OLMoConfigurationError("Hyperconnection gate rank must be positive")
        if not self.learned_base and self.generator == "static":
            raise OLMoConfigurationError("Static gates require a learned base")
        if self.activation == "base_plus_tanh" and not self.learned_base:
            raise OLMoConfigurationError("base_plus_tanh requires a learned base")


_IDENTITY_READ_GATE = HyperGateConfig()
_IDENTITY_WRITE_GATE = HyperGateConfig(activation="sigmoid_x2")


@dataclass
class HyperMixerConfig(Config):
    kind: Literal["identity", "unconstrained", "doubly_stochastic"] = "identity"
    generator: Literal["static", "linear"] = "linear"
    context: Literal["per_stream", "all_streams"] = "all_streams"
    sinkhorn_iterations: int = 10

    def validate(self):
        if self.kind == "doubly_stochastic":
            raise OLMoConfigurationError(
                "Doubly stochastic hyperconnection mixing is not implemented"
            )
        if self.kind not in ("identity", "unconstrained"):
            raise OLMoConfigurationError(f"Invalid hyperconnection mixer: {self.kind}")
        if self.generator not in ("static", "linear") or self.context not in (
            "per_stream", "all_streams"
        ):
            raise OLMoConfigurationError("Invalid hyperconnection mixer generator or context")
        if type(self.sinkhorn_iterations) is not int or self.sinkhorn_iterations < 1:
            raise OLMoConfigurationError("sinkhorn_iterations must be positive")


@dataclass
class HyperConnectionConfig(Config):
    streams: int = 4
    read: HyperGateConfig = field(default_factory=HyperGateConfig)
    write: HyperGateConfig = field(
        default_factory=lambda: HyperGateConfig(activation="sigmoid_x2")
    )
    mixer: HyperMixerConfig = field(default_factory=HyperMixerConfig)
    read_norm: Literal["none", "per_stream_rms"] = "none"
    gate_norm: Literal["per_stream_rms", "full_state_rms", "per_stream_layer_norm"] = (
        "full_state_rms"
    )
    read_reduction: Literal["sum", "mean"] = "sum"
    eps: float = 1e-6
    share_read_mixer_scale: bool = False
    stream_affine: bool = False
    branch_norm: bool = True
    final_read: bool = False
    combine_gate_projections: bool = True
    kernel_backend: Literal["auto", "torch"] = "auto"

    def __post_init__(self):
        if type(self.streams) is not int or self.streams < 1:
            raise OLMoConfigurationError("Hyperconnection streams must be positive")
        if self.kernel_backend not in ("auto", "torch"):
            raise OLMoConfigurationError("Invalid hyperconnection kernel backend")
        self.read.validate()
        self.write.validate()
        self.mixer.validate()
        if self.read_norm not in ("none", "per_stream_rms"):
            raise OLMoConfigurationError("Invalid hyperconnection read_norm")
        if self.gate_norm not in ("per_stream_rms", "full_state_rms", "per_stream_layer_norm"):
            raise OLMoConfigurationError("Invalid hyperconnection gate_norm")
        if self.read_reduction not in ("sum", "mean"):
            raise OLMoConfigurationError("Invalid hyperconnection read_reduction")
        if not 0 < self.eps < float("inf"):
            raise OLMoConfigurationError("Hyperconnection eps must be finite and positive")
        if self.stream_affine and (
            self.gate_norm != "per_stream_rms" or self.read_norm != "per_stream_rms"
        ):
            raise OLMoConfigurationError(
                "Stream affine normalization requires per-stream RMS for gates and reads"
            )

    @property
    def uses_shared_scale(self) -> bool:
        return (
            self.share_read_mixer_scale
            and self.read.activation == "base_plus_tanh"
            and self.read.generator != "static"
            and self.read.scale_mode == "learned"
            and self.mixer.kind == "unconstrained"
            and self.mixer.generator == "linear"
        )

    @classmethod
    def preset(cls, name: str) -> "HyperConnectionConfig":
        if name in ("identity_hc", "identityhc"):
            return cls()
        if name in ("hc", "shc"):
            return cls(
                read=HyperGateConfig(generator="static", activation="identity"),
                write=HyperGateConfig(generator="static", activation="identity"),
                mixer=HyperMixerConfig(kind="unconstrained", generator="static"),
                gate_norm="per_stream_rms",
            )
        if name == "dhc":
            return cls(
                read=HyperGateConfig(context="per_stream", activation="base_plus_tanh"),
                write=HyperGateConfig(context="per_stream", activation="base_plus_tanh"),
                mixer=HyperMixerConfig(kind="unconstrained", context="per_stream"),
                gate_norm="per_stream_layer_norm", eps=1e-5, share_read_mixer_scale=True,
            )
        if name in ("gated_residual", "gated_residual_like"):
            return cls(
                read=HyperGateConfig(
                    granularity="elementwise", generator="low_rank_mlp",
                    learned_base=False, scale_mode="divide_streams",
                ),
                write=HyperGateConfig(
                    activation="sigmoid_x2", learned_base=False, scale_mode="divide_streams",
                ),
                read_norm="per_stream_rms", gate_norm="per_stream_rms", read_reduction="mean",
                stream_affine=True, branch_norm=False, final_read=True,
            )
        raise OLMoConfigurationError(f"Unknown hyperconnection preset: {name}")

    def num_params(self, width: int, *, write: bool = True) -> int:
        n = self.streams

        def gate_params(gate):
            channels = width if gate.granularity == "elementwise" else 1
            inputs = width if gate.context == "per_stream" else n * width
            outputs = channels if gate.context == "per_stream" else n * channels
            count = (n * channels if gate.learned_base else 0) + (
                gate.generator != "static" and gate.scale_mode == "learned"
            )
            if gate.generator == "linear":
                count += inputs * outputs
            elif gate.generator == "low_rank_mlp":
                count += (inputs + outputs) * (gate.rank or max(1, width // 8))
            return count

        count = gate_params(self.read) + (gate_params(self.write) if write else 0)
        if self.stream_affine:
            count += n * width
        if write and self.mixer.kind == "unconstrained":
            count += n * n
            if self.mixer.generator == "linear":
                count += 1 + (
                    width * n if self.mixer.context == "per_stream" else n * width * n * n
                )
        if self.gate_norm == "per_stream_layer_norm":
            count += 2 * width
        if write and self.uses_shared_scale:
            count -= 1
        return count


class HyperGate(nn.Module):
    def __init__(self, width, streams, config, *, role, index, device, dtype):
        super().__init__()
        self.width, self.streams, self.config = width, streams, config
        self.role, self.index = role, index
        self.channels = width if config.granularity == "elementwise" else 1
        output_size = self.channels if config.context == "per_stream" else streams * self.channels
        input_size = width if config.context == "per_stream" else streams * width
        self.base = (
            nn.Parameter(torch.zeros(streams, self.channels, device=device, dtype=dtype))
            if config.learned_base else None
        )
        self.scale = (
            nn.Parameter(torch.full((1,), 0.01, device=device, dtype=dtype))
            if config.generator != "static" and config.scale_mode == "learned" else None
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
            if self.scale is not None:
                self.scale.fill_(0.01)
        for linear in (self.down, self.projection):
            if linear is not None:
                if self.config.activation == "base_plus_tanh" and linear is self.projection:
                    nn.init.zeros_(linear.weight)
                else:
                    nn.init.normal_(linear.weight, std=std, generator=generator)

    def forward(self, normalized, *, projected=None):
        if self.projection is None:
            logits = self.base
            if self.config.activation == "base_plus_tanh":
                return logits
        else:
            if projected is None:
                x = normalized if self.config.context == "per_stream" else normalized.flatten(-2)
                x = x.to(self.projection.weight.dtype)
                if self.down is not None:
                    x = self.down(x)
                    if self.config.scale_mode == "divide_streams":
                        x = x / self.streams
                    x = F.silu(x)
                logits = self.projection(x)
            else:
                logits = projected
            if self.down is None and self.config.scale_mode == "divide_streams":
                logits = logits / self.streams
            if self.config.context == "all_streams":
                logits = logits.unflatten(-1, (self.streams, self.channels))
            if self.config.activation == "base_plus_tanh":
                dynamic = logits.tanh()
                if self.scale is not None:
                    dynamic = self.scale * dynamic
                return self.base + dynamic
            if self.scale is not None:
                logits = self.scale * logits
            if self.base is not None:
                logits = logits + self.base
        if self.config.activation == "identity":
            return logits
        if self.config.activation == "sigmoid_x2":
            return 2 * logits.sigmoid()
        return logits.sigmoid()


class HyperConnection(nn.Module):
    def __init__(self, d_model, config, *, index=0, write=True, init_device="cpu", dtype=None):
        super().__init__()
        self.d_model, self.config = d_model, config
        n = config.streams
        self.read = HyperGate(
            d_model, n, config.read, role="read", index=index, device=init_device, dtype=dtype
        )
        self.write_gate = (
            HyperGate(
                d_model, n, config.write, role="write", index=index,
                device=init_device, dtype=dtype,
            ) if write else None
        )
        self.stream_weight = (
            nn.Parameter(torch.zeros(n * d_model, device=init_device, dtype=dtype))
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
            self.mixer_base = nn.Parameter(torch.eye(n, device=init_device, dtype=dtype))
            if config.mixer.generator == "linear":
                self.mixer_scale = (
                    self.read.scale if config.uses_shared_scale
                    else nn.Parameter(torch.full((1,), 0.01, device=init_device, dtype=dtype))
                )
                in_size = d_model if config.mixer.context == "per_stream" else n * d_model
                out_size = n if config.mixer.context == "per_stream" else n * n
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

    def _combined_gate_ready(self, residual):
        read_projection = self.read.projection
        write_projection = (
            self.write_gate.projection if self.write_gate is not None else None
        )
        return (
            self.config.combine_gate_projections
            and residual.is_cuda
            and residual.is_contiguous()
            and isinstance(read_projection, nn.Linear)
            and isinstance(write_projection, nn.Linear)
            and self.read.down is None
            and self.write_gate.down is None
            and self.read.config.context == self.write_gate.config.context
            and read_projection.weight.dtype == write_projection.weight.dtype
            and not read_projection._forward_hooks
            and not read_projection._forward_pre_hooks
            and not read_projection._backward_hooks
            and not read_projection._backward_pre_hooks
            and not write_projection._forward_hooks
            and not write_projection._forward_pre_hooks
            and not write_projection._backward_hooks
            and not write_projection._backward_pre_hooks
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
            and not nn.modules.module._global_backward_hooks
            and not nn.modules.module._global_backward_pre_hooks
        )

    def _identity_kernel_ready(self, residual):
        return (
            self._combined_gate_ready(residual)
            and self.config.kernel_backend == "auto"
            and type(self.read) is HyperGate
            and type(self.write_gate) is HyperGate
            and "forward" not in self.read.__dict__
            and "forward" not in self.write_gate.__dict__
            and self.read.config == _IDENTITY_READ_GATE
            and self.write_gate.config == _IDENTITY_WRITE_GATE
            and self.config.mixer.kind == "identity"
            and self.config.read_norm == "none"
            and self.config.read_reduction == "sum"
            and self.stream_weight is None
            and residual.dtype in (torch.float32, torch.bfloat16)
            and residual.dtype == self.read.base.dtype == self.write_gate.base.dtype
            and residual.dtype == self.read.scale.dtype == self.write_gate.scale.dtype
            and not self.read._forward_hooks and not self.read._forward_pre_hooks
            and not self.read._backward_hooks and not self.read._backward_pre_hooks
            and not self.write_gate._forward_hooks
            and not self.write_gate._forward_pre_hooks
            and not self.write_gate._backward_hooks
            and not self.write_gate._backward_pre_hooks
        )

    def forward(self, residual):
        n = self.config.streams
        state = residual.unflatten(-1, (n, self.d_model))
        read_projection = self.read.projection
        write_projection = (
            self.write_gate.projection if self.write_gate is not None else None
        )
        if (
            self._identity_kernel_ready(residual)
            and residual.dtype == read_projection.weight.dtype
        ):
            try:
                from ..kernels.hyper_mix import identity_mix
            except ImportError:
                identity_mix = None
            if identity_mix is not None:
                weights = torch.cat(
                    (read_projection.weight, write_projection.weight), dim=0
                )
                mixed, write = identity_mix(
                    residual,
                    weights,
                    self.read.base,
                    self.write_gate.base,
                    self.read.scale,
                    self.write_gate.scale,
                    self.config.eps,
                )
                return mixed, write, None
        needs_gate_input = (
            self.read.projection is not None
            or (self.write_gate is not None and self.write_gate.projection is not None)
            or self.mixer_projection is not None
        )
        normalized = None
        if needs_gate_input and self.config.gate_norm == "per_stream_layer_norm":
            normalized = self.gate_layer_norm(state.to(self.gate_layer_norm.weight.dtype))
        elif needs_gate_input and self.config.gate_norm == "per_stream_rms":
            normalized = F.rms_norm(state.float(), (self.d_model,), eps=self.config.eps)
        elif needs_gate_input:
            normalized = F.rms_norm(
                residual.float(), (n * self.d_model,), eps=self.config.eps
            ).unflatten(-1, (n, self.d_model))
        if self.stream_weight is not None:
            if normalized is None:
                normalized = F.rms_norm(state.float(), (self.d_model,), eps=self.config.eps)
            normalized = (
                (normalized.flatten(-2) * (1 + self.stream_weight.float()))
                .to(self.stream_weight.dtype)
                .unflatten(-1, (n, self.d_model))
            )
        if self.stream_weight is not None:
            values = normalized
        elif self.config.read_norm == "per_stream_rms":
            if normalized is not None and self.config.gate_norm == "per_stream_rms":
                values = normalized.to(state.dtype)
            else:
                values = F.rms_norm(state.float(), (self.d_model,), eps=self.config.eps).to(state.dtype)
        else:
            values = state

        read_projection = self.read.projection
        write_projection = self.write_gate.projection if self.write_gate is not None else None
        if self._combined_gate_ready(residual):
            gate_input = normalized if self.read.config.context == "per_stream" else normalized.flatten(-2)
            gate_input = gate_input.to(read_projection.weight.dtype)
            weights = torch.cat((read_projection.weight, write_projection.weight), dim=0)
            projections = F.linear(gate_input, weights)
            if (
                self._identity_kernel_ready(residual)
                and not torch.compiler.is_compiling()
                and projections.is_contiguous()
                and (
                    projections.dtype == residual.dtype
                    or (
                        residual.dtype == torch.float32
                        and projections.dtype == torch.bfloat16
                    )
                )
            ):
                try:
                    from ..kernels.hyper_mix import identity_read
                except ImportError:
                    identity_read = None
                if identity_read is not None:
                    mixed, write = identity_read(
                        residual, projections, self.read.base, self.write_gate.base,
                        self.read.scale, self.write_gate.scale,
                    )
                    return mixed, write, None
            read_logits, write_logits = projections.split(
                (read_projection.out_features, write_projection.out_features), dim=-1
            )
            gate = self.read(normalized, projected=read_logits)
            write = self.write_gate(normalized, projected=write_logits)
        else:
            gate = self.read(normalized)
            write = self.write_gate(normalized) if self.write_gate is not None else None
        if (
            self.config.kernel_backend == "auto"
            and values.is_cuda and not torch.compiler.is_compiling()
            and values.is_contiguous() and gate.is_contiguous()
            and gate.shape == (*values.shape[:-1], 1)
            and values.dtype == gate.dtype and values.dtype in (torch.float32, torch.bfloat16)
        ):
            try:
                from ..kernels.hyper_mix import scalar_read
            except ImportError:
                scalar_read = None
            mixed = scalar_read(values, gate) if scalar_read is not None else (gate * values).sum(-2)
        else:
            mixed = (gate * values).sum(-2)
        if self.config.read_reduction == "mean":
            mixed = mixed / n
        matrix = self.mixer_base
        if self.mixer_projection is not None:
            x = normalized if self.config.mixer.context == "per_stream" else normalized.flatten(-2)
            dynamic = self.mixer_projection(x.to(self.mixer_projection.weight.dtype))
            if self.config.mixer.context == "all_streams":
                dynamic = dynamic.unflatten(-1, (n, n))
            matrix = matrix + self.mixer_scale * dynamic.tanh()
        return mixed if self.stream_weight is not None else mixed.to(state.dtype), write, matrix

    def update(self, residual, output, write, matrix):
        state = residual.unflatten(-1, (self.config.streams, self.d_model))
        if (
            self.config.kernel_backend == "auto"
            and matrix is None and residual.is_cuda
            and residual.is_contiguous()
            and output.is_contiguous() and write.is_contiguous()
            and write.shape in ((*state.shape[:-1], 1), state.shape)
            and residual.dtype in (torch.float32, torch.bfloat16)
            and output.dtype in (torch.float32, torch.bfloat16)
            and write.dtype in (torch.float32, torch.bfloat16)
        ):
            try:
                from ..kernels.hyper_mix import stream_update
            except ImportError:
                stream_update = None
            if stream_update is not None:
                return stream_update(residual, output, write)
        if matrix is not None:
            state = torch.matmul(matrix.transpose(-1, -2).to(state.dtype), state).to(residual.dtype)
        return (state + (write * output.unsqueeze(-2)).to(state.dtype)).flatten(-2)
