"""Configuration for hyperconnections.

A hyperconnection replaces the residual stream with ``streams`` parallel
streams. Each branch reads a weighted sum of them (a *read gate*), applies its
output to every stream (a *write gate*), and optionally recombines the streams
(a *mixer*) before the next branch. This module only describes those choices;
:class:`..connection.HyperConnection` builds the tensors.
"""

from dataclasses import dataclass, field
from typing import Literal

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
            "per_stream",
            "all_streams",
        ):
            raise OLMoConfigurationError("Invalid hyperconnection mixer generator or context")
        if type(self.sinkhorn_iterations) is not int or self.sinkhorn_iterations < 1:
            raise OLMoConfigurationError("sinkhorn_iterations must be positive")


@dataclass
class HyperConnectionConfig(Config):
    streams: int = 4
    read: HyperGateConfig = field(default_factory=HyperGateConfig)
    write: HyperGateConfig = field(default_factory=lambda: HyperGateConfig(activation="sigmoid_x2"))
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
                gate_norm="per_stream_layer_norm",
                eps=1e-5,
                share_read_mixer_scale=True,
            )
        if name in ("gated_residual", "gated_residual_like"):
            return cls(
                read=HyperGateConfig(
                    granularity="elementwise",
                    generator="low_rank_mlp",
                    learned_base=False,
                    scale_mode="divide_streams",
                ),
                write=HyperGateConfig(
                    activation="sigmoid_x2",
                    learned_base=False,
                    scale_mode="divide_streams",
                ),
                read_norm="per_stream_rms",
                gate_norm="per_stream_rms",
                read_reduction="mean",
                stream_affine=True,
                branch_norm=False,
                final_read=True,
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
