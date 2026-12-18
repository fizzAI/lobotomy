from dataclasses import dataclass
from inspect import signature
from types import SimpleNamespace
from typing import Any, Literal

import torch

import lobotomy.optimizer
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.optimizer import SkipStepKLSOAP as PrejacSkipStepKLSOAP
from lobotomy.optimizer import WeightDecayMode, kl_soap_step
from lobotomy.optimizer.optimizers.adamw import _run_adamw_optimizer_step
from lobotomy.optimizer.optimizers.kl_soap import _run_kl_soap_optimizer_step
from lobotomy.optimizer.runtime.distributed import is_dtensor
from lobotomy.optimizer.runtime.step import with_closure
from lobotomy.runtime.dtypes import DType

from .config import OptimConfig
from .muon import MuonConfig

__all__ = ["KLSOAP", "KLSOAPConfig", "SkipStepKLSOAP", "SkipStepKLSOAPConfig", "kl_soap_step"]

_EXECUTION_DEFAULTS = {"batch_size": None, "factor_workers": 4, "cache_momentum": True}


class _RoutedKLSOAP(torch.optim.Optimizer):
    dtype: torch.dtype | None
    preconditioner_dtype: torch.dtype | None
    _kl_soap_momentum_caches: dict[torch.Tensor, tuple[tuple[Any, ...], torch.Tensor]]

    def _validate_parameters(self, params):
        del params
        for group in self.param_groups:
            algorithm = group.setdefault("algorithm", "kl_soap")
            if algorithm == "kl_soap":
                # Prejac exposes its parameter checks only on the class itself.
                lobotomy.optimizer.KLSOAP._validate_parameters(group["params"])  # noqa: SLF001
            elif algorithm == "adamw":
                for p in group["params"]:
                    if is_dtensor(p):
                        raise NotImplementedError("KL-SOAP requires full local tensors.")
                    if not p.is_floating_point() or not p.numel():
                        raise ValueError(
                            "Auxiliary AdamW requires nonempty floating-point tensors."
                        )
            else:
                raise ValueError(f"Unsupported KL-SOAP group algorithm: {algorithm!r}")

    def _step_groups(self):
        if not hasattr(self, "_kl_soap_momentum_caches"):
            self._kl_soap_momentum_caches = {}
        self._validate_parameters(None)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and p.grad.is_sparse:
                    raise RuntimeError(
                        "KL-SOAP and auxiliary AdamW do not support sparse gradients."
                    )
        # Share parameter state and the scheduler's groups with the upstream kernels.
        # Both algorithms therefore use one checkpoint and one skip-step decision.
        for algorithm, step in (
            ("kl_soap", _run_kl_soap_optimizer_step),
            ("adamw", _run_adamw_optimizer_step),
        ):
            groups = [g for g in self.param_groups if g["algorithm"] == algorithm]
            if groups:
                step(
                    SimpleNamespace(
                        param_groups=groups,
                        state=self.state,
                        dtype=self.dtype,
                        preconditioner_dtype=self.preconditioner_dtype,
                        _kl_soap_momentum_caches=self._kl_soap_momentum_caches,
                    )
                )


class KLSOAP(_RoutedKLSOAP, lobotomy.optimizer.KLSOAP):
    """Prejac KL-SOAP with optional ``algorithm='adamw'`` auxiliary groups."""

    @with_closure
    @torch.no_grad()
    def step(self):
        """Update KL-SOAP and auxiliary AdamW groups using their own learning rates."""
        self._step_groups()


class SkipStepKLSOAP(_RoutedKLSOAP, PrejacSkipStepKLSOAP):
    """KL-SOAP and auxiliary AdamW sharing loss/gradient-norm spike skipping."""

    @with_closure
    @torch.no_grad()
    def step(self):
        """Skip all groups on a spike, or update both algorithms on an accepted step."""
        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        if not self._skip_decision:
            self._step_groups()


@dataclass
class _KLSOAPConfig:
    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.98)
    shampoo_beta: float | None = -1.0
    """Covariance averaging coefficient; ``None`` or a negative value uses ``betas[1]``."""

    eps: float = 1e-8
    weight_decay: float = 1e-2
    aux_lr: float | None = None
    """Enable auxiliary AdamW routing and set its learning rate.

    When this or :attr:`adam_weight_decay_mode` is set, Transformer hidden matrices
    use KL-SOAP; embeddings, output heads, and vectors/scalars use AdamW.
    ``None`` inherits :attr:`lr` when auxiliary routing is enabled by the decay mode.
    """

    adam_weight_decay_mode: WeightDecayMode | None = None
    """Enable auxiliary AdamW routing and override its decay mode.

    ``None`` inherits :attr:`weight_decay_mode`. ``"none"`` disables both decay
    and Hyperball projection for auxiliary groups.
    """

    embedding_weight_decay: float = 0.0
    """Embedding weight decay when auxiliary AdamW routing is enabled."""

    precondition_frequency: int = 10
    """Number of accepted parameter updates between basis refreshes."""

    batch_size: int | None = None
    """Matrices per batch; ``None`` uses eight on CUDA and one on CPU/MPS."""

    factor_workers: int = 4
    """Concurrent CUDA QR solvers; one uses the batched serial solver."""

    cache_momentum: bool = True
    """Cache projected momentum between refreshes when moment and factor dtypes match."""

    dtype: DType | Literal["float64"] | None = None
    """The dtype of the Adam moment buffers; ``None`` uses the parameter dtype."""

    preconditioner_dtype: Literal["float32", "float64"] | None = None
    """Covariance and basis dtype; defaults to FP32, or FP64 for FP64 moment state."""

    weight_decay_mode: WeightDecayMode = "adamw"
    """Select AdamW, AdamC, Hyperball (fixed initial matrix norm), or no decay."""

    init_factor: float = 0.1
    """Initial preconditioner eigenvalue estimate."""

    max_clamp_value: int | None = 4000
    """Limit for inverse-square-root eigenvalue clamping; ``None`` disables clamping."""

    correct_bias: bool = False
    """Whether to apply Adam bias correction."""


@OptimConfig.register("kl_soap")
@dataclass
class KLSOAPConfig(_KLSOAPConfig, OptimConfig[KLSOAP]):
    """
    Configuration class for building :class:`KLSOAP`.

    KL-SOAP runs Adam in KL-Shampoo's eigenbasis for scalars, vectors, and matrices.
    The first accepted gradient initializes state without changing parameters.
    Supports ordinary tensors and DDP; DTensor parameters (including FSDP/HSDP)
    are unsupported. KL-SOAP groups support at most two dimensions; auxiliary
    AdamW groups also support higher-rank ordinary tensors.

    By default, all trainable parameters are preconditioned. Set ``aux_lr`` or
    ``adam_weight_decay_mode`` to use Muon's Transformer parameter routing:
    KL-SOAP for hidden matrices, AdamW for embeddings, output heads, and vectors.
    Auxiliary AdamW starts updating immediately, while KL-SOAP initializes its basis
    on the first accepted gradient. Covariance state is quadratic in each
    preconditioned dimension.
    In KL-SOAP groups, Hyperball projects matrices to their initial norm and
    disables decay for vectors and scalars while retaining their KL-SOAP updates.
    """

    @classmethod
    def optimizer(cls) -> type[KLSOAP]:
        """Get the optimizer class associated with this config."""
        return KLSOAP

    def _optimizer_kwargs(self) -> dict:
        return _convert_optimizer_kwargs(self, super()._optimizer_kwargs())

    def build_groups(self, model: torch.nn.Module, strict: bool = True):
        """Build explicit groups or route Transformer parameters to KL-SOAP and AdamW."""
        if self.aux_lr is None and self.adam_weight_decay_mode is None:
            return super().build_groups(model, strict=strict)
        return _build_auxiliary_groups(self, model, strict)


@OptimConfig.register("skip_step_kl_soap")
@dataclass
class SkipStepKLSOAPConfig(_KLSOAPConfig, OptimConfig[SkipStepKLSOAP]):
    """
    Configuration class for building :class:`SkipStepKLSOAP`.

    Uses the same preconditioning and parameter support as :class:`KLSOAPConfig`,
    with loss and gradient-norm spike skipping. Rejected steps leave parameters,
    moment buffers, and preconditioner state unchanged.
    """

    rolling_interval_length: int = 128
    """The rolling window used to compute loss and gradient-norm statistics."""

    sigma_factor: int = 6
    """The number of standard deviations above the mean at which to skip a step."""

    @classmethod
    def optimizer(cls) -> type[SkipStepKLSOAP]:
        """Get the optimizer class associated with this config."""
        return SkipStepKLSOAP

    def _optimizer_kwargs(self) -> dict:
        return _convert_optimizer_kwargs(self, super()._optimizer_kwargs())

    def build_groups(self, model: torch.nn.Module, strict: bool = True):
        """Build groups with the same auxiliary AdamW routing as :class:`KLSOAPConfig`."""
        if self.aux_lr is None and self.adam_weight_decay_mode is None:
            return super().build_groups(model, strict=strict)
        return _build_auxiliary_groups(self, model, strict)


def _convert_optimizer_kwargs(config, options: dict) -> dict:
    for key in ("aux_lr", "adam_weight_decay_mode", "embedding_weight_decay"):
        options.pop(key)
    for key in ("dtype", "preconditioner_dtype"):
        if isinstance(options[key], str):
            options[key] = getattr(torch, options[key])
    unsupported = _EXECUTION_DEFAULTS.keys() - signature(config.optimizer()).parameters.keys()
    if unsupported:
        if any(options[key] != _EXECUTION_DEFAULTS[key] for key in unsupported) or any(
            unsupported.intersection(group.opts) for group in (config.group_overrides or [])
        ):
            raise OLMoConfigurationError(
                "KL-SOAP execution options require an updated prejac checkout; "
                "install it with 'pip install --no-deps -e ../prejac'"
            )
        # Keep existing configs working with the currently pinned prejac release.
        # Updated checkouts receive the execution defaults and enable the fast path.
        for key in unsupported:
            options.pop(key)
    return options


def _build_auxiliary_groups(config, model, strict):
    if config.group_overrides is not None:
        raise OLMoConfigurationError(
            "Manual group_overrides cannot be combined with auxiliary routing"
        )
    if config.compile:
        raise OLMoConfigurationError("Compiling auxiliary KL-SOAP routing is unsupported")
    routing = MuonConfig(
        aux_lr=config.aux_lr,
        adam_weight_decay_mode=config.adam_weight_decay_mode,
        embedding_weight_decay=config.embedding_weight_decay,
    )
    groups = routing.default_group_overrides(model)
    for group in groups:
        if group.opts["algorithm"] == "muon":
            group.opts["algorithm"] = "kl_soap"
    return config.build_groups_from_overrides(model, groups, strict=strict)
