import logging
from abc import ABCMeta, abstractmethod
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import (
    Any,
    TypeVar,
    cast,
)

import torch
from torch import nn

from lobotomy.config import Config, Registrable
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.param import hyperball_exempt_parameter_names
from lobotomy.optimizer import MechanicOptimizer as PrejacMechanicOptimizer
from lobotomy.optimizer import ScheduleFreeOptimizer as PrejacScheduleFreeOptimizer
from lobotomy.optimizer import SkipStepOptimizer as PrejacSkipStepOptimizer
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.dtypes import DType
from lobotomy.runtime.tensor import move_to_device

__all__ = [
    "OptimConfig",
    "OptimGroupOverride",
]

log = logging.getLogger(__name__)

Opt = TypeVar("Opt", bound=torch.optim.Optimizer)

LR_FIELD = "lr"
INITIAL_LR_FIELD = "initial_lr"

_PREJAC_RUNNING_STATS_KEYS = (
    "_skip_step_loss_stats",
    "_skip_step_grad_norm_stats",
)


def _strip_prejac_running_stats(optim: torch.optim.Optimizer, state_dict: dict[str, Any]) -> None:
    """Remove state that PyTorch's flattened optimizer format cannot encode."""
    del optim
    for state in state_dict["state"].values():
        for key in _PREJAC_RUNNING_STATS_KEYS:
            state.pop(key, None)


def _prepare_prejac_checkpoint_state(
    optim: torch.optim.Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    """Allow PyTorch distributed checkpointing to initialize schedule-free state."""
    del args, kwargs
    if not isinstance(optim, PrejacScheduleFreeOptimizer) or optim.state:
        return
    if optim.latest_loss is not None or any(
        float(group.get("lr", 0.0)) != 0.0 for group in optim.param_groups
    ):
        return

    # PyTorch initializes empty optimizer state by temporarily setting each LR to zero and taking
    # a zero-gradient step. Prejac requires group LRs to match peak_lr, so prepare that state here.
    # Prejac's scheduler state is private, and these markers keep the values the dummy step
    # overwrites so that _restore_prejac_peak_lr can put them back.
    optim._olmo_checkpoint_peak_lr = optim.peak_lr  # noqa: SLF001  # type: ignore[missing-attribute]
    optim.peak_lr = 0.0

    # When anneal_steps=-1, _compute_beta_tilde needs _total_steps to be set.
    # Save and set a placeholder so the dummy step doesn't fail.
    if getattr(optim, "anneal_steps", 0) == -1 and getattr(optim, "_total_steps", None) is None:
        optim._olmo_checkpoint_total_steps = optim._total_steps  # noqa: SLF001  # type: ignore[missing-attribute]
        optim._total_steps = 1  # noqa: SLF001  # type: ignore[missing-attribute]

    for group in optim.param_groups:
        for param in group["params"]:
            if param.requires_grad:
                optim._init_state(param, group)  # noqa: SLF001  # type: ignore[missing-attribute]


def _restore_prejac_peak_lr(
    optim: torch.optim.Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    """Restore the peak LR after distributed checkpoint state initialization."""
    del args, kwargs
    if hasattr(optim, "_olmo_checkpoint_peak_lr"):
        optim.peak_lr = optim._olmo_checkpoint_peak_lr  # noqa: SLF001  # type: ignore[missing-attribute]
        del optim._olmo_checkpoint_peak_lr  # noqa: SLF001  # type: ignore[missing-attribute]
    if hasattr(optim, "_olmo_checkpoint_total_steps"):
        optim._total_steps = optim._olmo_checkpoint_total_steps  # noqa: SLF001  # type: ignore[missing-attribute]
        del optim._olmo_checkpoint_total_steps  # noqa: SLF001  # type: ignore[missing-attribute]


def _register_prejac_hooks(optim: torch.optim.Optimizer) -> None:
    if isinstance(optim, PrejacSkipStepOptimizer):
        # Prejac's rolling-stat buffers contain lists, which PyTorch's flattened optimizer state
        # format cannot encode. OLMo-core did not checkpoint these statistics before the prejac
        # migration, so omit them while retaining all parameter and optimizer-global state.
        optim.register_state_dict_post_hook(_strip_prejac_running_stats)
    if isinstance(optim, PrejacScheduleFreeOptimizer):
        optim.register_step_pre_hook(_prepare_prejac_checkpoint_state)
        optim.register_step_post_hook(_restore_prejac_peak_lr)


@dataclass
class OptimGroupOverride(Config):
    params: list[str]
    """
    A list of fully qualified parameter names (FQNs) or wild card to match FQNs.
    """

    opts: dict[str, Any]
    """
    Options to set in the corresponding param group.
    """


@dataclass
class OptimConfig[Opt: torch.optim.Optimizer](Config, Registrable, metaclass=ABCMeta):
    """
    Base class for :class:`~torch.optim.Optimizer` configs.
    """

    group_overrides: list[OptimGroupOverride] | None = None
    """
    Use this to pull out groups parameters into a separate param groups with their own options.
    """

    hyperball_exempt_ignore: list[str] | None = None
    """
    Parameter name patterns whose Hyperball exemption is ignored.

    Zero-initialized matrices are normally kept out of Hyperball so they can grow from
    zero. Parameters matching any of these glob patterns follow the group's configured
    Hyperball mode instead. This is useful when continuing from a checkpoint where those
    matrices are no longer zero.
    """

    compile: bool = False
    """
    Compile the optimizer step.

    .. warning::
        Optimizer step compilation is still in beta and may not work with some optimizers.
        You could also see unexpected behavior and very poor performance when turning this feature
        on in the middle of a run that was previously trained without compiling the optimizer
        due to the LR being restored to a float instead of a tensor.
    """

    fixed_fields: tuple[str, ...] = (INITIAL_LR_FIELD,)
    """
    These are fields that should not be overridden by the value in a checkpoint after
    loading optimizer state.
    """

    @property
    def device(self) -> torch.device:
        return get_default_device()

    def _expand_param_globs(
        self,
        go: OptimGroupOverride,
        all_params: dict[str, Any],
        frozen_param_names: set[str],
        g_idx: int,
        strict: bool = True,
    ) -> OptimGroupOverride:
        param_names: list[str] = []
        for pattern in go.params:
            matches = 0
            for name in list(all_params.keys()):
                if fnmatch(name, pattern):
                    param_names.append(name)
                    matches += 1

            if matches == 0:
                for name in frozen_param_names:
                    if fnmatch(name, pattern):
                        log.warning(
                            "optim group %d override pattern '%s' matches a frozen parameter and "
                            "will be ignored",
                            g_idx,
                            pattern,
                        )
                        break
                else:
                    msg = (
                        f"optim group {g_idx} override pattern '{pattern}' does not match any "
                        "parameters"
                    )
                    if strict:
                        raise OLMoConfigurationError(msg)
                    log.warning(msg)

        return OptimGroupOverride(param_names, go.opts.copy())

    def build_groups(
        self, model: nn.Module, strict: bool = True
    ) -> Iterable[torch.Tensor] | list[dict[str, Any]]:
        """
        Build parameters groups.

        :param model: The model to optimize.
        :param strict: If ``True`` an error is raised if a pattern in ``group_overrides`` doesn't
            match any parameter.
        """
        return self.build_groups_from_overrides(model, self.group_overrides or [], strict=strict)

    def build_groups_from_overrides(
        self, model: nn.Module, overrides: list[OptimGroupOverride], strict: bool
    ) -> list[dict[str, Any]]:
        """
        Build parameter groups from explicit overrides.

        This is the shared body of :meth:`build_groups`, for configurations whose groups are
        derived rather than read from ``group_overrides``.
        """
        all_params: dict[str, torch.Tensor] = OrderedDict()
        frozen_params: set = set()
        for n, p in model.named_parameters():
            if p.requires_grad:
                all_params[n] = p
            else:
                frozen_params.add(n)

        group_overrides = [
            self._expand_param_globs(go, all_params, frozen_params, g_idx, strict=strict)
            for g_idx, go in enumerate(overrides)
        ]

        # Treat no overrides as its own override group
        overridden_param_names = {name for go in group_overrides for name in go.params}
        default_override = OptimGroupOverride(
            [name for name in all_params if name not in overridden_param_names], {}
        )
        no_decay = [
            name
            for name in default_override.params
            if getattr(all_params[name], "_no_weight_decay", False)
        ]
        if no_decay:
            default_override.params = [
                name for name in default_override.params if name not in no_decay
            ]
            group_overrides.append(OptimGroupOverride(no_decay, {"weight_decay": 0.0}))
        group_overrides.append(default_override)

        groups = []
        for go in group_overrides:
            partitions: dict[bool, list[torch.Tensor]] = {}
            for name in go.params:
                parameter = all_params[name]
                no_decay = bool(getattr(parameter, "_no_weight_decay", False))
                partitions.setdefault(no_decay, []).append(parameter)
            for no_decay, params in partitions.items():
                options = dict(go.opts)
                if no_decay:
                    options["weight_decay"] = 0.0
                groups.append({"params": params, **options})
        param_names = {id(parameter): name for name, parameter in all_params.items()}
        exempt_names = hyperball_exempt_parameter_names(model)
        return self._split_hyperball_exempt(groups, param_names, exempt_names)

    def _split_hyperball_exempt(
        self,
        groups: list[dict[str, Any]],
        param_names: dict[int, str],
        exempt_names: set[str],
    ) -> list[dict[str, Any]]:
        """Keep zero-initialized matrices out of Hyperball groups.

        Hyperball fixes a matrix's Frobenius norm at its initial value, so a matrix
        that starts at zero would never move. Marked matrices keep their group's
        algorithm but use no weight decay mode, which preserves a conventional update.
        """
        if not param_names:
            return groups

        result: list[dict[str, Any]] = []
        for group in groups:
            mode = group.get("weight_decay_mode", getattr(self, "weight_decay_mode", "adamw"))
            if mode != "hyperball":
                result.append(group)
                continue

            exempt: list[torch.Tensor] = []
            remaining: list[torch.Tensor] = []
            for parameter in group["params"]:
                name = param_names.get(id(parameter))
                if name is not None and self._is_hyperball_exempt(name, parameter, exempt_names):
                    exempt.append(parameter)
                else:
                    remaining.append(parameter)

            if not exempt:
                result.append(group)
                continue
            if remaining:
                result.append({**group, "params": remaining})
            result.append({**group, "params": exempt, "weight_decay_mode": "none"})
        return result

    def _is_hyperball_exempt(
        self, name: str, parameter: torch.Tensor, exempt_names: set[str]
    ) -> bool:
        if parameter.ndim != 2 or name not in exempt_names:
            return False
        return not any(fnmatch(name, pattern) for pattern in self.hyperball_exempt_ignore or ())

    @classmethod
    @abstractmethod
    def optimizer(cls) -> type[Opt]:
        """
        Get the optimizer class associated with this config.
        """
        raise NotImplementedError

    def build(self, model: nn.Module, strict: bool = True) -> Opt:
        """
        Build the optimizer. This default implementation is suitable for standard, point-wise
        optimizers such as AdamW, Lion, etc.

        :param strict: If ``True`` an error is raised if a pattern in ``group_overrides`` doesn't
            match any parameter.
        """
        optim = self.create_optimizer(model, strict=strict, **self._optimizer_kwargs())
        return self._configure_optimizer(optim)

    def _optimizer_kwargs(self) -> dict[str, Any]:
        kwargs = self.as_dict(exclude_private_fields=True)
        for key in ("group_overrides", "compile", "fixed_fields", "hyperball_exempt_ignore"):
            kwargs.pop(key)
        return {
            key: value.as_pt() if isinstance(value, DType) else value
            for key, value in kwargs.items()
        }

    def create_optimizer(self, model: nn.Module, strict: bool = True, **kwargs: Any) -> Opt:
        """Create an optimizer from this config's parameter groups and constructor options."""
        return self.optimizer()(self.build_groups(model, strict=strict), **kwargs)

    def _configure_optimizer(self, optim: Opt) -> Opt:
        # Set 'lr' and 'initial_lr' in each group if needed.
        fixed_fields_per_group: list[dict[str, Any]] = [{} for _ in optim.param_groups]
        for fixed_fields, group in zip(fixed_fields_per_group, optim.param_groups, strict=False):
            lr: float | None = None
            if LR_FIELD in group:
                lr = group[LR_FIELD]
            elif hasattr(self, LR_FIELD):
                lr = getattr(self, LR_FIELD)

            if lr is not None:
                if self.compile:
                    # 'lr' should be a tensor.
                    group[LR_FIELD] = move_to_device(torch.tensor(lr), self.device)
                else:
                    group[LR_FIELD] = lr
                group.setdefault(INITIAL_LR_FIELD, lr)

            for k in self.fixed_fields:
                if k in group:
                    fixed_fields[k] = group[k]

        log.info(
            "Building %s optimizer with %d param group(s)...",
            type(optim).__name__,
            len(optim.param_groups),
        )
        for g_idx, group in enumerate(optim.param_groups):
            group_fields_list = "\n - ".join(
                [f"{k}: {v}" for k, v in optim.param_groups[g_idx].items() if k != "params"]
            )
            if group_fields_list:
                log.info(
                    "Group %d, %d parameter(s):\n - %s",
                    g_idx,
                    len(group["params"]),
                    group_fields_list,
                )
            else:
                log.info("Group %d, %d parameter(s)", g_idx, len(group["params"]))

        if self.compile:
            log.info("Compiling optimizer step...")
            optim.step = torch.compile(optim.step)

        _register_prejac_hooks(optim)

        # Register hook to reset fixed fields after loading a checkpoint.
        def reset_fixed_fields(opt: torch.optim.Optimizer):
            for fixed_fields, group in zip(fixed_fields_per_group, opt.param_groups, strict=False):
                group.update(fixed_fields)

        optim.register_load_state_dict_post_hook(reset_fixed_fields)
        if isinstance(optim, PrejacMechanicOptimizer):
            # Mechanic loads its base after invoking the wrapper's load hooks, then shares
            # the base's newly loaded groups. Restore fixed fields on those groups too.
            optim.base_optimizer.register_load_state_dict_post_hook(reset_fixed_fields)

        return cast("Opt", optim)


@dataclass
class MatrixAwareOptimConfig[Opt: torch.optim.Optimizer](OptimConfig):
    """
    Configuration class for building a matrix-aware optimizer.
    """

    @classmethod
    def optimizer(cls) -> type[Opt]:
        raise NotImplementedError

    def categorize_parameters(self, model: nn.Module) -> dict[str, list[str]]:
        assert getattr(model, "supports_matrix_optim", False), (
            f"{type(model).__name__} does not declare a parameter layout this optimizer "
            "can split into matrix and vector groups"
        )

        # Iterate once over the model's deduplicated parameters. Tied embeddings belong to
        # their first name (embeddings.weight), rather than also appearing in the LM head.
        categories: dict[str, list[str]] = {
            key: [] for key in ("embed", "matrix", "vector", "lm_head")
        }
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            component = name.split(".", 1)[0]
            if (
                ".attention_residual_stream." in name
                or ".feed_forward_residual_stream." in name
                or component == "final_stream_read"
            ):
                hc = getattr(model, "hyper_connection", None)
                category = (
                    "matrix"
                    if hc is not None and hc.stream_affine and param.ndim == 2
                    else "vector"
                )
                categories[category].append(name)
                continue
            if component == "hierarchy":
                categories[
                    "matrix" if param.ndim == 2 and not name.endswith("conv_weight") else "vector"
                ].append(name)
                continue
            if component == "loop_residual_gate":
                categories["vector"].append(name)
                continue
            if component in ("engrams", "engram_factors"):
                if ".tables." in name or ".factors." in name:
                    category = "embed"
                elif ".key." in name or ".value." in name:
                    category = "matrix"
                else:
                    # Norm/scalar/absorption parameters and 3D depthwise kernels use AdamW.
                    category = "vector"
                categories[category].append(name)
                continue
            if component == "final_attention_residual" and param.ndim == 1:
                # AttnRes queries and RMS key scales use the auxiliary AdamW path,
                # just like their counterparts inside transformer blocks.
                categories["vector"].append(name)
                continue
            if component in ("blocks", "mtp_modules") and name.endswith(".attention.premix"):
                categories["vector"].append(name)
                continue
            if param.ndim > 2:
                raise OLMoConfigurationError(
                    f"Matrix-aware optimizers do not support {name} with {param.ndim} dimensions"
                )
            if component not in (
                "embeddings",
                "blocks",
                "mtp_modules",
                "lm_head",
                "loop_residual_gate",
            ):
                raise OLMoConfigurationError(f"Uncategorized optimizer parameter: {name}")
            if param.ndim < 2:
                category = "vector"
            else:
                category = {
                    "embeddings": "embed",
                    "blocks": "matrix",
                    "mtp_modules": "matrix",
                    "lm_head": "lm_head",
                    "loop_residual_gate": "matrix",
                }[component]
            categories[category].append(name)
        return categories

    def default_group_overrides(self, model: nn.Module) -> list[OptimGroupOverride]:
        """
        Default group overrides for matrix-aware optimizers.
        """
        raise NotImplementedError

    def build_groups(
        self, model: torch.nn.Module, strict: bool = True
    ) -> Iterable[torch.Tensor] | list[dict[str, Any]]:
        """
        Build parameters groups.

        :param model: The model to optimize.
        :param strict: If ``True`` an error is raised if a pattern in ``group_overrides`` doesn't
            match any parameter.
        """
        if self.group_overrides is not None:
            raise OLMoConfigurationError(
                "Manual group_overrides are not supported for matrix-aware optimizers"
            )
        return self.build_groups_from_overrides(
            model, self.default_group_overrides(model), strict=strict
        )

    def build(self, model: nn.Module, strict: bool = True) -> Opt:
        """
        Build a matrix-aware optimizer.

        :param strict: Whether unmatched parameter patterns should raise an error.
        """
        if self.compile:
            raise OLMoConfigurationError(
                "Compiling optimizer steps is not supported for matrix-aware optimizers"
            )
        if self.group_overrides is not None:
            raise OLMoConfigurationError(
                "Manual group_overrides are not supported for matrix-aware optimizers"
            )
        return super().build(model, strict=strict)
