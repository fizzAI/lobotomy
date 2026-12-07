"""
Utilities for training in Float8 via `torchao <https://github.com/pytorch/ao>`_.
"""

import fnmatch
import importlib.util
import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from lobotomy.config import Config
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.device import has_compute_capability

from .ao import (
    AOFloat8LinearConfig,
    AOFloat8LinearRecipe,
    AOKernelPreference,
    AOMXFP8LinearConfig,
)

__all__ = [
    "AOFloat8LinearConfig",
    "AOFloat8LinearRecipe",
    "AOMXFP8LinearConfig",
    "Float8Config",
]

log = logging.getLogger(__name__)

MXFP8_BLOCK_SIZE = 32
"""MXFP8 scales activations, weights, and gradients in fixed 32-element blocks."""


@dataclass
class Float8Config(Config):
    """
    A configuration class for specifying Float8 options.

    :param ao: A torchao ``Float8Linear`` linear configuration.
    :param ao_recipe: Alternatively you can specify a recipe name from torchao.
    :param ao_mxfp8: Settings for torchao's ``MXFP8Linear``, which replaces eligible
        ``nn.Linear`` modules for MXFP8 training.
    :param enabled: If ``False`` this will be a no-op.
    """

    ao: AOFloat8LinearConfig | None = None
    ao_recipe: AOFloat8LinearRecipe | None = None
    ao_mxfp8: AOMXFP8LinearConfig | None = None

    modules_to_ignore: list[str] | None = None
    """A set of fully-qualified module names to ignore for Float8 conversion."""

    modules_to_convert: list[str] | None = None
    """
    When set, only linear layers whose fully-qualified name matches one of these
    :mod:`fnmatch` patterns are converted, such as ``blocks.*.feed_forward.*``. Patterns
    that match no layer are rejected.
    """

    enabled: bool = True

    def __post_init__(self):
        self.validate()

    def validate(self):
        config_count = sum(
            [self.ao is not None, self.ao_recipe is not None, self.ao_mxfp8 is not None]
        )
        if config_count > 1:
            raise OLMoConfigurationError(
                "'ao', 'ao_recipe', and 'ao_mxfp8' configs are mutually exclusive"
            )

    @property
    def should_precompute_float8_dynamic_scale_for_fsdp(self):
        if self.ao_recipe is not None or self.ao_mxfp8 is not None:
            return False

        float8_linear_config = (
            self.ao if self.ao is not None else AOFloat8LinearConfig()
        ).to_ao_type()
        return float8_linear_config.enable_fsdp_float8_all_gather

    def apply_float8_linear(self, model: nn.Module, *, modules_to_ignore: set[str] | None = None):
        """
        This method converts the linear layers of ``model`` to ``Float8Linear`` or ``MXFP8Linear``.

        .. warning::
            This will mutate the model in place.

        .. warning::
            This should be called before compiling the model, applying activation checkpointing,
            or wrapping it with FSDP(2) or any other parallel wrapper.
        """
        if not self.enabled:
            return

        self.validate()

        ignored_modules_found: set[str] = set()
        matched_patterns: set[str] = set()

        def is_ignored(fqn: str) -> bool:
            if modules_to_ignore is not None and fqn in modules_to_ignore:
                ignored_modules_found.add(fqn)
                return True
            return False

        def is_selected(fqn: str) -> bool:
            if self.modules_to_convert is None:
                return True
            matches = [p for p in self.modules_to_convert if fnmatch.fnmatchcase(fqn, p)]
            matched_patterns.update(matches)
            return bool(matches)

        def should_convert(fqn: str) -> bool:
            return not is_ignored(fqn) and is_selected(fqn)

        if self.ao_mxfp8 is not None:
            if self.ao_mxfp8.kernel_preference is not AOKernelPreference.emulated:
                reasons = _mxfp8_unavailable_reasons()
                if reasons:
                    raise RuntimeError(
                        "MXFP8 training cannot use the Blackwell kernels: "
                        + "; ".join(reasons)
                        + ". Set 'ao_mxfp8.kernel_preference=emulated' to run without them."
                    )
            skipped = _replace_with_mxfp8_linear(model, self.ao_mxfp8, should_convert)
            if skipped:
                log.info(
                    "Left linear modules in their original precision for MXFP8: %s",
                    skipped,
                )
        else:
            from torchao.float8 import Float8LinearConfig, convert_to_float8_training

            def module_filter_fn(m: nn.Module, fqn: str) -> bool:
                if is_ignored(fqn):
                    return False

                if isinstance(m, nn.Linear):
                    # Linear layers must have all dimensions divisible by 16.
                    return is_selected(fqn) and all(d % 16 == 0 for d in m.weight.shape)

                return True

            # NOTE: there's a bug with `Float8Linear.from_float()` where it will override
            # `requires_grad=False` when `enable_fsdp_float8_all_gather=True`. So we have to
            # reset frozen params after the fact. https://github.com/pytorch/ao/issues/1871
            frozen_params = {n for n, p in model.named_parameters() if not p.requires_grad}

            # Mutates the model in place, replacing instances of nn.Linear with Float8Linear.
            float8_linear_config: Float8LinearConfig
            if self.ao_recipe is not None:
                float8_linear_config = Float8LinearConfig.from_recipe_name(
                    self.ao_recipe.to_ao_type()
                )
            else:
                float8_linear_config = (
                    self.ao if self.ao is not None else AOFloat8LinearConfig()
                ).to_ao_type()

            convert_to_float8_training(
                model,
                config=float8_linear_config,
                module_filter_fn=module_filter_fn,
            )

            for n in frozen_params:
                model.get_parameter(n).requires_grad = False

        if modules_to_ignore is not None and modules_to_ignore != ignored_modules_found:
            ignored = list(modules_to_ignore - ignored_modules_found)
            raise OLMoConfigurationError(
                f"invalid module name(s) in 'modules_to_ignore': {ignored}"
            )

        if self.modules_to_convert is not None:
            unmatched = [
                pattern for pattern in self.modules_to_convert if pattern not in matched_patterns
            ]
            if unmatched:
                raise OLMoConfigurationError(
                    f"'modules_to_convert' patterns matched no linear layer: {unmatched}"
                )

        if ignored_modules_found:
            log.info("Ignored modules for Float8 conversion: %s", sorted(ignored_modules_found))


def _mxfp8_unavailable_reasons() -> list[str]:
    """Why torchao's Blackwell MXFP8 kernels cannot run in this process, if they cannot.

    ``MXFP8Linear`` has no fallback: it sends the GEMM to block-scaled ``torch._scaled_mm``
    and the activation cast to a triton kernel, and the weight cast to a compiled CUDA op.
    Each raises when unavailable, so a completed step used those kernels. Checking here
    turns the first failure into a message that names every missing prerequisite.
    """
    reasons = []
    if not has_compute_capability(10, 0):
        reasons.append("it requires an SM100 or newer GPU")

    # torchao registers this op only when it was built with its MXFP8 CUDA kernels for a
    # machine that reports SM100 and CUDA 12.8 or newer.
    from torchao.prototype.mx_formats import kernels  # noqa: F401

    if not hasattr(torch.ops.torchao, "mxfp8_quantize"):
        reasons.append("torchao lacks its MXFP8 CUDA kernels")
    if importlib.util.find_spec("triton") is None:
        reasons.append("the activation cast requires triton")
    return reasons


def _replace_with_mxfp8_linear(
    model: nn.Module, config: AOMXFP8LinearConfig, should_convert: Callable[[str], bool]
) -> list[str]:
    """Swap eligible ``nn.Linear`` modules for torchao's ``MXFP8Linear`` in place.

    ``should_convert`` decides which module names are candidates. The return value names
    the candidates left in their original precision because their dimensions are not
    divisible by the MX block size.
    """
    from torchao.prototype.moe_training.mxfp8_linear import MXFP8Linear

    kwargs = config.mx_linear_kwargs()
    skipped: list[str] = []

    def convert(parent: nn.Module, prefix: str) -> None:
        for name, module in list(parent.named_children()):
            fqn = f"{prefix}.{name}" if prefix else name
            if not isinstance(module, nn.Linear) or isinstance(module, MXFP8Linear):
                convert(module, fqn)
                continue
            if not should_convert(fqn):
                continue
            if any(d % MXFP8_BLOCK_SIZE for d in module.weight.shape):
                skipped.append(fqn)
                continue
            if (
                module.weight.dtype is not torch.bfloat16
                and config.kernel_preference is not AOKernelPreference.emulated
            ):
                raise OLMoConfigurationError(
                    f"MXFP8 needs BF16 parameters for module '{fqn}', found "
                    f"{module.weight.dtype}; use recipe.precision=bf16-native, or set "
                    "'train_module.float8_config.ao_mxfp8.kernel_preference=emulated'"
                )

            # The layer's parameters are replaced by the existing ones, so build the
            # replacement without allocating a second copy of the weights.
            replacement = MXFP8Linear(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                device="meta",
                **kwargs,
            )
            replacement.weight = module.weight
            replacement.bias = module.bias
            setattr(parent, name, replacement)

    convert(model, "")
    return skipped
