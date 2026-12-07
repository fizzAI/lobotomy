from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from lobotomy.config import Config, StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.dtypes import DType

if TYPE_CHECKING:
    from torchao.float8.config import (
        CastConfig,
        Float8GemmConfig,
        Float8LinearConfig,
        Float8LinearRecipeName,
        ScalingGranularity,
        ScalingType,
    )
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization.quantize_.common.kernel_preference import KernelPreference


T = TypeVar("T")


class _AOTypePlaceholder[T]:
    @property
    @abstractmethod
    def ao_type(self) -> type[T]:
        raise NotImplementedError

    def to_ao_type(self) -> T:
        if isinstance(self, Config):
            kwargs: dict[str, Any] = {}
            for key, value in self.as_dict(exclude_none=True, recurse=False).items():
                if isinstance(value, _AOTypePlaceholder):
                    kwargs[key] = value.to_ao_type()
                elif isinstance(value, DType):
                    kwargs[key] = value.as_pt()
                else:
                    kwargs[key] = value

            return self.ao_type(**kwargs)
        if isinstance(self, StrEnum):
            for option in self.ao_type:  # type: ignore[not-iterable]
                if option.value == self:
                    return option
            raise ValueError(self)
        raise NotImplementedError


class AOScalingType(_AOTypePlaceholder["ScalingType"], StrEnum):
    dynamic = "dynamic"
    disabled = "disabled"

    @property
    def ao_type(self) -> type["ScalingType"]:
        from torchao.float8.config import ScalingType

        return ScalingType


class AOScalingGranularity(_AOTypePlaceholder["ScalingGranularity"], StrEnum):
    tensorwise = "tensorwise"
    axiswise = "axiswise"

    @property
    def ao_type(self) -> type["ScalingGranularity"]:
        from torchao.float8.config import ScalingGranularity

        return ScalingGranularity


@dataclass
class AOCastConfig(Config, _AOTypePlaceholder["CastConfig"]):
    scaling_type: AOScalingType | None = None
    scaling_granularity: AOScalingGranularity | None = None
    target_dtype: DType | None = None

    @property
    def ao_type(self) -> type["CastConfig"]:
        from torchao.float8.config import CastConfig

        return CastConfig


@dataclass
class AOFloat8GemmConfig(Config, _AOTypePlaceholder["Float8GemmConfig"]):
    use_fast_accum: bool | None = False

    @property
    def ao_type(self) -> type["Float8GemmConfig"]:
        from torchao.float8.config import Float8GemmConfig

        return Float8GemmConfig


class AOFloat8LinearRecipe(_AOTypePlaceholder["Float8LinearRecipeName"], StrEnum):
    tensorwise = "tensorwise"
    rowwise = "rowwise"
    rowwise_with_gw_hp = "rowwise_with_gw_hp"

    @property
    def ao_type(self) -> type["Float8LinearRecipeName"]:
        from torchao.float8.config import Float8LinearRecipeName

        return Float8LinearRecipeName


class AOKernelPreference(_AOTypePlaceholder["KernelPreference"], StrEnum):
    emulated = "emulated"
    auto = "auto"

    @property
    def ao_type(self) -> type["KernelPreference"]:
        from torchao.quantization.quantize_.common.kernel_preference import (
            KernelPreference,
        )

        return KernelPreference


class AOScaleCalculationMode(_AOTypePlaceholder["ScaleCalculationMode"], StrEnum):
    floor = "floor"
    rceil = "rceil"
    ceil = "ceil"
    even = "even"

    @property
    def ao_type(self) -> type["ScaleCalculationMode"]:
        from torchao.prototype.mx_formats.config import ScaleCalculationMode

        return ScaleCalculationMode


@dataclass
class AOFloat8LinearConfig(Config, _AOTypePlaceholder["Float8LinearConfig"]):
    """
    This matches the config from torchao.
    """

    cast_config_input: AOCastConfig | None = None
    cast_config_input_for_grad_weight: AOCastConfig | None = None
    cast_config_weight: AOCastConfig | None = None
    cast_config_weight_for_grad_input: AOCastConfig | None = None
    cast_config_grad_output: AOCastConfig | None = None
    cast_config_grad_output_for_grad_weight: AOCastConfig | None = None
    gemm_config_output: AOFloat8GemmConfig | None = None
    gemm_config_grad_input: AOFloat8GemmConfig | None = None
    gemm_config_grad_weight: AOFloat8GemmConfig | None = None
    enable_fsdp_float8_all_gather: bool | None = None
    pad_inner_dim: bool | None = None
    emulate: bool | None = None
    round_scales_to_power_of_2: bool | None = None

    @staticmethod
    def recommended(**kwargs: Any) -> "AOFloat8LinearConfig":
        return AOFloat8LinearConfig(
            enable_fsdp_float8_all_gather=True,
            round_scales_to_power_of_2=True,
            **kwargs,
        )

    @property
    def ao_type(self) -> type["Float8LinearConfig"]:
        from torchao.float8.config import Float8LinearConfig

        return Float8LinearConfig


@dataclass
class AOMXFP8LinearConfig(Config):
    """
    Settings for torchao's ``MXFP8Linear``, which replaces eligible ``nn.Linear`` modules.

    torchao 0.17 removed ``MXLinearConfig``, so this no longer mirrors a torchao config.
    MXFP8 training is a module swap with fixed ``float8_e4m3fn`` elements in 32-element
    blocks; ``torchao.prototype.moe_training.mxfp8_linear`` provides the layer.

    The layer quantizes activations, weights, and gradients dynamically in both the
    forward and backward GEMMs. Activations and, unless kernels are emulated, parameters
    must be BF16.
    """

    kernel_preference: AOKernelPreference = AOKernelPreference.auto
    """
    ``auto`` uses the Blackwell kernels; ``emulated`` casts and multiplies in PyTorch,
    which runs anywhere but is much slower. ``MXFP8Linear`` implements no other choice.
    """
    scale_calculation_mode: AOScaleCalculationMode = AOScaleCalculationMode.rceil
    """
    MX block scaling. ``rceil`` is the NVIDIA recipe; ``floor`` is prone to overflow and
    poor for gradient quantization.
    """
    wgrad_with_hp: bool = False
    """compute the weight gradient in high precision instead of MXFP8"""

    def __post_init__(self):
        self.validate()

    def validate(self):
        # Only the floor and rceil MXFP8 cast kernels exist.
        if self.scale_calculation_mode not in (
            AOScaleCalculationMode.floor,
            AOScaleCalculationMode.rceil,
        ):
            raise OLMoConfigurationError(
                "MXFP8 supports 'floor' or 'rceil' scale calculation, not "
                f"'{self.scale_calculation_mode}'"
            )

    def mx_linear_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for constructing a torchao ``MXFP8Linear``."""
        return {
            "kernel_preference": self.kernel_preference.to_ao_type(),
            "scale_calculation_mode": self.scale_calculation_mode.to_ao_type(),
            "wgrad_with_hp": self.wgrad_with_hp,
        }
