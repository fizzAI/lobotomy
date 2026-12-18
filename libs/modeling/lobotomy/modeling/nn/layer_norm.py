from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from lobotomy.config import StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.accelerator import resolve
from lobotomy.runtime.dtypes import DType

from ..kernels._triton import npu_triton_ready
from .config import ModuleConfig

__all__ = [
    "CuTeRMSNorm",
    "DyT",
    "FusedRMSNorm",
    "LayerNorm",
    "LayerNormConfig",
    "LayerNormType",
    "QwenRMSNorm",
    "RMSNorm",
]


class LayerNormType(StrEnum):
    """
    An enumeration of the different layer norm implementations.
    """

    default = "default"
    """
    ➡️ :class:`LayerNorm`
    """
    rms = "rms"
    """
    ➡️ :class:`RMSNorm`
    """
    qwen_rms = "qwen_rms"
    """
    ➡️ :class:`QwenRMSNorm`
    """
    cute_rms = "cute_rms"
    """
    ➡️ :class:`CuTeRMSNorm`
    """
    fused_rms = "fused_rms"
    """
    ➡️ :class:`FusedRMSNorm`
    """
    dyt = "dyt"
    """
    ➡️ :class:`DyT`
    """


@dataclass
class LayerNormConfig(ModuleConfig):
    """
    A config for conveniently building any one of the different layer norm classes.

    See the classes referenced by :class:`LayerNormType` to learn which fields are valid for
    each implementation.
    """

    name: LayerNormType = LayerNormType.default
    """
    The name of the implementation.
    """
    eps: float | None = None
    elementwise_affine: bool | None = None
    bias: bool | None = None
    full_precision: bool | None = None
    dtype: DType | None = None
    alpha: float | None = None
    """
    The initial value of the learnable scalar for :class:`DyT`. Ignored by other
    implementations.
    """

    def num_params(self, size: int) -> int:
        """
        The number of parameters in the module once built.

        :param size: The size of the input along the dimension to be normalized.
        """
        elementwise_affine = (
            self.elementwise_affine if self.elementwise_affine is not None else True
        )
        bias = self.bias if self.bias is not None else True
        ln_params = 1 if self.name == LayerNormType.dyt else 0
        if elementwise_affine:
            ln_params += size
            if bias:
                ln_params += size
        return ln_params

    def build(self, size: int, init_device: str = "cpu") -> nn.Module:
        """
        Construct the corresponding LayerNorm class.

        :param size: The size of the input along the dimension to be normalized.
        :param init_device: The device initialize the parameters on, e.g. "cpu", "meta".
        """
        kwargs = self.as_dict(exclude_none=True)
        kwargs.pop("name")
        if (dtype := kwargs.pop("dtype", None)) is not None:
            kwargs.update(dtype=dtype.as_pt())
        if self.name == LayerNormType.dyt:
            # DyT has no epsilon, but presets set one on the shared config for the
            # implementation that does.
            kwargs.pop("eps", None)

        try:
            if self.name == LayerNormType.default:
                return LayerNorm(size=size, init_device=init_device, **kwargs)
            if self.name == LayerNormType.rms:
                return RMSNorm(size=size, init_device=init_device, **kwargs)
            if self.name == LayerNormType.qwen_rms:
                return QwenRMSNorm(size=size, init_device=init_device, **kwargs)
            if self.name == LayerNormType.cute_rms:
                return CuTeRMSNorm(size=size, init_device=init_device, **kwargs)
            if self.name == LayerNormType.fused_rms:
                return FusedRMSNorm(size=size, init_device=init_device, **kwargs)
            if self.name == LayerNormType.dyt:
                return DyT(size=size, init_device=init_device, **kwargs)
            raise NotImplementedError(self.name)
        except TypeError as e:
            raise OLMoConfigurationError(
                f"invalid options for '{self.name}' {self.__class__.__name__}, {e}"
            ) from e


class LayerNorm(nn.Module):
    """
    Layer normalization.

    :param size: The size of the input along the dimension to be normalized.
    :param eps: The epsilon used for numerical stability.
    :param elementwise_affine: Whether to include an element-wise affine transform.
    :param bias: Whether the element-wise affine should include an element-wise bias.
        Ignored if ``elementwise_affine=False``.
    :param full_precision: Force the operation to run in full precision regardless of the input
        data type.
    :param dtype: The default data type to use for the weight and bias in the element-wise affine.
        If ``full_precision=False`` it can be useful to set this to the expected input data type.
        Ignored if ``elementwise_affine=False``.
    :param init_device: The device used when initializing the element-wise weight/bias.
    """

    def __init__(
        self,
        *,
        size: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        full_precision: bool = True,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ):
        super().__init__()
        self.normalized_shape = (size,)
        self.eps = eps
        self.full_precision = full_precision
        if elementwise_affine:
            self.weight = nn.Parameter(
                torch.ones(self.normalized_shape, dtype=dtype, device=init_device)
            )
            if bias:
                self.bias = nn.Parameter(
                    torch.zeros(self.normalized_shape, dtype=dtype, device=init_device)
                )
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("bias", None)
            self.register_parameter("weight", None)
        self.reset_parameters()

    def reset_parameters(self):
        if self.weight is not None:
            torch.nn.init.ones_(self.weight)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def extra_repr(self):
        if self.weight is not None and self.bias is not None:
            return f"{tuple(self.weight.shape)}, bias=True, eps={self.eps}"
        if self.weight is not None:
            return f"{tuple(self.weight.shape)}, eps={self.eps}"
        return f"eps={self.eps}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply layer norm.

        :param x: The input.
        """
        with torch.autocast(enabled=False, device_type=x.device.type):
            og_dtype = x.dtype

            if self.full_precision:
                x = x.float()

            x = F.layer_norm(
                x,
                self.normalized_shape,
                weight=None if self.weight is None else self.weight.type_as(x),
                bias=None if self.bias is None else self.bias.type_as(x),
                eps=self.eps,
            )

            return x.to(og_dtype)


class DyT(nn.Module):
    """
    Dynamic Tanh (DyT), a normalization-free replacement for layer norm.

    ``DyT(x) = weight * tanh(alpha * x) + bias``, where ``alpha`` is a learnable scalar
    and the weight and bias are optional element-wise affine parameters.

    :param size: The size of the input along the dimension to be scaled.
    :param alpha: The initial value of the learnable scalar.
    :param elementwise_affine: Whether to include an element-wise scale and bias.
    :param bias: Whether the element-wise affine should include an element-wise bias.
        Ignored if ``elementwise_affine=False``.
    :param full_precision: Force the operation to run in full precision regardless of the input
        data type.
    :param dtype: The default data type to use for the parameters. If ``full_precision=False``
        it can be useful to set this to the expected input data type.
    :param init_device: The device used when initializing the parameters.
    """

    def __init__(
        self,
        *,
        size: int,
        alpha: float = 0.5,
        elementwise_affine: bool = True,
        bias: bool = True,
        full_precision: bool = True,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ):
        super().__init__()
        self.normalized_shape = (size,)
        self.full_precision = full_precision
        self.alpha = nn.Parameter(torch.full((), alpha, dtype=dtype, device=init_device))
        if elementwise_affine:
            self.weight = nn.Parameter(
                torch.ones(self.normalized_shape, dtype=dtype, device=init_device)
            )
            if bias:
                self.bias = nn.Parameter(
                    torch.zeros(self.normalized_shape, dtype=dtype, device=init_device)
                )
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("bias", None)
            self.register_parameter("weight", None)
        self.reset_parameters()

    def reset_parameters(self):
        if self.weight is not None:
            torch.nn.init.ones_(self.weight)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def extra_repr(self):
        return f"{tuple(self.normalized_shape)}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply DyT.

        :param x: The input.
        """
        with torch.autocast(enabled=False, device_type=x.device.type):
            og_dtype = x.dtype

            if self.full_precision:
                x = x.float()

            x = torch.tanh(self.alpha.type_as(x) * x)

            if self.weight is not None:
                x = self.weight.type_as(x) * x
            if self.bias is not None:
                x = x + self.bias.type_as(x)

            return x.to(og_dtype)


class RMSNorm(LayerNorm):
    """
    RMSNorm, a simplified layer norm implementation.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMSNorm.

        :param x: The input.
        """
        with torch.autocast(enabled=False, device_type=x.device.type):
            fused = self._fused_forward(x)
            if fused is not None:
                return fused

            og_dtype = x.dtype

            if self.full_precision:
                x = x.float()

            variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + self.eps)

            if self.weight is not None:
                if self.bias is not None:
                    x = self.weight.type_as(x) * x + self.bias.type_as(x)
                else:
                    x = self.weight.type_as(x) * x

            return x.to(og_dtype)

    def _fused_forward(self, x: torch.Tensor) -> torch.Tensor | None:
        """The blocked Triton RMS norm, when the device prefers it over the native chain.

        Returns ``None`` to keep the native path. The kernel accumulates in fp32 and
        multiplies the affine weight in fp32 before rounding to the input dtype, which
        is the order this module uses with ``full_precision=True``, so it replaces the
        fp32 round trip and its slow backward on some devices. A bias is not supported
        by the kernel. The kernel is a traceable custom op, so the compiled path uses it
        too rather than the native chain, which fuses poorly on these devices.
        """
        if (
            not self.full_precision
            or self.bias is not None
            or x.dtype not in (torch.float32, torch.bfloat16)
            or not resolve(x.device).prefers_fused_rms_norm
            or not npu_triton_ready("the fused RMS norm")
        ):
            return None
        try:
            from ..kernels.npu.rms_norm import fused_rms_norm
        except ImportError:
            return None
        return fused_rms_norm(x, self.normalized_shape, self.eps, self.weight)


class QwenRMSNorm(RMSNorm):
    """
    RMSNorm variant matching HuggingFace's ``Qwen3RMSNorm`` rounding order: the input is
    cast back to its original dtype before being multiplied by the affine weight, so the
    weight multiply happens in the input dtype rather than fp32.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(enabled=False, device_type=x.device.type):
            og_dtype = x.dtype

            if self.full_precision:
                x = x.float()

            variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + self.eps)
            x = x.to(og_dtype)

            if self.weight is not None:
                x = x * self.weight.type_as(x)
            if self.bias is not None:
                x = x + self.bias.type_as(x)

            return x


class CuTeRMSNorm(RMSNorm):
    """
    A CuTe-based implementation from the QuACK library.

    .. warning::
        This requires `quack <https://github.com/Dao-AILab/quack>`_ to be installed.

    """

    def __init__(
        self,
        *,
        size: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        full_precision: bool = True,
        init_device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        from quack import rmsnorm as rms_norm_fn  # type: ignore[missing-import]

        if not full_precision:
            # the CUTE kernel always casts to full precision internally
            raise NotImplementedError(
                f"Currently only 'full_precision=True' is supported with "
                f"'{self.__class__.__name__}'"
            )

        super().__init__(
            size=size,
            eps=eps,
            elementwise_affine=elementwise_affine,
            bias=bias,
            full_precision=full_precision,
            dtype=dtype,
            init_device=init_device,
        )
        self._rms_norm_fn = rms_norm_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._rms_norm_fn(
            x,
            weight=None if self.weight is None else self.weight.type_as(x),
            bias=None if self.bias is None else self.bias.type_as(x),
            eps=self.eps,
        ).to(x.dtype)


class FusedRMSNorm(RMSNorm):
    """
    A "fused" triton-based implementation of :class:`RMSNorm`.

    .. warning::
        This requires `flash-attn <https://github.com/Dao-AILab/flash-attention>`_ to be installed.

    .. warning::
        Currently only ``elementwise_affine=True`` is supported.
    """

    def __init__(
        self,
        *,
        size: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        full_precision: bool = True,
        init_device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        from flash_attn.ops.triton.layer_norm import rms_norm_fn  # type: ignore[missing-import]

        if not elementwise_affine:
            raise NotImplementedError(
                f"Currently only 'elementwise_affine=True' is supported with "
                f"'{self.__class__.__name__}'"
            )
        if not full_precision:
            # the triton kernel always casts to full precision internally
            raise NotImplementedError(
                f"Currently only 'full_precision=True' is supported with "
                f"'{self.__class__.__name__}'"
            )

        super().__init__(
            size=size,
            eps=eps,
            elementwise_affine=elementwise_affine,
            bias=bias,
            full_precision=full_precision,
            dtype=dtype,
            init_device=init_device,
        )
        self._rms_norm_fn = rms_norm_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        og_dtype = x.dtype
        if self.full_precision:
            x = x.float()
        return self._rms_norm_fn(
            x,
            self.weight.type_as(x),
            None if self.bias is None else self.bias.type_as(x),
            eps=self.eps,
        ).to(og_dtype)
