import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor.parallel import ParallelStyle, parallelize_module
from torch.distributed.tensor.placement_types import Placement, Replicate

from lobotomy.config import StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.dtypes import DType

from ..doc_utils import beta_feature
from .config import ModuleConfig
from .functional import l2_normalize
from .utils import get_tp_wrappers

__all__ = [
    "ActivationFunction",
    "BottleneckGatedFeedForward",
    "FeedForward",
    "FeedForwardConfig",
    "FeedForwardType",
    "NormalizedFeedForward",
    "UngatedFeedForward",
]


def _relu2(x: torch.Tensor) -> torch.Tensor:
    """Squared ReLU, the activation of a ReLU² MLP."""
    return F.relu(x).square()


class ActivationFunction(StrEnum):
    """
    An enumeration of the supported activation functions for feed-forward modules.
    """

    silu = "silu"
    """
    SiLU/Swish activation function, used for SwiGLU.
    """

    gelu_tanh = "gelu_tanh"
    """
    GELU with tanh approximation, used for GeGLU.
    """

    relu2 = "relu2"
    """
    Squared ReLU, ``relu(x) ** 2``. Combined with
    :attr:`FeedForwardType.ungated` this is the ReLU² MLP.
    """

    def build(self) -> Callable[[torch.Tensor], torch.Tensor]:
        if self == ActivationFunction.silu:
            return F.silu
        if self == ActivationFunction.gelu_tanh:
            return functools.partial(F.gelu, approximate="tanh")
        if self == ActivationFunction.relu2:
            return _relu2
        raise NotImplementedError(self)


class FeedForwardType(StrEnum):
    """
    An enumeration of the different feed-forward / MLP implementations.
    """

    default = "default"
    """
    ➡️ :class:`FeedForward`
    """

    normalized = "normalized"
    """
    ➡️ :class:`NormalizedFeedForward`
    """

    bottleneck_gated = "bottleneck_gated"
    """
    ➡️ :class:`BottleneckGatedFeedForward`
    """

    ungated = "ungated"
    """
    ➡️ :class:`UngatedFeedForward`
    """


_UNGATED_TYPES = frozenset({FeedForwardType.ungated})
"""Feed-forward implementations without a ``w3`` gate branch."""


@dataclass
class FeedForwardConfig(ModuleConfig):
    """
    A config for building :class:`FeedForward` modules.
    """

    hidden_size: int
    name: FeedForwardType = FeedForwardType.default
    """
    The name of the implementation.
    """
    bias: bool | None = None
    dtype: DType | None = None
    activation: ActivationFunction = ActivationFunction.silu
    """
    The activation function to use. See :class:`ActivationFunction` for options.
    """
    swiglu_limit: float | None = None
    """
    Optional finite, positive SwiGLU clamping limit. Before SiLU, cap the gate at this
    value and clamp the linear branch to its negative and positive values. ``None``
    disables clamping. Only supported with :attr:`ActivationFunction.silu`.
    """
    bottleneck_rank: int | None = None
    """
    The bottleneck rank ``r`` of the low-rank gate. Required for
    :attr:`FeedForwardType.bottleneck_gated` and rejected for the other implementations.
    """

    def _get_bottleneck_rank(self) -> int:
        if self.bottleneck_rank is None:
            raise OLMoConfigurationError(
                "bottleneck_rank is required for 'bottleneck_gated' feed-forward"
            )
        if self.bottleneck_rank < 1:
            raise OLMoConfigurationError("bottleneck_rank must be a positive integer")
        return self.bottleneck_rank

    def num_params(self, d_model: int) -> int:
        """
        The number of params that the module will have once built.

        :param d_model: The model dimensionality.
        """
        bias = self.bias if self.bias is not None else self.name != FeedForwardType.normalized
        num_projections = 2 if self.name in _UNGATED_TYPES else 3

        params = 0

        params += num_projections * d_model * self.hidden_size
        if bias:
            params += (num_projections - 1) * self.hidden_size + d_model

        # w1 + w3 scaling factors
        if self.name == FeedForwardType.normalized:
            params += 2 * self.hidden_size

        # bottleneck gate projections
        if self.name == FeedForwardType.bottleneck_gated:
            rank = self._get_bottleneck_rank()
            params += self.hidden_size * rank + rank * d_model
            if bias:
                params += rank + d_model

        return params

    def build(
        self, d_model: int, *, dtype: torch.dtype | None = None, init_device: str = "cpu"
    ) -> "FeedForward | UngatedFeedForward":
        """
        Build the corresponding feed-forward module.

        :param d_model: The model dimensionality.
        :param init_device: The device initialize the parameters on, e.g. "cpu", "meta".
        """
        kwargs = self.as_dict(exclude_none=True)
        kwargs.pop("name")
        kwargs.update(d_model=d_model, init_device=init_device)
        if self.dtype is not None:
            kwargs["dtype"] = self.dtype.as_pt()
        elif dtype is not None:
            kwargs["dtype"] = dtype

        if self.name != FeedForwardType.bottleneck_gated and self.bottleneck_rank is not None:
            raise OLMoConfigurationError(
                f"bottleneck_rank is only supported by 'bottleneck_gated' feed-forward, "
                f"got '{self.name}'"
            )

        try:
            if self.name == FeedForwardType.default:
                return FeedForward(**kwargs)
            if self.name == FeedForwardType.ungated:
                return UngatedFeedForward(**kwargs)
            if self.name == FeedForwardType.normalized:
                activation = kwargs.get("activation", ActivationFunction.silu)
                if activation != ActivationFunction.silu:
                    raise OLMoConfigurationError(
                        f"NormalizedFeedForward only supports 'silu' activation, got '{activation}'"
                    )
                return NormalizedFeedForward(**kwargs)
            if self.name == FeedForwardType.bottleneck_gated:
                self._get_bottleneck_rank()
                return BottleneckGatedFeedForward(**kwargs)
            raise NotImplementedError(self.name)
        except TypeError as e:
            raise OLMoConfigurationError(
                f"invalid options for '{self.name}' {self.__class__.__name__}, {e}"
            ) from e


class _DenseFeedForward(nn.Module):
    """
    A dense MLP with ``w1``/``w2`` projections and a shared tensor-parallel layout.

    Subclasses decide what the activation receives. :class:`FeedForward` multiplies an
    activated ``w1`` branch with a ``w3`` branch, while :class:`UngatedFeedForward`
    applies the activation to ``w1`` alone.
    """

    gated: bool = False
    """Whether the module has a ``w3`` projection that multiplies the activated branch."""

    def __init__(
        self,
        *,
        d_model: int,
        hidden_size: int,
        bias: bool = True,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
        activation: ActivationFunction = ActivationFunction.silu,
    ):
        super().__init__()
        self.d_model = d_model
        self.hidden_size = hidden_size
        self.activation = activation
        self.activation_fn = activation.build()
        self.swiglu_limit: float | None = None
        self.w1 = nn.Linear(d_model, hidden_size, bias=bias, dtype=dtype, device=init_device)
        self.w2 = nn.Linear(hidden_size, d_model, bias=bias, dtype=dtype, device=init_device)

    def hidden_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Map the module input to the hidden state consumed by ``w2``."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the feed-forward on the input ``x``.

        :param x: The input of shape ``(*, d_model)``.
        """
        return self.w2(self.hidden_activation(x))

    def apply_tp(
        self,
        tp_mesh: DeviceMesh,
        input_layout: Placement | None = None,
        output_layout: Placement | None = None,
        use_local_output: bool = True,
        float8_enabled: bool = False,
    ):
        rowwise_parallel, colwise_parallel, prepare_module_input = get_tp_wrappers(
            float8_enabled=float8_enabled
        )

        parallelize_module(
            module=self,
            device_mesh=tp_mesh,
            parallelize_plan=prepare_module_input(
                input_layouts=None if input_layout is None else (input_layout,),
                desired_input_layouts=(Replicate(),),
            ),
        )

        parallelize_plan: dict[str, ParallelStyle] = {
            "w1": colwise_parallel(),
            "w2": rowwise_parallel(output_layouts=output_layout, use_local_output=use_local_output),
        }
        if self.gated:
            parallelize_plan["w3"] = colwise_parallel()

        parallelize_module(
            module=self,
            device_mesh=tp_mesh,
            parallelize_plan=parallelize_plan,
        )

    def num_flops_per_token(self, seq_len: int) -> int:
        del seq_len
        # 6 FLOPs per parameter (2 ops * 3 for forward+backward)
        return 6 * sum(p.numel() for p in self.parameters())


class FeedForward(_DenseFeedForward):
    """
    Basic feed-forward module with gated activation (SwiGLU or GeGLU).

    :param swiglu_limit: Optional finite, positive limit for the SwiGLU gate and linear
        branch. The gate is capped above and the linear branch is clamped symmetrically.
    """

    gated = True

    def __init__(
        self,
        *,
        d_model: int,
        hidden_size: int,
        bias: bool = True,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
        activation: ActivationFunction = ActivationFunction.silu,
        swiglu_limit: float | None = None,
    ):
        if swiglu_limit is not None:
            if not math.isfinite(swiglu_limit) or swiglu_limit <= 0:
                raise OLMoConfigurationError("swiglu_limit must be finite and positive")
            if activation != ActivationFunction.silu:
                raise OLMoConfigurationError("swiglu_limit only supports 'silu' activation")
        super().__init__(
            d_model=d_model,
            hidden_size=hidden_size,
            bias=bias,
            dtype=dtype,
            init_device=init_device,
            activation=activation,
        )
        self.swiglu_limit = swiglu_limit
        self.w3 = nn.Linear(d_model, hidden_size, bias=bias, dtype=dtype, device=init_device)

    def hidden_activation(self, x: torch.Tensor) -> torch.Tensor:
        return self._gated_activation(self.w1(x), self.w3(x))

    def _gated_activation(self, gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
        if self.swiglu_limit is not None:
            gate = gate.clamp(max=self.swiglu_limit)
            linear = linear.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.activation_fn(gate) * linear


@beta_feature
class UngatedFeedForward(_DenseFeedForward):
    """
    Dense feed-forward without a gate branch: ``w2(activation(w1(x)))``.

    With :attr:`ActivationFunction.relu2` this is the ReLU² MLP. The module has two
    projections instead of three, so it needs a wider ``hidden_size`` than a SwiGLU MLP
    with the same parameter count.

    :param swiglu_limit: Rejected. Clamping only applies to the SwiGLU gate and linear
        branch.
    """

    def __init__(
        self,
        *,
        d_model: int,
        hidden_size: int,
        bias: bool = True,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
        activation: ActivationFunction = ActivationFunction.silu,
        swiglu_limit: float | None = None,
    ):
        if swiglu_limit is not None:
            raise OLMoConfigurationError(
                "swiglu_limit is only supported by gated feed-forward variants"
            )
        super().__init__(
            d_model=d_model,
            hidden_size=hidden_size,
            bias=bias,
            dtype=dtype,
            init_device=init_device,
            activation=activation,
        )

    def hidden_activation(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation_fn(self.w1(x))


@beta_feature
class NormalizedFeedForward(FeedForward):
    """
    An nGPT feed-forward implementation.

    :param swiglu_limit: Optional SwiGLU clamping limit, applied after the learned branch scales.
    """

    def __init__(
        self,
        *,
        d_model: int,
        hidden_size: int,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
        activation: ActivationFunction = ActivationFunction.silu,
        swiglu_limit: float | None = None,
    ):
        if activation != ActivationFunction.silu:
            raise OLMoConfigurationError(
                f"NormalizedFeedForward only supports 'silu' activation, got '{activation}'"
            )
        super().__init__(
            d_model=d_model,
            hidden_size=hidden_size,
            dtype=dtype,
            init_device=init_device,
            bias=False,
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        self.sw_init_value = 1.0
        self.sw_init_scaling = 1.0
        self.sw1 = torch.nn.Parameter(torch.empty(hidden_size, dtype=dtype, device=init_device))
        self.sw3 = torch.nn.Parameter(torch.empty(hidden_size, dtype=dtype, device=init_device))
        self.sqrt_d_model = math.sqrt(d_model)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.sw1)
        nn.init.ones_(self.sw3)
        with torch.no_grad():
            self.sw1.mul_(self.sw_init_scaling)
            self.sw3.mul_(self.sw_init_scaling)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sw1 = self.sw1 * ((self.sw_init_value / self.sw_init_scaling) * self.sqrt_d_model)
        sw3 = self.sw3 * (self.sw_init_value / self.sw_init_scaling)
        return self.w2(self._gated_activation(sw1 * self.w1(x), sw3 * self.w3(x)))

    def apply_tp(
        self,
        tp_mesh: DeviceMesh,
        input_layout: Placement | None = None,
        output_layout: Placement | None = None,
        use_local_output: bool = True,
        float8_enabled: bool = False,
    ):
        del tp_mesh, input_layout, output_layout, use_local_output, float8_enabled

        raise NotImplementedError(
            "TP is not implemented yet for the normalized feed-forward variant"
        )

    @torch.no_grad()
    def normalize_matrices(self):
        """
        Normalize the weights in all matrices. This should be called after each optimizer step, which
        the :class:`~lobotomy.modeling.train.train_module.TransformerTrainModule` will handle for you.
        """
        self._normalize_matrix(self.w1.weight)
        self._normalize_matrix(self.w2.weight, dim=0)
        self._normalize_matrix(self.w3.weight)

    def _normalize_matrix(self, w: torch.Tensor, dim: int = -1):
        w.copy_(l2_normalize(w, dim=dim))


@beta_feature
class BottleneckGatedFeedForward(FeedForward):
    """
    A feed-forward module with a low-rank Hadamard gate on the down projection output.

    Alongside the down projection, a bottleneck branch converts the activated hidden
    state from ``hidden_size`` to ``bottleneck_rank`` and back to ``d_model``, and its
    output is elementwise multiplied with the down projection output through a
    residual gate::

        h = activation(w1(x)) * w3(x)
        out = w2(h) * (1 + wb2(activation(wb1(h))))

    The gate branch is initialized close to zero, so the module starts out
    approximately equivalent to :class:`FeedForward` and learns the modulation.

    :param bottleneck_rank: The bottleneck rank ``r`` of the gate branch.
    """

    def __init__(
        self,
        *,
        d_model: int,
        hidden_size: int,
        bottleneck_rank: int,
        bias: bool = True,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
        activation: ActivationFunction = ActivationFunction.silu,
        swiglu_limit: float | None = None,
    ):
        super().__init__(
            d_model=d_model,
            hidden_size=hidden_size,
            bias=bias,
            dtype=dtype,
            init_device=init_device,
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        if bottleneck_rank < 1:
            raise OLMoConfigurationError("bottleneck_rank must be a positive integer")
        self.bottleneck_rank = bottleneck_rank
        self.wb1 = nn.Linear(
            hidden_size, bottleneck_rank, bias=bias, dtype=dtype, device=init_device
        )
        self.wb2 = nn.Linear(bottleneck_rank, d_model, bias=bias, dtype=dtype, device=init_device)
        self.reset_parameters()

    def reset_parameters(self):
        self.wb1.reset_parameters()
        # Start close to the ungated FeedForward by keeping the gate branch near zero.
        nn.init.normal_(self.wb2.weight, std=1e-3)
        if self.wb2.bias is not None:
            nn.init.zeros_(self.wb2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the feed-forward on the input ``x``.

        :param x: The input of shape ``(*, d_model)``.
        """
        h = self._gated_activation(self.w1(x), self.w3(x))
        gate = self.wb2(self.activation_fn(self.wb1(h)))
        return self.w2(h) * (1 + gate)

    def apply_tp(
        self,
        tp_mesh: DeviceMesh,
        input_layout: Placement | None = None,
        output_layout: Placement | None = None,
        use_local_output: bool = True,
        float8_enabled: bool = False,
    ):
        del tp_mesh, input_layout, output_layout, use_local_output, float8_enabled

        raise NotImplementedError(
            "TP is not implemented yet for the bottleneck gated feed-forward variant"
        )
