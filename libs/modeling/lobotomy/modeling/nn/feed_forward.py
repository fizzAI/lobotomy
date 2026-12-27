import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from lobotomy.config import StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.accelerator import resolve
from lobotomy.runtime.dtypes import DType

from ..doc_utils import beta_feature
from ..kernels._triton import npu_triton_ready
from .config import ModuleConfig
from .param import mark_hyperball_exempt

__all__ = [
    "ActivationFunction",
    "FeedForward",
    "FeedForwardConfig",
    "FeedForwardType",
    "FiLM",
    "FiLMConfig",
    "STEMFeedForward",
    "UngatedFeedForward",
]


class _NPUBatchedKLinear(torch.autograd.Function):
    """BF16 linear on Ascend using batched-K ``bmm`` for large-K ``dw``."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, contig_rhs: bool, splits: int
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        ctx.save_for_backward(x_2d, weight)
        ctx.orig_shape = orig_shape
        ctx.splits = splits
        rhs = weight.t().contiguous() if contig_rhs else weight.t()
        return torch.mm(x_2d, rhs).reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        dy_2d = grad_output.reshape(-1, weight.shape[0]).contiguous()
        rows = dy_2d.shape[0]
        splits = ctx.splits
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(dy_2d, weight).reshape(ctx.orig_shape)
        if ctx.needs_input_grad[1]:
            if rows >= 16384 and rows % splits == 0:
                chunk = rows // splits
                dy_b = dy_2d.view(splits, chunk, weight.shape[0]).transpose(1, 2)
                x_b = x_2d.contiguous().view(splits, chunk, x_2d.shape[1])
                dw = torch.bmm(dy_b, x_b).sum(dim=0)
            else:
                dw = torch.mm(dy_2d.t(), x_2d)
        return dx, dw, None, None


def _has_module_hooks(module: nn.Module) -> bool:
    module_ns = nn.modules.module
    return bool(
        module._forward_hooks  # noqa: SLF001
        or module._forward_pre_hooks  # noqa: SLF001
        or module._backward_hooks  # noqa: SLF001
        or module._backward_pre_hooks  # noqa: SLF001
        or module_ns._global_forward_hooks  # noqa: SLF001
        or module_ns._global_forward_pre_hooks  # noqa: SLF001
        or module_ns._global_backward_hooks  # noqa: SLF001
        or module_ns._global_backward_pre_hooks  # noqa: SLF001
    )


def npu_bf16_linear(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run BF16 ``nn.Linear`` with batched-K ``dw`` and contiguous large RHS on Ascend."""
    if (
        type(layer) is nn.Linear
        and layer.bias is None
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and layer.weight.dtype == torch.bfloat16
        and layer.weight.is_contiguous()
        and layer.weight.shape[0] >= 512
        and layer.weight.shape[1] >= 512
        and x.numel() // x.shape[-1] >= 16384
        and (x.numel() // x.shape[-1]) % 8 == 0
        and not torch.is_autocast_enabled("npu")
        and not _has_module_hooks(layer)
    ):
        max_dim = max(layer.weight.shape[0], layer.weight.shape[1])
        # Materialize the contiguous transpose for large FFN weights (w1 and w2)
        # to avoid slower non-contiguous RHS handling in F.linear on Ascend.
        contig_rhs = max_dim >= 2048
        splits = 4 if max_dim <= 1024 else 8
        return _NPUBatchedKLinear.apply(x, layer.weight, contig_rhs, splits)
    return layer(x)


def _relu2(x: torch.Tensor) -> torch.Tensor:
    """Squared ReLU, the activation of a ReLU² MLP."""
    from ..kernels.npu.relu2 import relu2

    return relu2(x)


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


def _film_window(token_embeddings: torch.Tensor, n: int) -> torch.Tensor:
    """Concatenate the current embedding with the ``n - 1`` preceding sequence embeddings.

    The sequence axis is the second-to-last dimension. Positions before the start of the
    sequence receive zero embeddings, and the concatenation is ordered oldest to newest.
    """
    if n == 1:
        return token_embeddings
    seq_len = token_embeddings.shape[-2]
    padding = token_embeddings.new_zeros(
        (*token_embeddings.shape[:-2], n - 1, token_embeddings.shape[-1])
    )
    padded = torch.cat((padding, token_embeddings), dim=-2)
    return torch.cat(
        [padded[..., start : start + seq_len, :] for start in range(n)],
        dim=-1,
    )


@beta_feature
@dataclass
class FiLMConfig(ModuleConfig):
    """
    A config for building :class:`FiLM` modulation of a feed-forward module.

    :param rank: The intermediate dimensionality of the modulation map. ``None`` uses one
        full-rank projection from the embedding to the modulation.
    :param n: The number of token embeddings in the conditioning window, including the
        current position and the ``n - 1`` preceding positions. The FiLM input width and
        parameter count grow with ``n``.
    """

    rank: int | None = None
    n: int = 1

    def __post_init__(self):
        if self.rank is not None and (
            isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1
        ):
            raise OLMoConfigurationError("FiLMConfig 'rank' must be a positive integer or None")
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 1:
            raise OLMoConfigurationError("FiLMConfig 'n' must be a positive integer")

    def num_params(self, d_model: int, hidden_size: int) -> int:
        """
        The number of parameters the module will have once built.

        :param d_model: The model dimensionality, which is the width of the embedding the
            modulation reads.
        :param hidden_size: The width of the feed-forward hidden activation.
        """
        out_features = 2 * hidden_size
        input_size = d_model * self.n
        params = out_features
        if self.rank is None:
            return params + input_size * out_features
        return params + self.rank * (input_size + out_features)

    def build(
        self,
        d_model: int,
        hidden_size: int,
        *,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> "FiLM":
        """
        Build the corresponding modulation module.

        :param d_model: The width of the embedding the modulation reads.
        :param hidden_size: The width of the feed-forward hidden activation.
        :param dtype: The parameter dtype.
        :param init_device: The device to initialize the parameters on.
        """
        return FiLM(
            d_model,
            hidden_size,
            rank=self.rank,
            n=self.n,
            dtype=dtype,
            init_device=init_device,
        )


class FiLM(nn.Module):
    """
    Feature-wise linear modulation of a feed-forward hidden activation.

    A projection maps the input embeddings of the current position and up to ``n - 1``
    preceding positions to a scale and shift, one of each per hidden channel:
    ``hidden * (1 + gamma) + beta``. The projection output is zero at initialization, so
    the module starts as the unmodulated feed-forward. The factorization's down projection
    only receives gradient once that output leaves zero.

    The map is a single projection at full rank, or a down/up factorization when ``rank`` is
    set. With ``n = 1`` the modulation reads only the embedding of the current position.
    With larger ``n`` it reads the current embedding and the preceding sequence positions,
    zero-padded before the start of the sequence. Cached decoding is not supported for
    historical windows yet.

    The projection runs in float32, except that BF16 weights and token embeddings stay in
    BF16, and the caller casts the result to the activation dtype.

    :param d_model: The width of the embedding the modulation reads.
    :param hidden_size: The width of the feed-forward hidden activation.
    :param rank: The intermediate dimensionality of the modulation map. ``None`` uses one
        full-rank projection.
    :param n: The number of token embeddings in the conditioning window, including the
        current position.
    """

    def __init__(
        self,
        d_model: int,
        hidden_size: int,
        *,
        rank: int | None = None,
        n: int = 1,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ):
        super().__init__()
        self.d_model = d_model
        self.hidden_size = hidden_size
        self.rank = rank
        self.n = n
        input_size = d_model * n
        in_features = input_size if rank is None else rank
        self.down_weight = (
            None
            if rank is None
            else nn.Parameter(torch.empty(rank, input_size, dtype=dtype, device=init_device))
        )
        self.up_weight = nn.Parameter(
            torch.empty(2 * hidden_size, in_features, dtype=dtype, device=init_device)
        )
        self.bias = nn.Parameter(torch.empty(2 * hidden_size, dtype=dtype, device=init_device))
        # Leave a usable module when the module is constructed directly.
        # Transformer.init_weights re-initializes it with its own generator.
        if self.down_weight is not None:
            nn.init.normal_(self.down_weight, std=input_size**-0.5)
        self.reset_parameters()
        # The output projection starts at zero so the modulation starts as an identity, which
        # only holds if the optimizer may move it away from zero.
        mark_hyperball_exempt(self, "up_weight")

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Initialize an identity modulation, keeping the down projection when there is one."""
        del generator
        nn.init.zeros_(self.up_weight)
        nn.init.zeros_(self.bias)

    def _window(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        return _film_window(token_embeddings, self.n)

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Map token embeddings to the concatenated ``(gamma, beta)``, shape ``(*, 2 * hidden_size)``.
        """
        token_embeddings = self._window(token_embeddings)
        with torch.autocast(token_embeddings.device.type, enabled=False):
            hidden = token_embeddings.float()
            if self.down_weight is not None:
                hidden = F.linear(hidden, self.down_weight.float())
            return F.linear(hidden, self.up_weight.float(), self.bias.float())

    def modulate(self, hidden: torch.Tensor, token_embeddings: torch.Tensor | None) -> torch.Tensor:
        """Apply the scale and shift predicted from ``token_embeddings`` to ``hidden``."""
        if token_embeddings is None:
            raise ValueError(
                "This feed-forward is configured with FiLM modulation, which requires the "
                "input token embeddings"
            )
        token_embeddings = self._window(token_embeddings)
        with torch.autocast(token_embeddings.device.type, enabled=False):
            half = self.hidden_size
            bf16 = (
                token_embeddings.dtype == self.up_weight.dtype == self.bias.dtype == torch.bfloat16
                and (self.down_weight is None or self.down_weight.dtype == torch.bfloat16)
            )
            if bf16:
                encoded = token_embeddings
                if self.down_weight is not None:
                    encoded = F.linear(encoded, self.down_weight)
                gamma = F.linear(encoded, self.up_weight[:half], self.bias[:half])
                beta = F.linear(encoded, self.up_weight[half:], self.bias[half:])
            else:
                encoded = token_embeddings.float()
                if self.down_weight is not None:
                    encoded = F.linear(encoded, self.down_weight.float())
                gamma = F.linear(encoded, self.up_weight[:half].float(), self.bias[:half].float())
                beta = F.linear(encoded, self.up_weight[half:].float(), self.bias[half:].float())
        return hidden * (1 + gamma.to(hidden.dtype)) + beta.to(hidden.dtype)

    def project_modulated(
        self,
        hidden: torch.Tensor,
        token_embeddings: torch.Tensor | None,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Apply the modulation and a following linear in one BF16 fast path.

        The shift ``beta`` is projected through the linear directly as
        ``encoded @ (weight @ U_beta)^T`` instead of materializing a full-width
        ``beta`` tensor. Returns ``None`` when the BF16 path does not apply, so
        the caller runs the generic modulation path.
        """
        if token_embeddings is None:
            return None
        token_embeddings = self._window(token_embeddings)
        if not (
            token_embeddings.dtype
            == self.up_weight.dtype
            == self.bias.dtype
            == weight.dtype
            == torch.bfloat16
            and (self.down_weight is None or self.down_weight.dtype == torch.bfloat16)
            and (bias is None or bias.dtype == torch.bfloat16)
        ):
            return None
        with torch.autocast(token_embeddings.device.type, enabled=False):
            encoded = token_embeddings
            if self.down_weight is not None:
                encoded = F.linear(encoded, self.down_weight)
            half = self.hidden_size
            gamma = F.linear(encoded, self.up_weight[:half], self.bias[:half])
            beta_weight = self.up_weight[half:]
            beta_bias = self.bias[half:]
            folded_weight = weight @ beta_weight
            folded_bias = weight @ beta_bias
            if bias is not None:
                folded_bias = folded_bias + bias
            scaled = hidden * (1 + gamma)
            projected = F.linear(scaled, weight)
            return projected + F.linear(encoded, folded_weight, folded_bias)


class FeedForwardType(StrEnum):
    """
    An enumeration of the different feed-forward / MLP implementations.
    """

    default = "default"
    """
    ➡️ :class:`FeedForward`
    """

    ungated = "ungated"
    """
    ➡️ :class:`UngatedFeedForward`
    """

    stem = "stem"
    """
    ➡️ :class:`STEMFeedForward`
    """


_NO_W3_TYPES = frozenset({FeedForwardType.ungated, FeedForwardType.stem})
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
    film: FiLMConfig | None = None
    """
    Modulate the hidden activation with a scale and shift predicted from the input embeddings
    of the current and preceding positions. ``None`` disables modulation. Not supported by
    :attr:`FeedForwardType.stem`.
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
    offload: bool = False
    """
    Keep the STEM token table in CPU memory and copy the rows used by each batch to the
    compute device. Only supported by :attr:`FeedForwardType.stem`, and only for
    inference: the offloaded table is a parameter without a gradient path in this mode.
    """
    dedup: bool = True
    """
    Look up each distinct token once per forward and expand the result. Only supported by
    :attr:`FeedForwardType.stem`.
    """

    def num_params(self, d_model: int, *, vocab_size: int | None = None) -> int:
        """
        The number of params that the module will have once built.

        :param d_model: The model dimensionality.
        :param vocab_size: The vocabulary size. Required by STEM, which stores a table
            with one row per token.
        """
        bias = self.bias if self.bias is not None else True
        num_projections = 2 if self.name in _NO_W3_TYPES else 3

        params = 0

        params += num_projections * d_model * self.hidden_size
        if bias:
            params += (num_projections - 1) * self.hidden_size + d_model
        if self.name == FeedForwardType.stem:
            if vocab_size is None:
                raise OLMoConfigurationError("STEM feed-forward requires vocab_size")
            params += vocab_size * self.hidden_size
        if self.film is not None:
            params += self.film.num_params(d_model, self.hidden_size)

        return params

    def build(
        self,
        d_model: int,
        *,
        dtype: torch.dtype | None = None,
        init_device: str = "cpu",
        vocab_size: int | None = None,
    ) -> "FeedForward | UngatedFeedForward | STEMFeedForward":
        """
        Build the corresponding feed-forward module.

        :param d_model: The model dimensionality.
        :param init_device: The device initialize the parameters on, e.g. "cpu", "meta".
        :param vocab_size: The vocabulary size. Required by STEM. The transformer passes
            its own vocabulary size when it builds a block.
        """
        kwargs = self.as_dict(exclude_none=True)
        kwargs.pop("name")
        offload = kwargs.pop("offload", False)
        dedup = kwargs.pop("dedup", True)
        # `as_dict` turned the config into a plain mapping; pass the config itself through.
        kwargs.pop("film", None)
        kwargs.update(d_model=d_model, init_device=init_device)
        if self.dtype is not None:
            kwargs["dtype"] = self.dtype.as_pt()
        elif dtype is not None:
            kwargs["dtype"] = dtype

        try:
            if self.name == FeedForwardType.stem:
                if vocab_size is None:
                    raise OLMoConfigurationError(
                        "STEM feed-forward requires vocab_size, which the transformer "
                        "supplies when it builds a block"
                    )
                if self.swiglu_limit is not None:
                    raise OLMoConfigurationError("swiglu_limit is not supported by STEM")
                if self.film is not None:
                    raise OLMoConfigurationError("film is not supported by STEM")
                return STEMFeedForward(
                    vocab_size=vocab_size, offload=offload, dedup=dedup, **kwargs
                )
            if offload or not dedup:
                raise OLMoConfigurationError(
                    "The 'offload' and 'dedup' options are only supported by STEM feed-forward"
                )
            kwargs["film"] = self.film
            if self.name == FeedForwardType.default:
                return FeedForward(**kwargs)
            if self.name == FeedForwardType.ungated:
                return UngatedFeedForward(**kwargs)
            raise NotImplementedError(self.name)
        except TypeError as e:
            raise OLMoConfigurationError(
                f"invalid options for '{self.name}' {self.__class__.__name__}, {e}"
            ) from e


class _DenseFeedForward(nn.Module):
    """
    A dense MLP with ``w1``/``w2`` projections and a shared layout.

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
        film: FiLMConfig | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.hidden_size = hidden_size
        self.activation = activation
        self.activation_fn = activation.build()
        self.swiglu_limit: float | None = None
        self.film = (
            None
            if film is None
            else film.build(d_model, hidden_size, dtype=dtype, init_device=init_device)
        )
        self.w1 = nn.Linear(d_model, hidden_size, bias=bias, dtype=dtype, device=init_device)
        self.w2 = nn.Linear(hidden_size, d_model, bias=bias, dtype=dtype, device=init_device)

    def hidden_activation(
        self, x: torch.Tensor, *, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Map the module input to the hidden state consumed by ``w2``."""
        raise NotImplementedError

    def forward(
        self,
        x: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        token_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run the feed-forward on the input ``x``.

        :param x: The input of shape ``(*, d_model)``.
        :param input_ids: Token IDs matching the leading dimensions of ``x``. STEM uses
            them to select table rows; other implementations ignore them.
        :param token_embeddings: The input embedding of each position, shape
            ``(*, d_model)``. Required by, and only read by, a FiLM-modulated feed-forward.
        """
        hidden = self.hidden_activation(x, input_ids=input_ids)
        if self.film is not None:
            if type(self.w2) is nn.Linear and not (
                self.w2._forward_hooks  # noqa: SLF001
                or self.w2._forward_pre_hooks  # noqa: SLF001
            ):
                projected = self.film.project_modulated(
                    hidden, token_embeddings, self.w2.weight, self.w2.bias
                )
                if projected is not None:
                    return projected
            hidden = self.film.modulate(hidden, token_embeddings)
        return npu_bf16_linear(self.w2, hidden)

    def num_flops_per_token(self, seq_len: int) -> int:
        del seq_len
        # 6 FLOPs per parameter (2 ops * 3 for forward+backward)
        return 6 * sum(p.numel() for p in self.parameters())


class FeedForward(_DenseFeedForward):
    """
    Basic feed-forward module with gated activation (SwiGLU or GeGLU).

    :param swiglu_limit: Optional finite, positive limit for the SwiGLU gate and linear
        branch. The gate is capped above and the linear branch is clamped symmetrically.
    :param film: Optional modulation of the hidden activation, conditioned on the input
        embeddings of the current and preceding positions.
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
        film: FiLMConfig | None = None,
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
            film=film,
        )
        self.swiglu_limit = swiglu_limit
        self.w3 = nn.Linear(d_model, hidden_size, bias=bias, dtype=dtype, device=init_device)

    def hidden_activation(
        self, x: torch.Tensor, *, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        del input_ids
        return self._gated_activation(self.w1(x), self.w3(x))

    def _gated_activation(self, gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
        if self.swiglu_limit is not None:
            gate = gate.clamp(max=self.swiglu_limit)
            linear = linear.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        elif self.activation_fn is F.silu:
            fused = _ascend_swiglu(gate, linear)
            if fused is not None:
                return fused
        return self.activation_fn(gate) * linear


def _ascend_swiglu(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor | None:
    if (
        gate.device.type != "npu"
        or torch.compiler.is_compiling()
        or gate.device != linear.device
        or gate.dtype != torch.bfloat16
        or linear.dtype != gate.dtype
        or gate.shape != linear.shape
        or not gate.is_contiguous()
        or not linear.is_contiguous()
        or not 4096 <= gate.numel() < 2**31
        or not npu_triton_ready("the fused SwiGLU")
    ):
        return None
    try:
        from ..kernels.npu.swiglu import fused_swiglu
    except ImportError:
        return None
    return fused_swiglu(gate, linear)


@beta_feature
class UngatedFeedForward(_DenseFeedForward):
    """
    Dense feed-forward without a gate branch: ``w2(activation(w1(x)))``.

    With :attr:`ActivationFunction.relu2` this is the ReLU² MLP. The module has two
    projections instead of three, so it needs a wider ``hidden_size`` than a SwiGLU MLP
    with the same parameter count.

    :param swiglu_limit: Rejected. Clamping only applies to the SwiGLU gate and linear
        branch.
    :param film: Optional modulation of the hidden activation, conditioned on the input
        embeddings of the current and preceding positions.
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
        film: FiLMConfig | None = None,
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
            film=film,
        )

    def hidden_activation(
        self, x: torch.Tensor, *, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        del input_ids
        return self.activation_fn(npu_bf16_linear(self.w1, x))


@dataclass
class _STEMLookup:
    """Rows staged on the compute device and the indices that expand them."""

    rows: torch.Tensor
    inverse: torch.Tensor | None
    event: Any
    shape: torch.Size


class STEMTable(nn.Module):
    """Per-layer token table for :class:`STEMFeedForward`.

    The table holds one ``hidden_size`` row per vocabulary token. With ``offload`` the
    parameter stays in CPU memory, and :meth:`prepare` copies only the distinct rows a
    batch needs to the compute device. The copy uses a separate stream so it can run
    while the gate projection of the same layer is computed.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        offload: bool = False,
        dedup: bool = True,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.offload = offload
        self.dedup = dedup
        # An offloaded table is allocated in CPU memory even when the rest of the model
        # initializes on the meta device or directly on an accelerator.
        device = "cpu" if offload else init_device
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size, dtype=dtype, device=device))
        # Match `nn.Embedding`: leave a usable table when the module is constructed
        # directly. Transformer.init_weights re-initializes it with its own generator.
        nn.init.normal_(self.weight, std=1.0)
        self._staging: torch.Tensor | None = None
        self._copy_stream: Any | None = None

    def _apply(self, fn, recurse: bool = True):
        if self.offload:
            # Keep the table where it is. `to_empty`, `.to(device)`, and dtype casts must
            # not move an offloaded table onto the accelerator.
            return self
        return super()._apply(fn, recurse)

    def _gather(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.dedup:
            return F.embedding(input_ids, self.weight)
        unique_ids, inverse = torch.unique(input_ids.reshape(-1), return_inverse=True)
        rows = F.embedding(unique_ids, self.weight)
        return rows.index_select(0, inverse).view(*input_ids.shape, self.hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.offload:
            return self._gather(input_ids)
        return self.resolve(self.prepare(input_ids))

    @torch.compiler.disable
    def prepare(self, input_ids: torch.Tensor):
        """Stage the rows for ``input_ids`` on the compute device.

        Returns a handle for :meth:`resolve`, or the gathered tensor directly when the
        input is not on a device that can overlap the copy, and there is nothing to gain.
        """
        if torch.is_grad_enabled():
            raise RuntimeError(
                "The STEM offload path does not support gradients; disable offload to train"
            )
        accelerator = resolve(input_ids.device)
        if not accelerator.supports_streams or self.weight.device.type != "cpu":
            return self._gather(input_ids)

        if self.dedup:
            unique_ids, inverse = torch.unique(input_ids.reshape(-1), return_inverse=True)
        else:
            unique_ids, inverse = input_ids.reshape(-1), None
        count = unique_ids.numel()

        # The CPU table can only be indexed by CPU indices.
        rows_cpu = self.weight.detach().index_select(0, unique_ids.to("cpu"))
        staging = self._staging_buffer(count, rows_cpu.dtype)
        staging.copy_(rows_cpu)

        rows = torch.empty((count, self.hidden_size), dtype=rows_cpu.dtype, device=input_ids.device)
        event = accelerator.create_event()
        stream = self._stream(accelerator, input_ids.device)
        with accelerator.stream_context(stream):
            rows.record_stream(stream)
            rows.copy_(staging, non_blocking=True)
            event.record()
        return _STEMLookup(rows=rows, inverse=inverse, event=event, shape=input_ids.shape)

    @torch.compiler.disable
    def resolve(self, handle) -> torch.Tensor:
        """Wait for a staged lookup and expand it to the shape of the input IDs."""
        if isinstance(handle, torch.Tensor):
            return handle
        device = handle.rows.device
        resolve(device).current_stream(device).wait_event(handle.event)
        rows = handle.rows
        if handle.inverse is not None:
            rows = rows.index_select(0, handle.inverse)
        return rows.view(*handle.shape, self.hidden_size)

    def _staging_buffer(self, count: int, dtype: torch.dtype) -> torch.Tensor:
        buffer = self._staging
        if buffer is None or buffer.shape[0] < count or buffer.dtype != dtype:
            buffer = torch.empty((count, self.hidden_size), dtype=dtype, pin_memory=True)
            self._staging = buffer
        return buffer[:count]

    def _stream(self, accelerator, device: torch.device):
        if self._copy_stream is None:
            self._copy_stream = accelerator.create_stream(device)
        return self._copy_stream


@beta_feature
class STEMFeedForward(_DenseFeedForward):
    """Dense feed-forward that replaces the up-projection with a token table.

    For token ``t`` at layer ``l`` this computes
    ``w2(silu(w1(x)) * U_l[t])``. The table row plays the role of the ``w3`` projection
    output, so the module has two matrix projections instead of three and one table with
    a row per vocabulary token.

    :param vocab_size: The vocabulary size, one table row per token.
    :param offload: Keep the table in CPU memory and copy the rows a batch needs to the
        compute device. This path is inference-only.
    :param dedup: Look up each distinct token in the batch once.
    """

    gated = False
    """STEM stores its multiplicative branch in a token table, not a ``w3`` projection."""

    def __init__(
        self,
        *,
        d_model: int,
        hidden_size: int,
        vocab_size: int,
        bias: bool = True,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
        activation: ActivationFunction = ActivationFunction.silu,
        offload: bool = False,
        dedup: bool = True,
    ):
        if activation != ActivationFunction.silu:
            raise OLMoConfigurationError("STEM feed-forward only supports 'silu' activation")
        super().__init__(
            d_model=d_model,
            hidden_size=hidden_size,
            bias=bias,
            dtype=dtype,
            init_device=init_device,
            activation=activation,
        )
        self.vocab_size = vocab_size
        self.offload = offload
        self.dedup = dedup
        self.table = STEMTable(
            vocab_size,
            hidden_size,
            offload=offload,
            dedup=dedup,
            dtype=dtype,
            init_device=init_device,
        )

    def hidden_activation(
        self, x: torch.Tensor, *, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        if input_ids is None:
            raise ValueError("STEM feed-forward requires input_ids")
        gate = self.w1(x)
        latent = self.table(input_ids)
        return self.activation_fn(gate) * latent.to(gate.dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        token_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del token_embeddings  # The table is already conditioned on the token.
        if input_ids is None:
            raise ValueError("STEM feed-forward requires input_ids")
        if not self.offload:
            return self.w2(self.hidden_activation(x, input_ids=input_ids))
        # Stage the lookup before the gate projection so the copy overlaps `w1`.
        handle = self.table.prepare(input_ids)
        gate = self.activation_fn(self.w1(x))
        latent = self.table.resolve(handle)
        return self.w2(gate * latent.to(gate.dtype))

    def num_flops_per_token(self, seq_len: int) -> int:
        del seq_len
        # A lookup is memory traffic, not matmul FLOPs, so only the projections count.
        return 6 * (
            sum(p.numel() for p in self.w1.parameters())
            + sum(p.numel() for p in self.w2.parameters())
        )
