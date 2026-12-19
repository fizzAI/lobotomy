import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from lobotomy.config import StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.runtime.accelerator import resolve
from lobotomy.runtime.distributed import get_local_tensor
from lobotomy.runtime.dtypes import DType

from .config import ModuleConfig
from .functional import (
    cross_entropy_loss,
    fused_cross_entropy_supported,
    fused_linear_cross_entropy_loss,
)
from .functional.patch_loss import fused_linear_patch_cross_entropy_loss
from .layer_norm import LayerNormConfig

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "LMHead",
    "LMHeadConfig",
    "LMHeadType",
    "LMLossImplementation",
    "LMOutputWithLoss",
]


log = logging.getLogger(__name__)

# FIXME: Why did we do it like this? Should be configurable and/or derived
_MAX_FULL_LOGITS_BYTES = 6 << 30


class LMHeadType(StrEnum):
    """
    An enumeration of the different LM head types.
    """

    default = "default"
    """
    ➡️ :class:`LMHead`
    """


class LMLossImplementation(StrEnum):
    """
    An enumeration of the different loss implementations.
    """

    default = "default"
    """
    Uses native PyTorch's operations.
    """

    fused_linear = "fused_linear"
    """
    A low-memory triton implementation from Liger-Kernel that fused the linear logits projection
    with the loss computation.
    """


@dataclass
class LMHeadConfig(ModuleConfig):
    """
    A configuration class for building any of the :class:`LMHead` implementations.

    See the :class:`LMHead` subclasses to learn which fields are valid for each implementation.
    """

    name: LMHeadType = LMHeadType.default
    """
    The name of the implementation.
    """
    layer_norm: LayerNormConfig | None = None
    bias: bool | None = None
    dtype: DType = DType.float32
    loss_implementation: LMLossImplementation = LMLossImplementation.default

    def num_params(self, d_model: int, vocab_size: int) -> int:
        """
        The number of parameters in the module once built.
        """
        bias = self.bias if self.bias is not None else True

        params = 0
        if self.layer_norm is not None:
            params += self.layer_norm.num_params(d_model)

        params += d_model * vocab_size
        if bias:
            params += vocab_size

        return params

    def build(self, *, d_model: int, vocab_size: int, init_device: str = "cpu") -> "LMHead":
        """
        Construct the corresponding LM head implementation.

        :param d_model: The model dimensionality.
        :param init_device: The device initialize the parameters on, e.g. "cpu", "meta".
        """
        kwargs = self.as_dict(exclude_none=True, recurse=False)
        kwargs.pop("name")
        kwargs.update(
            d_model=d_model,
            vocab_size=vocab_size,
            init_device=init_device,
            dtype=kwargs.pop("dtype").as_pt(),
        )

        try:
            if self.name == LMHeadType.default:
                return LMHead(**kwargs)
            raise NotImplementedError(self.name)
        except TypeError as e:
            raise OLMoConfigurationError(
                f"invalid options for '{self.name}' {self.__class__.__name__}, {e}"
            ) from e


class LMOutputWithLoss(NamedTuple):
    logits: torch.Tensor | None
    """The LM logits."""
    loss: torch.Tensor
    """The loss to optimize for."""
    ce_loss: torch.Tensor
    """The CE loss (for logging only)."""
    z_loss: torch.Tensor | None
    """The Z loss (for logging only)."""


class LMHead(nn.Module):
    """
    The default language modeling head implementation.
    """

    def __init__(
        self,
        *,
        d_model: int,
        vocab_size: int,
        layer_norm: LayerNormConfig | None = None,
        dtype: torch.dtype = torch.float32,
        bias: bool = True,
        init_device: str = "cpu",
        loss_implementation: LMLossImplementation = LMLossImplementation.default,
    ):
        super().__init__()
        self.norm = (
            None if layer_norm is None else layer_norm.build(d_model, init_device=init_device)
        )
        self.w_out = nn.Linear(d_model, vocab_size, bias=bias, dtype=dtype, device=init_device)
        self._d_model = d_model
        self._vocab_size = vocab_size
        self._loss_implementation = loss_implementation
        self._compiled_patch_chunk_loss: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = (
            None
        )

    def compile(self, *args, **kwargs) -> None:
        """Compile token prediction and a reusable patch-loss chunk separately."""
        self._compiled_patch_chunk_loss = torch.compile(
            self._checkpointed_patch_chunk_loss, *args, **dict(kwargs, fullgraph=True)
        )
        super().compile(*args, **kwargs)

    @property
    def d_model(self) -> int:
        return self._d_model

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def loss_implementation(self) -> LMLossImplementation:
        return self._loss_implementation

    def forward(
        self,
        x: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        ignore_index: int = -100,
        loss_reduction: Literal["mean", "sum", "none"] = "mean",
        z_loss_multiplier: float | None = None,
        loss_div_factor: torch.Tensor | float | None = None,
        return_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | LMOutputWithLoss:
        """
        Applies the language modeling (LM) head to the input hidden states.

        :param x: The input hidden states of shape ``(batch_size, seq_len, d_model)``.
        :param labels: (Optional) Target token IDs of shape ``(batch_size, seq_len)`` or patch
            targets of shape ``(batch_size, seq_len, patch_size)``. If provided, the method
            computes and returns the loss.
        :param ignore_index: Specifies a target value that is ignored and does not contribute to
            the loss.
        :param loss_reduction: Specifies the reduction to apply to the output loss: "mean", "sum",
            or "none".
        :param z_loss_multiplier: (Optional) Multiplier for the z-loss regularization term.
        :param loss_div_factor: (Optional) Divisor for the loss, can be a scalar or tensor.
        :param return_logits: If True, returns logits along with the loss when labels are provided,
            using ordinary cross-entropy instead of fused linear loss when necessary.
        :param logits_to_keep: If nonzero, restricts computation to the last N positions (if int)
            or to specific positions (if tensor).
        :param return_hidden: When ``labels`` is ``None``, return a ``(logits, hidden)`` pair
            where ``hidden`` is the post-normalization representation the output projection
            consumes.

        :returns: If ``labels`` is ``None``, returns the logits tensor of shape
            ``(batch_size, seq_len, vocab_size)``, or the logits and post-normalization hidden
            states when ``return_hidden`` is true. If ``labels`` is provided, returns an
            ``LMOutputWithLoss`` named tuple containing the loss and optionally the logits.
        """
        if return_hidden and labels is not None:
            raise ValueError("'return_hidden=True' is only valid when 'labels' is None")
        B = x.shape[0]

        h = self.norm(x) if self.norm is not None else x

        if isinstance(logits_to_keep, int):
            if logits_to_keep != 0:
                # Keep only the last logits_to_keep positions
                h = h[:, -logits_to_keep:, :]
                if labels is not None:
                    labels = labels[:, -logits_to_keep:]
        else:  # logits_to_keep is a tensor specifying positions to keep
            h = h.gather(1, logits_to_keep.unsqueeze(-1).expand(-1, -1, h.size(-1)))
            if labels is not None:
                labels = labels.gather(1, logits_to_keep)

        if labels is None:
            if return_logits is False:
                raise RuntimeError("'return_logits=False' is only valid when 'labels' is provided")
            projected_logits = self.w_out(h)
            return (projected_logits, h) if return_hidden else projected_logits

        if labels.ndim == 3:
            return self._patch_forward(
                h,
                labels,
                ignore_index=ignore_index,
                loss_reduction=loss_reduction,
                z_loss_multiplier=z_loss_multiplier,
                loss_div_factor=loss_div_factor,
                return_logits=return_logits,
            )

        # "none" is left on the full-logits path: the native cross_entropy_loss does not mask
        # z-loss at ignored tokens for "none", so a chunked per-token reduction would not be
        # bit-equivalent there. Training reduces with "sum"; eval requests logits outright.
        if (
            self.loss_implementation == LMLossImplementation.default
            and return_logits is False
            and loss_reduction in ("sum", "mean")
            and resolve(h.device).prefers_chunked_loss
        ):
            # Linear projects in the autocast dtype when enabled (except float64).
            # The fused loss keeps that dtype; the portable loss saves an fp32 upcast.
            logits_dtype = self.w_out.weight.dtype
            if logits_dtype != torch.float64 and torch.is_autocast_enabled(h.device.type):
                logits_dtype = torch.get_autocast_dtype(h.device.type)
            logit_bytes = (
                logits_dtype.itemsize
                if fused_cross_entropy_supported(logits_dtype, h.device, labels)
                else torch.float32.itemsize
            )
            full_logits_bytes = h.shape[0] * h.shape[1] * self.vocab_size * logit_bytes
            if full_logits_bytes > _MAX_FULL_LOGITS_BYTES:
                return self._chunked_loss_forward(
                    h,
                    labels,
                    ignore_index=ignore_index,
                    loss_reduction=loss_reduction,
                    z_loss_multiplier=z_loss_multiplier,
                    loss_div_factor=loss_div_factor,
                )

        logits: torch.Tensor | None
        loss: torch.Tensor
        ce_loss: torch.Tensor
        z_loss: torch.Tensor | None
        if self.loss_implementation == LMLossImplementation.default or return_logits is True:
            logits = self.w_out(h)
            assert logits is not None
            ce_loss, z_loss = cross_entropy_loss(
                get_local_tensor(logits).view(-1, self.vocab_size),
                get_local_tensor(labels).contiguous().view(-1),
                ignore_index=ignore_index,
                reduction=loss_reduction,
                compute_z_loss=z_loss_multiplier is not None,
                z_loss_multiplier=z_loss_multiplier or 1e-4,
            )
            loss = ce_loss + z_loss if z_loss is not None else ce_loss
        elif self.loss_implementation == LMLossImplementation.fused_linear:
            logits = None
            loss, z_loss = fused_linear_cross_entropy_loss(
                get_local_tensor(h).contiguous().view(-1, self.d_model),
                weight=get_local_tensor(self.w_out.weight),
                labels=get_local_tensor(labels).contiguous().view(-1),
                bias=get_local_tensor(self.w_out.bias) if self.w_out.bias is not None else None,
                ignore_index=ignore_index,
                reduction=loss_reduction,
                compute_z_loss=z_loss_multiplier is not None,
                z_loss_multiplier=z_loss_multiplier or 1e-4,
                accum_dtype=torch.float32,  # https://github.com/linkedin/Liger-Kernel/issues/512
            )
            ce_loss = loss - z_loss if z_loss is not None else loss
        else:
            raise NotImplementedError(
                f"'{self.loss_implementation}' loss implementation is not supported by "
                f"{self.__class__.__name__}"
            )

        if return_logits is False:
            logits = None
        elif return_logits is True and logits is None:
            raise RuntimeError(
                f"'return_logits=True' is not compatible '{self.loss_implementation}' loss "
                "implementation"
            )

        return LMOutputWithLoss(
            logits=logits,
            loss=self._finalize_loss(
                loss, B, loss_reduction=loss_reduction, loss_div_factor=loss_div_factor
            ),
            ce_loss=self._finalize_loss(
                ce_loss.detach(),
                B,
                loss_reduction=loss_reduction,
                loss_div_factor=loss_div_factor,
            ),
            z_loss=None
            if z_loss is None
            else self._finalize_loss(
                z_loss.detach(),
                B,
                loss_reduction=loss_reduction,
                loss_div_factor=loss_div_factor,
            ),
        )

    def _patch_chunk_loss(self, hidden, targets, *, ignore_index, z_loss_multiplier):
        logits = self.w_out(hidden).float()
        valid = targets != ignore_index
        if logits.device.type == "npu":
            # One fused pass over the row width instead of a gather, softmax backward and
            # scatter across the shared distribution (see kernels/npu/patch_loss.py).
            from lobotomy.modeling.kernels.npu.patch_loss import patch_cross_entropy_sums

            ce, log_z = patch_cross_entropy_sums(logits, targets, ignore_index)
        else:
            log_z = torch.logsumexp(logits, dim=-1)
            selected = logits.gather(-1, targets.masked_fill(~valid, 0))
            ce = ((log_z.unsqueeze(-1) - selected) * valid).sum(-1)
        z = log_z.square() * valid.sum(-1) * (z_loss_multiplier or 0.0)
        return ce, z

    def _checkpointed_patch_chunk_loss(self, hidden, targets, **kwargs):
        if torch.is_grad_enabled():
            return checkpoint(
                self._patch_chunk_loss, hidden, targets, use_reentrant=False, **kwargs
            )
        return self._patch_chunk_loss(hidden, targets, **kwargs)

    @torch.compiler.disable(recursive=False)
    def _patch_forward(
        self,
        h: torch.Tensor,
        labels: torch.Tensor,
        *,
        ignore_index: int,
        loss_reduction: str,
        z_loss_multiplier: float | None,
        loss_div_factor: torch.Tensor | float | None,
        return_logits: bool | None,
    ) -> LMOutputWithLoss:
        if labels.shape[:2] != h.shape[:2]:
            raise ValueError(
                "Patch targets must match the hidden-state batch and sequence dimensions"
            )

        if (
            self.loss_implementation == LMLossImplementation.fused_linear
            and h.is_cuda
            and torch.float64 not in (h.dtype, self.w_out.weight.dtype)
            and loss_reduction in ("sum", "mean")
            and return_logits is not True
        ):
            loss, z = fused_linear_patch_cross_entropy_loss(
                get_local_tensor(h).reshape(-1, self.d_model),
                get_local_tensor(self.w_out.weight),
                get_local_tensor(labels).reshape(-1, labels.shape[-1]),
                bias=get_local_tensor(self.w_out.bias) if self.w_out.bias is not None else None,
                ignore_index=ignore_index,
                reduction=loss_reduction,
                z_loss_multiplier=z_loss_multiplier or 0.0,
            )
            if loss_div_factor is not None:
                loss, z = loss / loss_div_factor, z / loss_div_factor
            return LMOutputWithLoss(
                logits=None,
                loss=loss,
                ce_loss=(loss - z).detach(),
                z_loss=z.detach() if z_loss_multiplier is not None else None,
            )

        chunk_loss = self._compiled_patch_chunk_loss or self._checkpointed_patch_chunk_loss
        chunk_kwargs = {"ignore_index": ignore_index, "z_loss_multiplier": z_loss_multiplier}

        hidden = h.reshape(-1, h.shape[-1])
        targets = labels.reshape(-1, labels.shape[-1])
        ce_parts, z_parts = [], []
        for start in range(0, hidden.shape[0], 128):
            args = (hidden[start : start + 128], targets[start : start + 128])
            ce, z = chunk_loss(*args, **chunk_kwargs)
            ce_parts.append(ce)
            z_parts.append(z)
        ce, z = torch.cat(ce_parts), torch.cat(z_parts)
        return self._reduce_token_losses(
            ce,
            z,
            batch_shape=h.shape[:2],
            labels=labels,
            ignore_index=ignore_index,
            loss_reduction=loss_reduction,
            z_loss_multiplier=z_loss_multiplier,
            loss_div_factor=loss_div_factor,
            logits=self.w_out(h) if return_logits else None,
        )

    def _loss_chunk_size(self) -> int:
        """Token count per loss chunk, sized to bound the materialised logits.

        Each chunk holds bf16 logits plus their fp32 upcast (about six bytes per element).
        Capping that near 768 MiB keeps the loss from materialising the full
        ``(tokens, vocab)`` tensor, which is what exhausts memory at large microbatches.
        """
        return max(128, (768 << 20) // (self.vocab_size * 6))

    def _chunked_loss_forward(
        self,
        h: torch.Tensor,
        labels: torch.Tensor,
        *,
        ignore_index: int,
        loss_reduction: str,
        z_loss_multiplier: float | None,
        loss_div_factor: torch.Tensor | float | None,
    ) -> LMOutputWithLoss:
        """The default loss computed in checkpointed token chunks, without full logits.

        Reuses the patch path's per-chunk loss (a single target per token is a patch of
        size one) and its checkpointing, so the logits live only one chunk at a time and
        are recomputed in the backward pass rather than saved. The per-token losses are
        concatenated and reduced exactly as the full-logits path reduces them.
        """
        hidden = h.reshape(-1, h.shape[-1])
        targets = labels.reshape(-1, 1)
        chunk_loss = self._compiled_patch_chunk_loss or self._checkpointed_patch_chunk_loss
        chunk_kwargs = {"ignore_index": ignore_index, "z_loss_multiplier": z_loss_multiplier}
        chunk_size = self._loss_chunk_size()
        ce_parts, z_parts = [], []
        for start in range(0, hidden.shape[0], chunk_size):
            ce, z = chunk_loss(
                hidden[start : start + chunk_size],
                targets[start : start + chunk_size],
                **chunk_kwargs,
            )
            ce_parts.append(ce)
            z_parts.append(z)
        ce, z = torch.cat(ce_parts), torch.cat(z_parts)
        return self._reduce_token_losses(
            ce,
            z,
            batch_shape=h.shape[:2],
            labels=labels,
            ignore_index=ignore_index,
            loss_reduction=loss_reduction,
            z_loss_multiplier=z_loss_multiplier,
            loss_div_factor=loss_div_factor,
            logits=None,
        )

    def _reduce_token_losses(
        self,
        ce: torch.Tensor,
        z: torch.Tensor,
        *,
        batch_shape: tuple[int, ...],
        labels: torch.Tensor,
        ignore_index: int,
        loss_reduction: str,
        z_loss_multiplier: float | None,
        loss_div_factor: torch.Tensor | float | None,
        logits: torch.Tensor | None,
    ) -> LMOutputWithLoss:
        """Reduce per-token CE and z losses and assemble the head output.

        Shared by the patch and chunked paths so the reduction, the ignore-index count
        for the mean, and the divisor are applied identically however the per-token
        losses were produced.
        """
        if loss_reduction == "sum":
            ce, z = ce.sum(), z.sum()
        elif loss_reduction == "mean":
            count = (labels != ignore_index).sum().clamp_min(1)
            ce, z = ce.sum() / count, z.sum() / count
        elif loss_reduction == "none":
            ce, z = ce.view(batch_shape), z.view(batch_shape)
        else:
            raise ValueError(f"Unknown loss reduction: {loss_reduction}")
        if loss_div_factor is not None:
            ce, z = ce / loss_div_factor, z / loss_div_factor
        return LMOutputWithLoss(
            logits=logits,
            loss=ce + z,
            ce_loss=ce.detach(),
            z_loss=z.detach() if z_loss_multiplier is not None else None,
        )

    def _finalize_loss(
        self,
        loss: torch.Tensor,
        B: int,
        *,
        loss_reduction: str,
        loss_div_factor: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        if loss_reduction == "none":
            # Reshape to `(B, S)`
            loss = loss.view(B, -1)

        if loss_div_factor is not None:
            loss = loss / loss_div_factor

        return loss

    def num_flops_per_token(self, seq_len: int) -> int:
        del seq_len
        # 6 FLOPs per parameter (2 ops * 3 for forward+backward)
        return 6 * sum(p.numel() for p in self.parameters())
