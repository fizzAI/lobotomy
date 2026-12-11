import logging
from typing import Literal

import torch
from torch import nn

from lobotomy.runtime.accelerator import resolve
from lobotomy.runtime.distributed import get_local_tensor

from .functional import cross_entropy_loss

log = logging.getLogger(__name__)


class _CELossFnWrapper(nn.Module):
    def __init__(
        self,
        ignore_index: int = -100,
        reduction: Literal["mean", "sum", "none"] = "mean",
        z_loss_multiplier: float | None = None,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.reduction: Literal["mean", "sum", "none"] = reduction
        self.z_loss_multiplier = z_loss_multiplier
        self.base_loss_fn = cross_entropy_loss

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if logits.shape[:-1] != labels.shape:
            raise RuntimeError(
                f"expected labels to have shape {logits.shape[:-1]}, but found "
                f"{tuple(labels.shape)} instead"
            )

        # logits_for_loss has shape (B * S, V); labels_for_loss is (B, S) flattened to (B * S,).
        logits_for_loss = logits.view(-1, logits.shape[-1])
        labels_for_loss = labels.view(-1)

        ce_loss, z_loss = self.base_loss_fn(
            logits_for_loss,
            labels_for_loss,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            compute_z_loss=self.z_loss_multiplier is not None,
            z_loss_multiplier=self.z_loss_multiplier or 1e-4,
        )

        if self.reduction == "none":
            ce_loss = ce_loss.view(labels.shape)
            if z_loss is not None:
                z_loss = z_loss.view(labels.shape)

        return ce_loss, z_loss


class CrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss.
    """

    def __init__(
        self,
        *,
        ignore_index: int = -100,
        reduction: Literal["mean", "sum", "none"] = "mean",
        z_loss_multiplier: float | None = None,
        compile_loss: bool = False,
    ):
        super().__init__()

        self.loss_fn = _CELossFnWrapper(
            ignore_index=ignore_index,
            reduction=reduction,
            z_loss_multiplier=z_loss_multiplier,
        )

        self._compile_enabled = False
        if compile_loss:
            accelerator = resolve()
            if accelerator.supports_compile:
                accelerator.configure_compile()
                log.info("Compiling loss function...")
                self.compile()
                self._compile_enabled = True
            else:
                log.warning(
                    "Skipping loss compilation: %s is not worth compiling",
                    accelerator.device_type,
                )

    @property
    def compile_enabled(self) -> bool:
        return self._compile_enabled

    @property
    def z_loss_enabled(self) -> bool:
        return self.loss_fn.z_loss_multiplier is not None

    @property
    def reduction(self) -> Literal["sum", "mean", "none"]:
        return self.loss_fn.reduction

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        div_factor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Compute the CE loss and optionally Z-loss.

        :param logits: The logits of shape ``(B, S, V)``.
        :param labels: The target labels of shape ``(B, S)``.
        """
        ce_loss, z_loss = self.loss_fn(get_local_tensor(logits), get_local_tensor(labels))

        if div_factor is not None:
            ce_loss = ce_loss / div_factor
            if z_loss is not None:
                z_loss = z_loss / div_factor

        return ce_loss, z_loss
