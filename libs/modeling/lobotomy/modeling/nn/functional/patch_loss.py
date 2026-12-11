"""Bounded-memory linear cross entropy for patch pretraining."""

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


class _FusedLinearPatchLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden, weight, targets, bias, ignore_index, z_multiplier, reduction, needs_grad
    ):
        import triton

        from lobotomy.modeling.kernels.cuda.patch_loss import patch_cross_entropy_kernel

        n, width = hidden.shape
        vocab = weight.shape[0]
        denominator = (
            (targets != ignore_index).sum().clamp_min(1).float()
            if reduction == "mean"
            else hidden.new_ones((), dtype=torch.float32)
        )
        losses = hidden.new_empty(n, dtype=torch.float32)
        z_losses = torch.empty_like(losses)
        dx = torch.empty_like(hidden) if needs_grad and ctx.needs_input_grad[0] else None
        dw = (
            torch.zeros_like(weight, dtype=torch.float32)
            if needs_grad and ctx.needs_input_grad[1]
            else None
        )
        db = (
            torch.zeros_like(bias, dtype=torch.float32)
            if needs_grad and bias is not None and ctx.needs_input_grad[3]
            else None
        )
        chunk_size = min(4096, triton.next_power_of_2(triton.cdiv(n, triton.cdiv(vocab, width))))
        projection_weight = None
        for start in range(0, n, chunk_size):
            x = hidden[start : start + chunk_size]
            logits = F.linear(x, weight, bias)
            patch_cross_entropy_kernel[(x.shape[0],)](
                logits,
                targets[start : start + chunk_size],
                losses[start : start + chunk_size],
                z_losses[start : start + chunk_size],
                denominator,
                vocab,
                targets.shape[1],
                ignore_index,
                z_multiplier,
                needs_grad,
                triton.next_power_of_2(vocab),
                num_warps=32 if vocab >= 32768 else 8,
            )
            if needs_grad:
                with torch.autocast("cuda", enabled=False):
                    if dx is not None:
                        if projection_weight is None:
                            projection_weight = weight.to(logits.dtype)
                        dx[start : start + chunk_size] = logits @ projection_weight
                    if dw is not None:
                        dw.add_(logits.T @ x.to(logits.dtype))
                    if db is not None:
                        db.add_(logits.sum(0, dtype=torch.float32))
            del logits
        ctx.save_for_backward(dx, dw, db)
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        z = z_losses.sum()
        ctx.mark_non_differentiable(z)
        return losses.sum(), z

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss, _grad_z):
        dx, dw, db = ctx.saved_tensors
        return (
            dx * grad_loss if dx is not None else None,
            (dw * grad_loss).to(ctx.weight_dtype) if dw is not None else None,
            None,
            (db * grad_loss).to(ctx.bias_dtype) if db is not None else None,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def fused_linear_patch_cross_entropy_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    reduction: str = "mean",
    z_loss_multiplier: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute reduced patch CE plus z-loss, returning detached z-loss separately.

    Each row of ``hidden`` predicts all targets in the corresponding ``(N, K)`` row.
    Mean reduction divides by the number of non-ignored targets. CUDA and Triton are
    required. Only first-order gradients and scalar reductions are supported. Linear
    gradients are computed during forward, with FP32 weight/bias accumulation, so
    backward retains neither projected logits nor a projection recomputation graph.
    """
    if reduction not in ("sum", "mean"):
        raise ValueError("Fused patch loss requires sum or mean reduction")
    if hidden.ndim != 2 or targets.ndim != 2 or targets.shape[0] != hidden.shape[0]:
        raise ValueError("Expected hidden (N, D) and patch targets (N, K)")
    if hidden.shape[0] == 0 or targets.shape[1] == 0:
        raise ValueError("Fused patch loss requires nonempty inputs and patches")
    if not hidden.is_cuda:
        raise ValueError("Fused patch loss requires CUDA")
    if targets.dtype not in (torch.int32, torch.int64):
        raise ValueError("Patch targets must have integer dtype")
    if torch.float64 in (hidden.dtype, weight.dtype):
        raise ValueError("Fused patch loss does not support float64")
    # The asynchronous form avoids a device synchronization on every batch; torch has no public
    # equivalent for it.
    torch._assert_async(  # noqa: SLF001
        ((targets == ignore_index) | ((targets >= 0) & (targets < weight.shape[0]))).all(),
        "Patch target outside vocabulary",
    )
    needs_grad = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in (hidden, weight, bias)
    )
    return _FusedLinearPatchLoss.apply(
        hidden,
        weight,
        targets.contiguous(),
        bias,
        ignore_index,
        z_loss_multiplier,
        reduction,
        needs_grad,
    )
