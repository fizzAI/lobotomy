"""Fused cross entropy and logit gradients for shared-distribution patch targets."""

import triton
import triton.language as tl


@triton.jit
def patch_cross_entropy_kernel(
    logits,
    targets,
    losses,
    z_losses,
    denominator,
    V: tl.constexpr,
    K: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    Z_MULTIPLIER: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Replace each projected row with its gradient after computing its patch loss."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    values = tl.load(logits + row * V + cols, cols < V, other=-float("inf")).to(tl.float32)
    maximum = tl.max(values, 0)
    exponentials = tl.exp(values - maximum)
    total = tl.sum(exponentials, 0)
    log_z = maximum + tl.log(total)
    count = tl.full((), 0, tl.int32)
    selected = tl.full((), 0, tl.float32)
    occurrences = tl.full((BLOCK,), 0, tl.int32)
    for index in range(K):
        target = tl.load(targets + row * K + index)
        # The caller checks every target against the vocabulary before launching, so the
        # bounds are folded into the mask here instead of asserting inside the target loop.
        valid = (target != IGNORE_INDEX) & (target >= 0) & (target < V)
        value = tl.load(logits + row * V + target, valid, other=0).to(tl.float32)
        selected += value
        count += valid.to(tl.int32)
        occurrences += (valid & (cols == target)).to(tl.int32)
    scale = 1.0 / tl.load(denominator)
    z = Z_MULTIPLIER * count * log_z * log_z
    tl.store(losses + row, (count * log_z - selected + z) * scale)
    tl.store(z_losses + row, z * scale)
    if WRITE_GRAD:
        gradient = (
            count * (1.0 + 2.0 * Z_MULTIPLIER * log_z) * exponentials / total - occurrences
        ) * scale
        tl.store(logits + row * V + cols, gradient, cols < V)
