"""Fused cross entropy over patch targets that share one distribution per position.

Patch pretraining makes one model position predict ``K = patch_size`` consecutive raw
tokens from a single vocabulary distribution. The loss is therefore a sum of ``K`` cross
entropies that share one row log-normalizer, and its gradient scatters ``K`` target counts
back into the same logits row. The native autograd graph decomposes that into a gather,
a softmax backward, and a scatter over the full ``(tokens, vocab)`` tensor; measured on
an Ascend 910B3 this glue dominated a 50M patch step (thousands of tiny ``dvm_aix_aiv``,
``ScatterElementsV2``, ``BroadcastTo`` and ``ReduceSum`` calls) rather than the attention
or projection matmuls.

These kernels mirror :mod:`lobotomy.modeling.kernels.npu.cross_entropy` but take a
``(rows, K)`` target tensor instead of one label per row:

* Forward computes the per-row log-normalizer and the per-row patch cross entropy
  ``sum_k valid_k * (log_z - x[target_k])`` in one streaming pass over the row width. The
  z-loss is composed by the caller from the returned log-normalizer and target count, so
  the multiplier and reduction stay out of the kernel.
* Backward recomputes ``p = exp(x - log_z)`` and writes
  ``d logits = p * (grad_ce * K_valid + grad_log_z) - grad_ce * count_v`` where ``count_v``
  is how many valid targets equal column ``v``. That is the exact gradient of the forward
  for gradients arriving at either output (``grad_ce`` is per row, ``grad_log_z`` per row).

Duplicate targets are handled by the per-target subtraction loop, so a column predicted
``m`` times loses ``m * grad_ce``. Each program streams the row width in column chunks,
keeping working tiles small for the unified buffer. Only first-order gradients and the
data needed to recompute ``p`` are retained.

Both directions are registered as custom ops with an opaque backward so ``torch.compile``
can trace around them.
"""

import torch
import triton
import triton.language as tl

__all__ = ["patch_cross_entropy_sums"]

# Rows per program and columns per streaming step. Mirrors the fused token cross entropy.
_ROWS_PER_PROGRAM = 4
_COLS_PER_STEP = 1024
# A full bf16 logits tensor can exceed the signed int32 indexing range.
_MAX_INT32_ELEMENTS = 1 << 31


@triton.jit
def _patch_cross_entropy_forward(
    X,
    TARGETS,
    CE,
    LOGZ,
    ROWS,
    K: tl.constexpr,
    V: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    offset = row.to(tl.int64) * V if WIDE_OFFSETS else row * V
    target_offset = row.to(tl.int64) * K
    in_range = row < ROWS

    # Online log-sum-exp over the vocabulary: rescale when the running max moves.
    m = tl.full([BT], -float("inf"), tl.float32)
    s = tl.zeros([BT], tl.float32)
    for start in range(0, V, BV):
        cols = start + tl.arange(0, BV)
        mask = in_range[:, None] & (cols[None, :] < V)
        x = tl.load(X + offset[:, None] + cols[None, :], mask=mask, other=-float("inf"))
        x = x.to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, 1))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new[:, None]), 1)
        m = m_new

    log_z = m + tl.log(s)
    total = tl.zeros([BT], tl.float32)
    for k in range(K):
        target = tl.load(TARGETS + target_offset + k, mask=in_range, other=IGNORE_INDEX)
        valid = in_range & (target != IGNORE_INDEX) & (target >= 0) & (target < V)
        target_col = tl.where(valid, target, 0)
        t = tl.load(X + offset + target_col, mask=valid, other=0.0).to(tl.float32)
        total += tl.where(valid, log_z - t, 0.0)

    tl.store(CE + row, total, mask=in_range)
    tl.store(LOGZ + row, log_z, mask=in_range)


@triton.jit
def _patch_cross_entropy_backward(
    X,
    TARGETS,
    LOGZ,
    GRAD_CE,
    GRAD_LOGZ,
    DX,
    ROWS,
    K: tl.constexpr,
    V: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    offset = row.to(tl.int64) * V if WIDE_OFFSETS else row * V
    target_offset = row.to(tl.int64) * K
    in_range = row < ROWS
    log_z = tl.load(LOGZ + row, mask=in_range, other=0.0)
    grad_ce = tl.load(GRAD_CE + row, mask=in_range, other=0.0)
    grad_log_z = tl.load(GRAD_LOGZ + row, mask=in_range, other=0.0)

    # Count valid targets per row for the softmax term's scale.
    n_valid = tl.zeros([BT], tl.float32)
    for k in range(K):
        target = tl.load(TARGETS + target_offset + k, mask=in_range, other=IGNORE_INDEX)
        valid = in_range & (target != IGNORE_INDEX) & (target >= 0) & (target < V)
        n_valid += tl.where(valid, 1.0, 0.0)
    scale = grad_ce * n_valid + grad_log_z

    # d/dx[i,j] = p_ij * (grad_ce_i * K_valid_i + grad_logz_i) - grad_ce_i * count_j.
    # As in the token kernel, the per-chunk target comparison stays in int32: an int64
    # comparison is scalar-emulated on Ascend's vector units and measured far slower.
    for start in range(0, V, BV):
        cols = start + tl.arange(0, BV)
        mask = in_range[:, None] & (cols[None, :] < V)
        x = tl.load(X + offset[:, None] + cols[None, :], mask=mask, other=0.0)
        d = tl.exp(x.to(tl.float32) - log_z[:, None]) * scale[:, None]
        for k in range(K):
            target = tl.load(TARGETS + target_offset + k, mask=in_range, other=IGNORE_INDEX)
            valid = in_range & (target != IGNORE_INDEX) & (target >= 0) & (target < V)
            target32 = target.to(tl.int32)
            hit = valid[:, None] & (cols[None, :] == target32[:, None])
            d = tl.where(hit, d - grad_ce[:, None], d)
        tl.store(DX + offset[:, None] + cols[None, :], d.to(DX.dtype.element_ty), mask=mask)


def _patch_cross_entropy_forward_impl(logits, targets, ignore_index):
    rows, vocab = logits.shape
    k = targets.shape[1]
    # Ascend lacks an asynchronous device assertion. Check targets and read back one flag
    # so the data-dependent check stays inside the custom op for torch.compile to trace.
    invalid = (targets != ignore_index) & ((targets < 0) | (targets >= vocab))
    if invalid.any().item():
        raise IndexError(f"Target is out of bounds for vocabulary size {vocab}")
    ce = torch.empty(rows, device=logits.device, dtype=torch.float32)
    log_z = torch.empty(rows, device=logits.device, dtype=torch.float32)
    blocks = triton.cdiv(rows, _ROWS_PER_PROGRAM)
    _patch_cross_entropy_forward[(blocks,)](
        logits,
        targets,
        ce,
        log_z,
        rows,
        k,
        vocab,
        ignore_index,
        logits.numel() > _MAX_INT32_ELEMENTS,
        _ROWS_PER_PROGRAM,
        _COLS_PER_STEP,
    )
    return ce, log_z


def _patch_cross_entropy_backward_impl(logits, targets, log_z, grad_ce, grad_log_z, ignore_index):
    rows, _ = logits.shape
    dx = torch.empty_like(logits)
    blocks = triton.cdiv(rows, _ROWS_PER_PROGRAM)
    _patch_cross_entropy_backward[(blocks,)](
        logits,
        targets,
        log_z,
        grad_ce,
        grad_log_z,
        dx,
        rows,
        targets.shape[1],
        logits.shape[1],
        ignore_index,
        logits.numel() > _MAX_INT32_ELEMENTS,
        _ROWS_PER_PROGRAM,
        _COLS_PER_STEP,
    )
    return dx


@torch.library.custom_op("lobotomy::patch_cross_entropy_sums", mutates_args=())
def _patch_cross_entropy_sums_op(
    logits: torch.Tensor, targets: torch.Tensor, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return _patch_cross_entropy_forward_impl(logits, targets, ignore_index)


@_patch_cross_entropy_sums_op.register_fake
def _(logits, targets, ignore_index):
    rows = logits.shape[0]
    return (
        torch.zeros(rows, device=logits.device, dtype=torch.float32),
        torch.zeros(rows, device=logits.device, dtype=torch.float32),
    )


@torch.library.custom_op("lobotomy::patch_cross_entropy_sums_backward", mutates_args=())
def _patch_cross_entropy_sums_backward_op(
    logits: torch.Tensor,
    targets: torch.Tensor,
    log_z: torch.Tensor,
    grad_ce: torch.Tensor,
    grad_log_z: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    return _patch_cross_entropy_backward_impl(
        logits, targets, log_z, grad_ce, grad_log_z, ignore_index
    )


@_patch_cross_entropy_sums_backward_op.register_fake
def _(logits, targets, log_z, grad_ce, grad_log_z, ignore_index):
    return torch.empty_like(logits)


def _setup_context(ctx, inputs, output):
    logits, targets, ignore_index = inputs
    _, log_z = output
    ctx.save_for_backward(logits, targets, log_z)
    ctx.ignore_index = ignore_index


def _backward(ctx, grad_ce, grad_log_z):
    logits, targets, log_z = ctx.saved_tensors
    if grad_ce is None:
        grad_ce = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
    else:
        grad_ce = grad_ce.to(torch.float32).contiguous()
    grad_log_z = torch.zeros_like(log_z) if grad_log_z is None else grad_log_z.contiguous()
    dx = _patch_cross_entropy_sums_backward_op(
        logits, targets, log_z, grad_ce, grad_log_z, ctx.ignore_index
    )
    return dx, None, None


torch.library.register_autograd(
    "lobotomy::patch_cross_entropy_sums", _backward, setup_context=_setup_context
)


def patch_cross_entropy_sums(
    logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row patch cross entropy plus the row log-normalizer.

    :param logits: Unnormalized logits of shape ``(rows, vocab)``, contiguous, in FP32.
    :param targets: Integer patch targets of shape ``(rows, K)``; each row's ``K`` targets
        share the row's distribution. ``ignore_index`` marks padding.
    :returns: Per-row cross entropy (summed over that row's valid targets) and the per-row
        log-normalizer, both FP32. The caller composes the z-loss from the log-normalizer.
    """
    if targets.ndim != 2 or targets.shape[0] != logits.shape[0]:
        raise ValueError("Expected patch targets of shape (rows, K)")
    if targets.shape[1] == 0:
        raise ValueError("Patch cross entropy requires at least one target per row")
    if targets.dtype not in (torch.int32, torch.int64):
        raise ValueError("Patch targets must have integer dtype")
    return _patch_cross_entropy_sums_op(logits, targets.contiguous(), ignore_index)
