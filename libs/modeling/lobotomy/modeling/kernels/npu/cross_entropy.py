"""A fused cross-entropy over full logits for devices where the native chain wastes
passes over the big ``(tokens, vocab)`` tensor.

The native computation is :func:`F.cross_entropy` followed by an independent
``logits.logsumexp(-1)`` for the z-loss. Even after sharing one log-normalizer in pure
torch, the compiler keeps the backward as several full-tensor passes (softmax backward,
broadcast, sub, exp, mul, add). Measured on an Ascend 910B3, a ``65536 x 16384``
microbatch spent about 109 ms per forward+backward in these loss ops and their glue,
against about 13 ms for the output-projection matmuls themselves, and the pure-torch
shared formulation still spent most of it.

These kernels compute both losses from one row log-normalizer in a single streaming pass
per direction:

* Forward computes the per-token cross entropy (with ``ignore_index``) and the row
  log-normalizer. The z-loss is composed by the caller from the returned log-normalizer,
  so the multiplier and the reduction stay out of the kernel.
* Backward recomputes ``p = exp(x - log_z)`` from the saved logits in one pass and
  writes ``d logits = p * (g_ce * valid + g_log_z) - g_ce * valid`` at the target
  column, which is the exact gradient of the forward for any gradient arriving at the
  two outputs.

Each program owns a block of rows and streams the row width in column chunks, keeping
the working tiles small enough for the unified buffer on devices where that matters.
The cross-entropy sum is a deterministic per-block partial reduced on the host, the same
scheme the fused RMS norm uses. Both directions are registered as custom ops with an
opaque backward so ``torch.compile`` can trace around them.
"""

import torch
import triton
import triton.language as tl

__all__ = ["cross_entropy_sums"]

# Rows per program and columns per streaming step. The working set per loop iteration is
# a couple of (BT, BV) fp32 tiles, so these values keep it well inside the unified
# buffer of the smallest device this runs on (about 192 KB, multi-buffered).
_ROWS_PER_PROGRAM = 4
_COLS_PER_STEP = 1024
# A full bf16 logits tensor can exceed the signed int32 indexing range.
_MAX_INT32_ELEMENTS = 1 << 31


@triton.jit
def _cross_entropy_forward(
    X,
    LABELS,
    LOGZ,
    PART,
    ROWS,
    V: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    offset = row.to(tl.int64) * V if WIDE_OFFSETS else row * V
    in_range = row < ROWS
    label = tl.load(LABELS + row, mask=in_range, other=IGNORE_INDEX)
    valid = in_range & (label != IGNORE_INDEX) & (label >= 0) & (label < V)
    target = tl.where(valid, label, 0)

    # Online log-sum-exp: rescale the running sum whenever the running max moves.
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
    t = tl.load(X + offset + target, mask=valid, other=0.0).to(tl.float32)
    # Out-of-range rows produce NaN in log_z (their max stays -inf); the where keeps
    # them out of the partial sum and the log_z store masks them away.
    ce_rows = tl.where(valid, log_z - t, 0.0)
    tl.store(LOGZ + row, log_z, mask=in_range)
    tl.store(PART + tl.program_id(0), tl.sum(ce_rows))


@triton.jit
def _cross_entropy_backward(
    X,
    LABELS,
    LOGZ,
    GRAD_CE,
    GRAD_LOGZ,
    DX,
    ROWS,
    V: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    offset = row.to(tl.int64) * V if WIDE_OFFSETS else row * V
    in_range = row < ROWS
    label = tl.load(LABELS + row, mask=in_range, other=IGNORE_INDEX)
    valid = in_range & (label != IGNORE_INDEX) & (label >= 0) & (label < V)
    log_z = tl.load(LOGZ + row, mask=in_range, other=0.0)
    grad_ce = tl.load(GRAD_CE)
    grad_log_z = tl.load(GRAD_LOGZ + row, mask=in_range, other=0.0)

    # d/dx[i,j] = p_ij * (valid_i * g_ce + g_logz_i) - valid_i * g_ce at j == label_i
    k = tl.where(valid, grad_ce, 0.0) + grad_log_z
    c = tl.where(valid, grad_ce, 0.0)
    # The per-chunk comparison against the target column must not promote to an int64
    # tile: on Ascend's vector units an int64 comparison is scalar-emulated and was
    # measured at 393 ms for this shape against 5.8 ms in int32. The label is cast once
    # per row block, before the streaming loop.
    label32 = label.to(tl.int32)
    for start in range(0, V, BV):
        cols = start + tl.arange(0, BV)
        mask = in_range[:, None] & (cols[None, :] < V)
        x = tl.load(X + offset[:, None] + cols[None, :], mask=mask, other=0.0)
        d = tl.exp(x.to(tl.float32) - log_z[:, None]) * k[:, None]
        d = tl.where(cols[None, :] == label32[:, None], d - c[:, None], d)
        tl.store(DX + offset[:, None] + cols[None, :], d.to(DX.dtype.element_ty), mask=mask)


def _cross_entropy_forward_impl(logits, labels, ignore_index):
    rows, vocab = logits.shape
    # Ascend does not support an asynchronous device assertion. Check just the labels
    # and read back one flag. Keep the data-dependent check inside the custom op so
    # torch.compile can still trace the loss.
    invalid = (labels != ignore_index) & ((labels < 0) | (labels >= vocab))
    if invalid.any().item():
        raise IndexError(f"Target is out of bounds for vocabulary size {vocab}")
    log_z = torch.empty(rows, device=logits.device, dtype=torch.float32)
    blocks = triton.cdiv(rows, _ROWS_PER_PROGRAM)
    partial = torch.empty(blocks, device=logits.device, dtype=torch.float32)
    _cross_entropy_forward[(blocks,)](
        logits,
        labels,
        log_z,
        partial,
        rows,
        vocab,
        ignore_index,
        logits.numel() > _MAX_INT32_ELEMENTS,
        _ROWS_PER_PROGRAM,
        _COLS_PER_STEP,
    )
    return partial.sum(), log_z


def _cross_entropy_backward_impl(logits, labels, log_z, grad_ce, grad_log_z, ignore_index):
    rows, _ = logits.shape
    dx = torch.empty_like(logits)
    blocks = triton.cdiv(rows, _ROWS_PER_PROGRAM)
    _cross_entropy_backward[(blocks,)](
        logits,
        labels,
        log_z,
        grad_ce,
        grad_log_z,
        dx,
        rows,
        logits.shape[1],
        ignore_index,
        logits.numel() > _MAX_INT32_ELEMENTS,
        _ROWS_PER_PROGRAM,
        _COLS_PER_STEP,
    )
    return dx


@torch.library.custom_op("lobotomy::cross_entropy_sums", mutates_args=())
def _cross_entropy_sums_op(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return _cross_entropy_forward_impl(logits, labels, ignore_index)


@_cross_entropy_sums_op.register_fake
def _(logits, labels, ignore_index):
    return (
        torch.zeros((), device=logits.device, dtype=torch.float32),
        torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32),
    )


# The backward is its own opaque custom op for the same reason as the fused RMS norm's:
# AOTAutograd traces the registered autograd formula, and a plain function that launches
# a Triton kernel gets traced with fake tensors ("cannot access data pointer").
@torch.library.custom_op("lobotomy::cross_entropy_sums_backward", mutates_args=())
def _cross_entropy_sums_backward_op(
    logits: torch.Tensor,
    labels: torch.Tensor,
    log_z: torch.Tensor,
    grad_ce: torch.Tensor,
    grad_log_z: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    return _cross_entropy_backward_impl(logits, labels, log_z, grad_ce, grad_log_z, ignore_index)


@_cross_entropy_sums_backward_op.register_fake
def _(logits, labels, log_z, grad_ce, grad_log_z, ignore_index):
    return torch.empty_like(logits)


def _setup_context(ctx, inputs, output):
    logits, labels, ignore_index = inputs
    _, log_z = output
    ctx.save_for_backward(logits, labels, log_z)
    ctx.ignore_index = ignore_index


def _backward(ctx, grad_ce, grad_log_z):
    logits, labels, log_z = ctx.saved_tensors
    # Either output can go unused (the z-loss composition is the caller's choice).
    if grad_ce is None:
        grad_ce = torch.zeros((), device=logits.device, dtype=torch.float32)
    else:
        grad_ce = grad_ce.to(torch.float32)
    if grad_log_z is None:
        grad_log_z = torch.zeros_like(log_z)
    else:
        grad_log_z = grad_log_z.contiguous()
    dx = _cross_entropy_sums_backward_op(
        logits, labels, log_z, grad_ce, grad_log_z, ctx.ignore_index
    )
    return dx, None, None


torch.library.register_autograd(
    "lobotomy::cross_entropy_sums", _backward, setup_context=_setup_context
)


def cross_entropy_sums(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token cross entropy with ``ignore_index``, plus the row log-normalizer.

    :param logits: Unnormalized logits of shape ``(rows, vocab)``, contiguous, in
        ``float16``, ``bfloat16`` or ``float32``. The kernel accumulates in fp32 and
        writes the gradient in the input dtype.
    :param labels: Target class indices of shape ``(rows,)``, contiguous, ``int32`` or
        ``int64``.
    :param ignore_index: A target value whose row contributes nothing, even if the index
        is out of range. Other out-of-range labels raise ``IndexError``.

    :returns: The cross-entropy sum over non-ignored rows (fp32 scalar) and the row
        log-normalizer ``(rows,)`` in fp32. The caller reduces and composes the z-loss
        from the log-normalizer, e.g. ``log_z.square() * (labels != ignore_index)``.

    Traceable under ``torch.compile`` via the registered custom op. The gradient is the
    exact one for both outputs, so any linear combination of the sum and the
    log-normalizer backpropagates correctly.
    """
    if logits.ndim != 2:
        raise ValueError(f"expected 2D logits, got shape {tuple(logits.shape)}")
    if labels.shape != (logits.shape[0],):
        raise ValueError(f"labels must have shape ({logits.shape[0]},), got {tuple(labels.shape)}")
    if not logits.is_contiguous() or not labels.is_contiguous():
        raise ValueError("logits and labels must be contiguous")
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported logits dtype {logits.dtype}")
    if labels.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"unsupported labels dtype {labels.dtype}")
    return _cross_entropy_sums_op(logits, labels, ignore_index)
