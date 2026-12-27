"""Scalar reads and writes for four residual streams on Ascend.

Each program handles a block of tokens and all four streams. Both backward
kernels reduce the gate gradient over channels without writing a state-sized
FP32 product to device memory.
"""

import torch
import triton
import triton.language as tl

from ._dispatch import npu_op


@triton.jit
def _offsets(ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    stream = tl.arange(0, 4)
    channel = tl.arange(0, BC)
    row = token[:, None] * 4 + stream[None, :]
    state = row[:, :, None] * WIDTH + channel[None, None, :]
    branch = token[:, None] * WIDTH + channel[None, :]
    gate_mask = token[:, None] < ROWS
    state_mask = gate_mask[:, :, None] & (channel[None, None, :] < WIDTH)
    branch_mask = gate_mask & (channel[None, :] < WIDTH)
    return state, state_mask, branch, branch_mask, row, gate_mask


@triton.jit
def _read_forward(X, G, Y, ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    xs, xm, ys, ym, gs, gm = _offsets(ROWS, WIDTH, BT, BC)
    x = tl.load(X + xs, xm, 0).to(tl.float32)
    gate = tl.load(G + gs, gm, 0).to(tl.float32)
    product = (x * gate[:, :, None]).to(Y.dtype.element_ty).to(tl.float32)
    mixed = tl.sum(product, 1)
    tl.store(Y + ys, mixed, ym)


@triton.jit
def _read_backward(X, G, DY, DX, DG, ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    xs, xm, ys, ym, gs, gm = _offsets(ROWS, WIDTH, BT, BC)
    dy = tl.load(DY + ys, ym, 0).to(tl.float32)
    x = tl.load(X + xs, xm, 0).to(tl.float32)
    gate = tl.load(G + gs, gm, 0).to(tl.float32)
    product = (x * dy[:, None, :]).to(G.dtype.element_ty).to(tl.float32)
    dgate = tl.sum(product, 2)
    tl.store(DG + gs, dgate, gm)
    tl.store(DX + xs, dy[:, None, :] * gate[:, :, None], xm)


@triton.jit
def _update_forward(X, V, G, Y, ROWS, WIDTH: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    xs, xm, vs, vm, gs, gm = _offsets(ROWS, WIDTH, BT, BC)
    x = tl.load(X + xs, xm, 0).to(tl.float32)
    v = tl.load(V + vs, vm, 0).to(tl.float32)
    gate = tl.load(G + gs, gm, 0).to(tl.float32)
    # The native update rounds the product to the residual dtype before adding.
    product = (v[:, None, :] * gate[:, :, None]).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + xs, x + product, xm)


@triton.jit
def _update_backward(
    V,
    G,
    DY,
    DV,
    DG,
    ROWS,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
):
    xs, xm, vs, vm, gs, gm = _offsets(ROWS, WIDTH, BT, BC)
    dy = tl.load(DY + xs, xm, 0).to(tl.float32)
    v = tl.load(V + vs, vm, 0).to(tl.float32)
    gate = tl.load(G + gs, gm, 0).to(tl.float32)
    dgate_product = v[:, None, :] * dy
    dv_product = gate[:, :, None] * dy
    # Eager BF16 rounds each product. DVM keeps the fused multiply and
    # reduction in FP32 and only rounds the result.
    if ROUND_PRODUCTS:
        dgate_product = dgate_product.to(G.dtype.element_ty).to(tl.float32)
        dv_product = dv_product.to(G.dtype.element_ty).to(tl.float32)
    dgate = tl.sum(dgate_product, 2)
    dv = tl.sum(dv_product, 1)
    tl.store(DG + gs, dgate, gm)
    tl.store(DV + vs, dv, vm)


def _tile_sizes(width):
    channels = triton.next_power_of_2(width)
    # A tile spans four streams. Bound the FP32 tile to fit Ascend's unified buffer.
    return max(1, min(64, 8192 // (4 * channels))), channels


@triton.jit
def _identity_read_forward(
    X,
    P,
    RB,
    WB,
    RS,
    WS,
    Y,
    W,
    ROWS,
    D: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BN: tl.constexpr,
    LOW_PRECISION: tl.constexpr,
):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    s = tl.arange(0, BN)
    c = tl.arange(0, BC)
    token_mask = token[:, None] < ROWS
    stream_mask = s[None, :] < N
    gate_mask = token_mask & stream_mask
    p_read = tl.load(P + token[:, None] * (2 * N) + s[None, :], gate_mask, 0).to(tl.float32)
    p_write = tl.load(P + token[:, None] * (2 * N) + N + s[None, :], gate_mask, 0).to(tl.float32)
    read_scale = tl.load(RS).to(tl.float32)
    write_scale = tl.load(WS).to(tl.float32)
    read_base = tl.load(RB + s, s < N, 0).to(tl.float32)
    write_base = tl.load(WB + s, s < N, 0).to(tl.float32)
    read_logits = p_read * read_scale
    write_logits = p_write * write_scale
    if LOW_PRECISION:
        read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
        write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
    read_logits += read_base[None, :]
    write_logits += write_base[None, :]
    if LOW_PRECISION:
        read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
        write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
    read_gate = tl.sigmoid(read_logits).to(X.dtype.element_ty).to(tl.float32)
    write_gate = tl.sigmoid(write_logits).to(X.dtype.element_ty).to(tl.float32)
    tl.store(W + token[:, None] * N + s[None, :], write_gate * 2.0, gate_mask)
    state = (token[:, None] * N + s[None, :])[:, :, None] * D + c[None, None, :]
    state_mask = gate_mask[:, :, None] & (c[None, None, :] < D)
    x = tl.load(X + state, state_mask, 0).to(tl.float32)
    product = (x * read_gate[:, :, None]).to(X.dtype.element_ty).to(tl.float32)
    mixed = tl.sum(product, 1)
    out_mask = token[:, None] < ROWS
    out_mask = out_mask & (c[None, :] < D)
    tl.store(Y + token[:, None] * D + c[None, :], mixed, out_mask)


@triton.jit
def _identity_read_backward(
    X,
    P,
    RB,
    WB,
    RS,
    WS,
    DY,
    DW,
    DX,
    DP,
    PARTIAL,
    ROWS,
    D: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BN: tl.constexpr,
    LOW_PRECISION: tl.constexpr,
):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    s = tl.arange(0, BN)
    c = tl.arange(0, BC)
    token_mask = token[:, None] < ROWS
    stream_mask = s[None, :] < N
    gate_mask = token_mask & stream_mask
    p_read = tl.load(P + token[:, None] * (2 * N) + s[None, :], gate_mask, 0).to(tl.float32)
    p_write = tl.load(P + token[:, None] * (2 * N) + N + s[None, :], gate_mask, 0).to(tl.float32)
    read_scale = tl.load(RS).to(tl.float32)
    write_scale = tl.load(WS).to(tl.float32)
    read_base = tl.load(RB + s, s < N, 0).to(tl.float32)
    write_base = tl.load(WB + s, s < N, 0).to(tl.float32)
    read_logits = p_read * read_scale
    write_logits = p_write * write_scale
    if LOW_PRECISION:
        read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
        write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
    read_logits += read_base[None, :]
    write_logits += write_base[None, :]
    if LOW_PRECISION:
        read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
        write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
    read_gate = tl.sigmoid(read_logits).to(X.dtype.element_ty).to(tl.float32)
    write_gate = tl.sigmoid(write_logits).to(X.dtype.element_ty).to(tl.float32)

    out_mask = (token[:, None] < ROWS) & (c[None, :] < D)
    dy = tl.load(DY + token[:, None] * D + c[None, :], out_mask, 0).to(tl.float32)
    state = (token[:, None] * N + s[None, :])[:, :, None] * D + c[None, None, :]
    state_mask = gate_mask[:, :, None] & (c[None, None, :] < D)
    x = tl.load(X + state, state_mask, 0).to(tl.float32)
    dx = dy[:, None, :] * read_gate[:, :, None]
    tl.store(DX + state, dx, state_mask)
    product = dy[:, None, :] * x
    if LOW_PRECISION:
        product = product.to(X.dtype.element_ty).to(tl.float32)
    dr = tl.sum(product, 2)
    dw = tl.load(DW + token[:, None] * N + s[None, :], gate_mask, 0).to(tl.float32) * 2.0
    if LOW_PRECISION:
        dr = dr.to(X.dtype.element_ty).to(tl.float32)
        dw = dw.to(X.dtype.element_ty).to(tl.float32)
        dr_complement = (1.0 - read_gate).to(X.dtype.element_ty).to(tl.float32)
        dw_complement = (1.0 - write_gate).to(X.dtype.element_ty).to(tl.float32)
        dr = (dr * dr_complement).to(X.dtype.element_ty).to(tl.float32)
        dw = (dw * dw_complement).to(X.dtype.element_ty).to(tl.float32)
        dr = (dr * read_gate).to(X.dtype.element_ty).to(tl.float32)
        dw = (dw * write_gate).to(X.dtype.element_ty).to(tl.float32)
    else:
        dr = dr * (1.0 - read_gate)
        dw = dw * (1.0 - write_gate)
        dr = dr * read_gate
        dw = dw * write_gate
    tl.store(DP + token[:, None] * (2 * N) + s[None, :], dr * read_scale, gate_mask)
    tl.store(DP + token[:, None] * (2 * N) + N + s[None, :], dw * write_scale, gate_mask)
    tl.store(PARTIAL + token[:, None] * (2 * N + 2) + s[None, :], dr, gate_mask)
    tl.store(PARTIAL + token[:, None] * (2 * N + 2) + N + s[None, :], dw, gate_mask)
    rscale = dr * p_read
    wscale = dw * p_write
    if LOW_PRECISION:
        rscale = rscale.to(X.dtype.element_ty).to(tl.float32)
        wscale = wscale.to(X.dtype.element_ty).to(tl.float32)
    drs = tl.sum(rscale, 1)
    dws = tl.sum(wscale, 1)
    row_mask = token < ROWS
    tl.store(PARTIAL + token * (2 * N + 2) + 2 * N, drs, row_mask)
    tl.store(PARTIAL + token * (2 * N + 2) + 2 * N + 1, dws, row_mask)


def _identity_tile_sizes(width, streams):
    channels = triton.next_power_of_2(width)
    streams = max(4, triton.next_power_of_2(streams))
    return max(1, min(64, 8192 // (streams * channels))), channels


@npu_op("identity_read")
def _identity_read_op(
    residual: torch.Tensor,
    projections: torch.Tensor,
    read_base: torch.Tensor,
    write_base: torch.Tensor,
    read_scale: torch.Tensor,
    write_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = read_base.numel()
    d = residual.shape[-1] // n
    rows = residual.numel() // (n * d)
    output = residual.new_empty((*residual.shape[:-1], d))
    write = residual.new_empty((*residual.shape[:-1], n, 1))
    bt, bc = _identity_tile_sizes(d, n)
    low_precision = residual.dtype == projections.dtype == torch.bfloat16
    _identity_read_forward[(triton.cdiv(rows, bt),)](
        residual,
        projections,
        read_base,
        write_base,
        read_scale,
        write_scale,
        output,
        write,
        rows,
        d,
        n,
        bt,
        bc,
        triton.next_power_of_2(n),
        low_precision,
        enable_fp_fusion=False,
    )
    return output, write


@torch.library.register_fake(_identity_read_op)
def _(residual, projections, read_base, write_base, read_scale, write_scale):
    n = read_base.numel()
    d = residual.shape[-1] // n
    return (
        residual.new_empty((*residual.shape[:-1], d)),
        residual.new_empty((*residual.shape[:-1], n, 1)),
    )


@npu_op("identity_read_backward")
def _identity_read_backward_op(
    residual: torch.Tensor,
    projections: torch.Tensor,
    read_base: torch.Tensor,
    write_base: torch.Tensor,
    read_scale: torch.Tensor,
    write_scale: torch.Tensor,
    grad_output: torch.Tensor,
    grad_write: torch.Tensor,
    low_precision: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = read_base.numel()
    d = residual.shape[-1] // n
    rows = residual.numel() // (n * d)
    grad_residual = torch.empty_like(residual)
    grad_projections = torch.empty_like(projections)
    partial = torch.empty((rows, 2 * n + 2), dtype=torch.float32, device=residual.device)
    bt, bc = _identity_tile_sizes(d, n)
    _identity_read_backward[(triton.cdiv(rows, bt),)](
        residual,
        projections,
        read_base,
        write_base,
        read_scale,
        write_scale,
        grad_output.contiguous(),
        grad_write.contiguous(),
        grad_residual,
        grad_projections,
        partial,
        rows,
        d,
        n,
        bt,
        bc,
        triton.next_power_of_2(n),
        low_precision,
        enable_fp_fusion=False,
    )
    return grad_residual, grad_projections, partial


@torch.library.register_fake(_identity_read_backward_op)
def _(
    residual,
    projections,
    read_base,
    write_base,
    read_scale,
    write_scale,
    grad_output,
    grad_write,
    low_precision,
):
    n = read_base.numel()
    d = residual.shape[-1] // n
    rows = residual.numel() // (n * d)
    return (
        torch.empty_like(residual),
        torch.empty_like(projections),
        torch.empty((rows, 2 * n + 2), dtype=torch.float32, device=residual.device),
    )


def _identity_setup_context(ctx, inputs, output):
    residual, projections, read_base, write_base, read_scale, write_scale = inputs
    ctx.save_for_backward(residual, projections, read_base, write_base, read_scale, write_scale)
    ctx.low_precision = residual.dtype == projections.dtype == torch.bfloat16


def _identity_read_reference(x, projections, read_base, write_base, read_scale, write_scale):
    n = read_base.numel()
    read_proj, write_proj = projections.split(n, -1)
    gate = (read_proj.unflatten(-1, (n, 1)) * read_scale + read_base).sigmoid()
    write = 2 * (write_proj.unflatten(-1, (n, 1)) * write_scale + write_base).sigmoid()
    mixed = (x.unflatten(-1, (n, x.shape[-1] // n)) * gate).sum(-2)
    return mixed, write


def _identity_backward(ctx, grad_output, grad_write):
    residual, projections, read_base, write_base, read_scale, write_scale = ctx.saved_tensors
    n = read_base.numel()
    if grad_output is None:
        grad_output = residual.new_zeros((*residual.shape[:-1], residual.shape[-1] // n))
    if grad_write is None:
        grad_write = residual.new_zeros((*residual.shape[:-1], n, 1))
    if torch.is_grad_enabled():
        outputs = _identity_read_reference(
            residual, projections, read_base, write_base, read_scale, write_scale
        )
        required = (
            residual,
            projections,
            read_base,
            write_base,
            read_scale,
            write_scale,
        )
        return torch.autograd.grad(
            outputs,
            required,
            (grad_output, grad_write),
            create_graph=True,
            allow_unused=True,
        )
    grad_residual, grad_projections, partial = _identity_read_backward_op(
        residual,
        projections,
        read_base,
        write_base,
        read_scale,
        write_scale,
        grad_output,
        grad_write,
        ctx.low_precision,
    )
    reduced = partial.sum(0).to(read_base.dtype)
    return (
        grad_residual,
        grad_projections,
        reduced[:n].reshape_as(read_base),
        reduced[n : 2 * n].reshape_as(write_base),
        reduced[2 * n : 2 * n + 1].reshape_as(read_scale),
        reduced[2 * n + 1 : 2 * n + 2].reshape_as(write_scale),
    )


torch.library.register_autograd(
    _identity_read_op, _identity_backward, setup_context=_identity_setup_context
)


def identity_read(residual, projections, read_base, write_base, read_scale, write_scale):
    return _identity_read_op(residual, projections, read_base, write_base, read_scale, write_scale)


class _ScalarRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        width = x.shape[-1]
        rows = x.numel() // (4 * width)
        bt, bc = _tile_sizes(width)
        mixed = torch.empty((*x.shape[:-2], width), dtype=gate.dtype, device=x.device)
        _read_forward[(triton.cdiv(rows, bt),)](x, gate, mixed, rows, width, bt, bc)
        ctx.save_for_backward(x, gate)
        return mixed

    @staticmethod
    def backward(ctx, dy):
        x, gate = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Keep the backward differentiable when the caller builds a gradient graph.
            dy = dy.unsqueeze(-2)
            return (dy * gate).to(x.dtype), (dy * x).sum(-1, keepdim=True)
        width = x.shape[-1]
        rows = x.numel() // (4 * width)
        bt, bc = _tile_sizes(width)
        dx, dg = torch.empty_like(x), torch.empty_like(gate)
        _read_backward[(triton.cdiv(rows, bt),)](
            x, gate, dy.contiguous(), dx, dg, rows, width, bt, bc
        )
        return dx, dg


def scalar_read(x, gate):
    """Read four contiguous streams with contiguous per-token scalar gates."""
    return _ScalarRead.apply(x, gate)


def _ascendc_stream_update_ready(output: torch.Tensor, gate: torch.Tensor) -> bool:
    from . import ascendc

    if (
        output.device.type != "npu"
        or output.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or not output.is_contiguous()
        or not gate.is_contiguous()
        or not ascendc.has_ascendc_kernels()
    ):
        return False
    width = output.shape[-1]
    if width <= 0 or width > 2048 or width % 16:
        return False
    rows = output.numel() // width
    return rows >= 16 and rows % 16 == 0 and gate.numel() == rows * 4


@npu_op("stream_update_backward")
def _stream_update_backward(
    output: torch.Tensor, gate: torch.Tensor, dy: torch.Tensor, round_products: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if _ascendc_stream_update_ready(output, gate) and dy.dtype == torch.bfloat16:
        from . import ascendc

        return ascendc.ascendc_stream_update_backward(output, gate, dy.contiguous())
    width = output.shape[-1]
    rows = output.numel() // width
    bt, bc = _tile_sizes(width)
    doutput, dgate = torch.empty_like(output), torch.empty_like(gate)
    _update_backward[(triton.cdiv(rows, bt),)](
        output, gate, dy.contiguous(), doutput, dgate, rows, width, bt, bc, round_products
    )
    return doutput, dgate


@torch.library.register_fake(_stream_update_backward)
def _(output, gate, dy, round_products):
    return torch.empty_like(output), torch.empty_like(gate)


class _StreamUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, output, gate):
        ctx.save_for_backward(output, gate)
        # DVM already fuses the forward. Only backward needs a custom op to
        # avoid reading the full incoming gradient once for each reduction.
        if torch.compiler.is_compiling():
            return (x.unflatten(-1, (4, -1)) + gate * output.unsqueeze(-2)).flatten(-2)
        width = output.shape[-1]
        rows = output.numel() // width
        bt, bc = _tile_sizes(width)
        updated = torch.empty_like(x)
        _update_forward[(triton.cdiv(rows, bt),)](
            x, output, gate, updated, rows, width, bt, bc, enable_fp_fusion=False
        )
        return updated

    @staticmethod
    def backward(ctx, dy):
        output, gate = ctx.saved_tensors
        if torch.is_grad_enabled():
            dstate = dy.unflatten(-1, (4, -1)).to(gate.dtype)
            doutput = (dstate * gate).sum(-2).to(output.dtype)
            dgate = (dstate * output.unsqueeze(-2)).sum(-1, keepdim=True)
            return dy, doutput, dgate
        return dy, *_stream_update_backward(output, gate, dy, not torch.compiler.is_compiling())


def stream_update(x, output, gate):
    """Add a branch output to four contiguous streams with per-token scalar gates."""
    return _StreamUpdate.apply(x, output, gate)


# ---------------------------------------------------------------------------
# Fully fused Ascend C identity-HC read path (MIX kernel, when available).
# ---------------------------------------------------------------------------
def ascendc_identity_ready(
    residual: torch.Tensor,
    read_weight: torch.Tensor,
    write_weight: torch.Tensor,
    read_base: torch.Tensor,
    write_base: torch.Tensor,
    read_scale: torch.Tensor,
    write_scale: torch.Tensor,
) -> bool:
    """Whether the fused Ascend C identity-HC kernel supports these tensors."""
    from . import ascendc

    if residual.device.type != "npu" or not ascendc.has_ascendc_kernels():
        return False
    if torch.is_autocast_enabled("npu"):
        return False
    if residual.ndim < 2 or residual.dtype not in (torch.float32, torch.bfloat16):
        return False
    k = residual.shape[-1]
    if k <= 0 or k > 4096 or k % 256:
        return False
    rows = residual.numel() // k
    if rows < 16 or rows % 16:
        return False
    if read_weight.shape != (4, k) or write_weight.shape != (4, k):
        return False
    tensors = (
        residual,
        read_weight,
        write_weight,
        read_base,
        write_base,
        read_scale,
        write_scale,
    )
    if any(
        t.device != residual.device or t.dtype != residual.dtype or not t.is_contiguous()
        for t in tensors
    ):
        return False
    return (
        read_base.numel() == 4
        and write_base.numel() == 4
        and read_scale.numel() == 1
        and write_scale.numel() == 1
    )


@npu_op("ascendc_ihc_mix")
def _ascendc_ihc_mix_op(
    residual: torch.Tensor,
    weights: torch.Tensor,
    read_base: torch.Tensor,
    write_base: torch.Tensor,
    read_scale: torch.Tensor,
    write_scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from . import ascendc

    return ascendc.ascendc_ihc_forward(
        residual, weights, read_base, write_base, read_scale, write_scale, eps
    )


@torch.library.register_fake(_ascendc_ihc_mix_op)
def _(residual, weights, read_base, write_base, read_scale, write_scale, eps):
    k = residual.shape[-1]
    d = k // 4
    rows = residual.numel() // k
    return (
        residual.new_empty((*residual.shape[:-1], d)),
        residual.new_empty((*residual.shape[:-1], 4, 1)),
        residual.new_empty((rows, 16)),
        torch.empty((rows,), device=residual.device, dtype=torch.float32),
    )


@npu_op("ascendc_ihc_mix_backward")
def _ascendc_ihc_mix_backward_op(
    residual: torch.Tensor,
    weights: torch.Tensor,
    raw: torch.Tensor,
    inv: torch.Tensor,
    read_base: torch.Tensor,
    write_base: torch.Tensor,
    read_scale: torch.Tensor,
    write_scale: torch.Tensor,
    grad_mixed: torch.Tensor,
    grad_write: torch.Tensor,
    grad_skip: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    from . import ascendc

    return ascendc.ascendc_ihc_backward(
        residual,
        weights,
        raw,
        inv,
        read_base,
        write_base,
        read_scale,
        write_scale,
        grad_mixed,
        grad_write,
        grad_skip,
    )


@torch.library.register_fake(_ascendc_ihc_mix_backward_op)
def _(
    residual,
    weights,
    raw,
    inv,
    read_base,
    write_base,
    read_scale,
    write_scale,
    grad_mixed,
    grad_write,
    grad_skip=None,
):
    return (
        torch.empty_like(residual),
        torch.empty_like(weights),
        torch.empty_like(read_base),
        torch.empty_like(write_base),
        torch.empty_like(read_scale),
        torch.empty_like(write_scale),
    )


def _ihc_setup_context(ctx, inputs, output):
    residual, weights, read_base, write_base, read_scale, write_scale, eps = inputs
    _, _, raw, inv = output
    ctx.save_for_backward(
        residual, weights, raw, inv, read_base, write_base, read_scale, write_scale
    )
    ctx.eps = eps


def _ihc_reference(residual, weights, read_base, write_base, read_scale, write_scale, eps):
    import torch.nn.functional as F

    n = read_base.numel()
    width = residual.shape[-1]
    d = width // n
    normalized = F.rms_norm(residual.float(), (width,), eps=eps).to(weights.dtype)
    projections = F.linear(normalized, weights)
    read_proj, write_proj = projections.split(n, dim=-1)
    gate = (read_proj.unflatten(-1, (n, 1)) * read_scale + read_base).sigmoid()
    write = 2 * (write_proj.unflatten(-1, (n, 1)) * write_scale + write_base).sigmoid()
    mixed = (residual.unflatten(-1, (n, d)) * gate).sum(-2)
    return mixed, write


def _ihc_backward(ctx, grad_mixed, grad_write, grad_raw, grad_inv):
    del grad_raw, grad_inv
    residual, weights, raw, inv, read_base, write_base, read_scale, write_scale = ctx.saved_tensors
    n = read_base.numel()
    d = residual.shape[-1] // n
    if grad_mixed is None:
        grad_mixed = residual.new_zeros((*residual.shape[:-1], d))
    if grad_write is None:
        grad_write = residual.new_zeros((*residual.shape[:-1], n, 1))
    if torch.is_grad_enabled():
        outputs = _ihc_reference(
            residual, weights, read_base, write_base, read_scale, write_scale, ctx.eps
        )
        grads = torch.autograd.grad(
            outputs,
            (residual, weights, read_base, write_base, read_scale, write_scale),
            (grad_mixed, grad_write),
            create_graph=True,
            allow_unused=True,
        )
        return (*grads, None)
    grads = _ascendc_ihc_mix_backward_op(
        residual,
        weights,
        raw,
        inv,
        read_base,
        write_base,
        read_scale,
        write_scale,
        grad_mixed.contiguous(),
        grad_write.contiguous(),
    )
    return (*grads, None)


torch.library.register_autograd(
    _ascendc_ihc_mix_op, _ihc_backward, setup_context=_ihc_setup_context
)


class _AscendIhcMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual,
        weights,
        read_base,
        write_base,
        read_scale,
        write_scale,
        eps,
        passthrough=False,
    ):
        mixed, write, raw, inv = _ascendc_ihc_mix_op(
            residual,
            weights,
            read_base,
            write_base,
            read_scale,
            write_scale,
            eps,
        )
        ctx.save_for_backward(
            residual, weights, raw, inv, read_base, write_base, read_scale, write_scale
        )
        ctx.eps = eps
        ctx.passthrough = passthrough
        if passthrough:
            # Zero-copy alias so HyperConnection.update routes its residual
            # gradient back into this backward and folds the add into ihc_backward.
            return mixed, write, residual.view(residual.shape)
        return mixed, write

    @staticmethod
    def backward(ctx, *grad_outputs):
        grad_mixed, grad_write = grad_outputs[0], grad_outputs[1]
        grad_skip = grad_outputs[2] if ctx.passthrough else None
        residual, weights, raw, inv, read_base, write_base, read_scale, write_scale = (
            ctx.saved_tensors
        )
        n = read_base.numel()
        d = residual.shape[-1] // n
        if grad_mixed is None:
            grad_mixed = residual.new_zeros((*residual.shape[:-1], d))
        if grad_write is None:
            grad_write = residual.new_zeros((*residual.shape[:-1], n, 1))
        if torch.is_grad_enabled():
            with torch.enable_grad():
                outputs = _ihc_reference(
                    residual, weights, read_base, write_base, read_scale, write_scale, ctx.eps
                )
                grads = torch.autograd.grad(
                    outputs,
                    (residual, weights, read_base, write_base, read_scale, write_scale),
                    (grad_mixed, grad_write),
                    create_graph=True,
                    allow_unused=True,
                )
            grad_residual = grads[0]
            if grad_skip is not None:
                grad_residual = grad_skip if grad_residual is None else grad_residual + grad_skip
            return (grad_residual, *grads[1:], None, None)
        grads = _ascendc_ihc_mix_backward_op(
            residual,
            weights,
            raw,
            inv,
            read_base,
            write_base,
            read_scale,
            write_scale,
            grad_mixed.contiguous(),
            grad_write.contiguous(),
            grad_skip.contiguous() if grad_skip is not None else None,
        )
        return (*grads, None, None)


def identity_mix_ascend(
    residual,
    weights,
    read_base,
    write_base,
    read_scale,
    write_scale,
    eps,
    *,
    passthrough=False,
):
    """Fused Ascend C identity-HC read.

    Returns ``(mixed, write)``, or ``(mixed, write, passthrough)`` when
    ``passthrough=True`` so ``HyperConnection.update`` can fold its residual
    gradient directly into ``ihc_backward``.
    """
    return _AscendIhcMix.apply(
        residual,
        weights,
        read_base,
        write_base,
        read_scale,
        write_scale,
        eps,
        passthrough,
    )
