import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def _higher_order_backward(function, inputs, grad_outputs):
    with torch.enable_grad():
        outputs = function(*inputs)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        grad_outputs = grad_outputs if isinstance(grad_outputs, tuple) else (grad_outputs,)
        # An output with no incoming gradient contributes nothing to the derivative of
        # the replayed forward, so it is left out rather than treated as an error.
        active = [
            (output, grad)
            for output, grad in zip(outputs, grad_outputs, strict=False)
            if output.requires_grad and grad is not None
        ]
        required = [tensor for tensor in inputs if tensor.requires_grad]
        grads = iter(
            torch.autograd.grad(
                tuple(output for output, _ in active),
                required,
                tuple(grad for _, grad in active),
                create_graph=True,
                allow_unused=True,
            )
        )
    return tuple(next(grads) if tensor.requires_grad else None for tensor in inputs)


@triton.jit
def _read(X, G, Y, D: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for s in range(N):
        x = tl.load(X + row * N * D + s * D + d, d < D, 0).to(tl.float32)
        g = tl.load(G + row * N + s).to(tl.float32)
        product = (x * g).to(X.dtype.element_ty).to(tl.float32)
        acc += product
    tl.store(Y + row * D + d, acc, d < D)


@triton.jit
def _read_backward(X, G, DY, DX, DG, D: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    s = tl.program_id(1)
    d = tl.arange(0, B)
    x = tl.load(X + row * N * D + s * D + d, d < D, 0).to(tl.float32)
    g = tl.load(G + row * N + s).to(tl.float32)
    dy = tl.load(DY + row * D + d, d < D, 0).to(tl.float32)
    tl.store(DX + row * N * D + s * D + d, dy * g, d < D)
    product = (x * dy).to(X.dtype.element_ty).to(tl.float32)
    tl.store(DG + row * N + s, tl.sum(product, 0))


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        n, d = x.shape[-2:]
        y = torch.empty((*x.shape[:-2], d), device=x.device, dtype=x.dtype)
        _read[(y.numel() // d,)](x, gate, y, d, n, triton.next_power_of_2(d))
        ctx.save_for_backward(x, gate)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, gate = ctx.saved_tensors
        if torch.is_grad_enabled():
            return _higher_order_backward(lambda x, gate: (x * gate).sum(-2), (x, gate), dy)
        n, d = x.shape[-2:]
        dy = dy.contiguous()
        dx, dg = torch.empty_like(x), torch.empty_like(gate)
        _read_backward[(dy.numel() // d, n)](x, gate, dy, dx, dg, d, n, triton.next_power_of_2(d))
        return dx, dg


def scalar_read(x, gate):
    return _Read.apply(x, gate)


@triton.jit
def postmix_kernel(
    X,
    A,
    C,
    Y,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.arange(0, BH)
    d = tl.arange(0, BD)
    x = tl.load(
        X + (row // T) * S0 + (row % T) * S1 + h[:, None] * S2 + d[None, :] * S3,
        (h[:, None] < H) & (d[None, :] < D),
        0,
    ).to(tl.float32)
    result = tl.full((BH, BD), 0, tl.float32)
    for r in range(R):
        a = tl.load(A + h * R + r, h < H, 0).to(X.dtype.element_ty).to(tl.float32)
        b = tl.load(C + h * R + r, h < H, 0).to(X.dtype.element_ty).to(tl.float32)
        z = tl.sum(x * a[:, None], 0).to(X.dtype.element_ty).to(tl.float32)
        result += b[:, None] * z[None, :]
    result = result.to(X.dtype.element_ty).to(tl.float32) + x
    tl.store(
        Y + row * H * D + h[:, None] * D + d[None, :],
        result,
        (h[:, None] < H) & (d[None, :] < D),
    )


@triton.jit
def postmix_backward_kernel(
    X,
    A,
    C,
    DY,
    DX,
    PARTIAL,
    ROWS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
):
    block = tl.program_id(0)
    row = block * BT + tl.arange(0, BT)
    h = tl.arange(0, BH)
    d = tl.arange(0, BD)
    mask = (row[:, None, None] < ROWS) & (h[None, :, None] < H) & (d[None, None, :] < D)
    x = tl.load(
        X
        + (row[:, None, None] // T) * S0
        + (row[:, None, None] % T) * S1
        + h[None, :, None] * S2
        + d[None, None, :] * S3,
        mask,
        0,
    ).to(tl.float32)
    dy = tl.load(
        DY + row[:, None, None] * H * D + h[None, :, None] * D + d[None, None, :],
        mask,
        0,
    ).to(tl.float32)
    dx = tl.full((BT, BH, BD), 0, tl.float32)
    for r in range(R):
        a = tl.load(A + h * R + r, h < H, 0).to(X.dtype.element_ty).to(tl.float32)
        b = tl.load(C + h * R + r, h < H, 0).to(X.dtype.element_ty).to(tl.float32)
        z = tl.sum(x * a[None, :, None], 1).to(X.dtype.element_ty).to(tl.float32)
        dz = tl.sum(dy * b[None, :, None], 1).to(X.dtype.element_ty).to(tl.float32)
        dx += a[None, :, None] * dz[:, None, :]
        da = tl.sum(tl.sum(x * dz[:, None, :], 2), 0)
        db = tl.sum(tl.sum(dy * z[:, None, :], 2), 0)
        tl.store(PARTIAL + block * 2 * H * R + h * R + r, da, h < H)
        tl.store(PARTIAL + block * 2 * H * R + H * R + h * R + r, db, h < H)
    dx = dx.to(X.dtype.element_ty).to(tl.float32) + dy
    tl.store(
        DX + row[:, None, None] * H * D + h[None, :, None] * D + d[None, None, :],
        dx,
        mask,
    )


class _Postmix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b):
        h, d = x.shape[-2:]
        r = a.shape[-1]
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        postmix_kernel[(x.numel() // (h * d),)](
            x,
            a,
            b,
            y,
            h,
            d,
            r,
            x.shape[1],
            *x.stride(),
            triton.next_power_of_2(h),
            triton.next_power_of_2(d),
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, a, b)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, a, b = ctx.saved_tensors
        if torch.is_grad_enabled():
            return _higher_order_backward(
                lambda x, a, b: (
                    x
                    + torch.einsum(
                        "btrd,hr->bthd",
                        torch.einsum("bthd,hr->btrd", x, a.to(x.dtype)),
                        b.to(x.dtype),
                    )
                ),
                (x, a, b),
                dy,
            )
        h, d = x.shape[-2:]
        r = a.shape[-1]
        rows = x.numel() // (h * d)
        dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        block_tokens = 4 if h * d <= 1024 else 2
        blocks = triton.cdiv(rows, block_tokens)
        partial = torch.empty((blocks, 2, h, r), device=x.device, dtype=torch.float32)
        postmix_backward_kernel[(blocks,)](
            x,
            a,
            b,
            dy.contiguous(),
            dx,
            partial,
            rows,
            h,
            d,
            r,
            x.shape[1],
            *x.stride(),
            block_tokens,
            triton.next_power_of_2(h),
            triton.next_power_of_2(d),
            enable_fp_fusion=False,
        )
        da, db = partial.sum(0).to(x.dtype).to(a.dtype).unbind(0)
        return dx, da, db


def postmix(x, a, b):
    return _Postmix.apply(x, a, b)


@triton.jit
def update_kernel(
    X,
    OUT,
    W,
    Y,
    D: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    PRODUCT_FP32: tl.constexpr,
    ELEMENTWISE: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, B)
    output = tl.load(OUT + row * D + d, d < D, 0).to(tl.float32)
    for s in range(N):
        x = tl.load(X + row * N * D + s * D + d, d < D, 0).to(tl.float32)
        if ELEMENTWISE:
            weight = tl.load(W + row * N * D + s * D + d, d < D, 0).to(tl.float32)
        else:
            weight = tl.load(W + row * N + s).to(tl.float32)
        product = weight * output
        if not PRODUCT_FP32:
            product = product.to(OUT.dtype.element_ty).to(tl.float32)
        product = product.to(X.dtype.element_ty).to(tl.float32)
        tl.store(Y + row * N * D + s * D + d, x + product, d < D)


@triton.jit
def update_backward_kernel(
    DY,
    OUT,
    W,
    DO,
    DW,
    D: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    PRODUCT_FP32: tl.constexpr,
    ELEMENTWISE: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, B)
    output = tl.load(OUT + row * D + d, d < D, 0).to(tl.float32)
    output_grad = tl.full((B,), 0, tl.float32)
    for s in range(N):
        grad = tl.load(DY + row * N * D + s * D + d, d < D, 0).to(tl.float32)
        if not PRODUCT_FP32:
            grad = grad.to(OUT.dtype.element_ty).to(tl.float32)
        if ELEMENTWISE:
            weight = tl.load(W + row * N * D + s * D + d, d < D, 0).to(tl.float32)
        else:
            weight = tl.load(W + row * N + s).to(tl.float32)
        grad_out = grad * weight
        grad_weight = grad * output
        if not PRODUCT_FP32:
            grad_out = grad_out.to(OUT.dtype.element_ty).to(tl.float32)
            grad_weight = grad_weight.to(OUT.dtype.element_ty).to(tl.float32)
        output_grad += grad_out
        if ELEMENTWISE:
            tl.store(DW + row * N * D + s * D + d, grad_weight, d < D)
        else:
            tl.store(DW + row * N + s, tl.sum(grad_weight, 0))
    tl.store(DO + row * D + d, output_grad, d < D)


class _Update(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, output, write):
        n = write.shape[-2]
        d = output.shape[-1]
        result = torch.empty_like(residual)
        product_fp32 = torch.float32 in (output.dtype, write.dtype)
        update_kernel[(output.numel() // d,)](
            residual,
            output,
            write,
            result,
            d,
            n,
            triton.next_power_of_2(d),
            product_fp32,
            write.shape[-1] != 1,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(residual, output, write)
        ctx.product_fp32 = product_fp32
        return result

    @staticmethod
    def backward(ctx, grad):
        residual, output, write = ctx.saved_tensors
        if torch.is_grad_enabled():
            return _higher_order_backward(
                lambda x, output, write: (
                    x.unflatten(-1, (write.shape[-2], output.shape[-1]))
                    + (write * output.unsqueeze(-2)).to(x.dtype)
                ).flatten(-2),
                (residual, output, write),
                grad,
            )
        n = write.shape[-2]
        d = output.shape[-1]
        grad = grad.contiguous()
        grad_output = torch.empty_like(output)
        grad_write = torch.empty_like(write)
        update_backward_kernel[(output.numel() // d,)](
            grad,
            output,
            write,
            grad_output,
            grad_write,
            d,
            n,
            triton.next_power_of_2(d),
            ctx.product_fp32,
            write.shape[-1] != 1,
            enable_fp_fusion=False,
        )
        return grad, grad_output, grad_write


def stream_update(residual, output, write):
    return _Update.apply(residual, output, write)


@triton.jit
def _identity_read(
    X,
    P,
    RB,
    WB,
    RS,
    WS,
    Y,
    W,
    D: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    LOW_PRECISION: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, B)
    read_scale = tl.load(RS).to(tl.float32)
    write_scale = tl.load(WS).to(tl.float32)
    accum = tl.full((B,), 0, tl.float32)
    for s in range(N):
        read_logits = tl.load(P + row * 2 * N + s).to(tl.float32) * read_scale
        write_logits = tl.load(P + row * 2 * N + N + s).to(tl.float32) * write_scale
        if LOW_PRECISION:
            read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
            write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
        read_logits += tl.load(RB + s).to(tl.float32)
        write_logits += tl.load(WB + s).to(tl.float32)
        if LOW_PRECISION:
            read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
            write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
        read_gate = tl.sigmoid(read_logits).to(X.dtype.element_ty).to(tl.float32)
        write_gate = tl.sigmoid(write_logits).to(X.dtype.element_ty).to(tl.float32)
        tl.store(W + row * N + s, write_gate * 2)
        x = tl.load(X + row * N * D + s * D + d, d < D, 0).to(tl.float32)
        product = (x * read_gate).to(X.dtype.element_ty).to(tl.float32)
        accum += product
    tl.store(Y + row * D + d, accum, d < D)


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
    D: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    LOW_PRECISION: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, B)
    dy = tl.load(DY + row * D + d, d < D, 0).to(tl.float32)
    read_scale = tl.load(RS).to(tl.float32)
    write_scale = tl.load(WS).to(tl.float32)
    drs = tl.full((), 0, tl.float32)
    dws = tl.full((), 0, tl.float32)
    for s in range(N):
        rp = tl.load(P + row * 2 * N + s).to(tl.float32)
        wp = tl.load(P + row * 2 * N + N + s).to(tl.float32)
        rl = rp * read_scale
        wl = wp * write_scale
        if LOW_PRECISION:
            rl = rl.to(X.dtype.element_ty).to(tl.float32)
            wl = wl.to(X.dtype.element_ty).to(tl.float32)
        rl += tl.load(RB + s).to(tl.float32)
        wl += tl.load(WB + s).to(tl.float32)
        if LOW_PRECISION:
            rl = rl.to(X.dtype.element_ty).to(tl.float32)
            wl = wl.to(X.dtype.element_ty).to(tl.float32)
        rg = tl.sigmoid(rl).to(X.dtype.element_ty).to(tl.float32)
        wg = tl.sigmoid(wl).to(X.dtype.element_ty).to(tl.float32)
        x = tl.load(X + row * N * D + s * D + d, d < D, 0).to(tl.float32)
        tl.store(DX + row * N * D + s * D + d, dy * rg, d < D)
        product = (dy * x).to(X.dtype.element_ty).to(tl.float32)
        dr = tl.sum(product, 0).to(X.dtype.element_ty).to(tl.float32)
        dw = (tl.load(DW + row * N + s).to(tl.float32) * 2).to(X.dtype.element_ty).to(tl.float32)
        if LOW_PRECISION:
            dr_complement = (1 - rg).to(X.dtype.element_ty).to(tl.float32)
            dw_complement = (1 - wg).to(X.dtype.element_ty).to(tl.float32)
            dr = (dr * dr_complement).to(X.dtype.element_ty).to(tl.float32)
            dw = (dw * dw_complement).to(X.dtype.element_ty).to(tl.float32)
        else:
            dr = dr * (1 - rg)
            dw = dw * (1 - wg)
        dr = (dr * rg).to(X.dtype.element_ty).to(tl.float32)
        dw = (dw * wg).to(X.dtype.element_ty).to(tl.float32)
        tl.store(DP + row * 2 * N + s, dr * read_scale)
        tl.store(DP + row * 2 * N + N + s, dw * write_scale)
        tl.store(PARTIAL + row * (2 * N + 2) + s, dr)
        tl.store(PARTIAL + row * (2 * N + 2) + N + s, dw)
        rscale = dr * rp
        wscale = dw * wp
        if LOW_PRECISION:
            rscale = rscale.to(X.dtype.element_ty).to(tl.float32)
            wscale = wscale.to(X.dtype.element_ty).to(tl.float32)
        drs += rscale
        dws += wscale
    tl.store(PARTIAL + row * (2 * N + 2) + 2 * N, drs)
    tl.store(PARTIAL + row * (2 * N + 2) + 2 * N + 1, dws)


class _IdentityRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, projections, read_base, write_base, read_scale, write_scale):
        n = read_base.numel()
        d = residual.shape[-1] // n
        rows = residual.numel() // (n * d)
        output = residual.new_empty((*residual.shape[:-1], d))
        write = residual.new_empty((*residual.shape[:-1], n, 1))
        low_precision = residual.dtype == projections.dtype == torch.bfloat16
        _identity_read[(rows,)](
            residual,
            projections,
            read_base,
            write_base,
            read_scale,
            write_scale,
            output,
            write,
            d,
            n,
            triton.next_power_of_2(d),
            low_precision,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(residual, projections, read_base, write_base, read_scale, write_scale)
        ctx.low_precision = low_precision
        return output, write

    @staticmethod
    def backward(ctx, grad_output, grad_write):
        residual, projections, read_base, write_base, read_scale, write_scale = ctx.saved_tensors
        if torch.is_grad_enabled():

            def reference(x, projections, rb, wb, rs, ws):
                n = rb.numel()
                read, write = projections.split(n, -1)
                gate = (read.unflatten(-1, (n, 1)) * rs + rb).sigmoid()
                write = 2 * (write.unflatten(-1, (n, 1)) * ws + wb).sigmoid()
                return (x.unflatten(-1, (n, x.shape[-1] // n)) * gate).sum(-2), write

            return _higher_order_backward(
                reference,
                (residual, projections, read_base, write_base, read_scale, write_scale),
                (grad_output, grad_write),
            )
        n = read_base.numel()
        d = residual.shape[-1] // n
        rows = residual.numel() // (n * d)
        grad_residual = torch.empty_like(residual)
        grad_projections = torch.empty_like(projections)
        partial = torch.empty((rows, 2 * n + 2), dtype=torch.float32, device=residual.device)
        _identity_read_backward[(rows,)](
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
            d,
            n,
            triton.next_power_of_2(d),
            ctx.low_precision,
            enable_fp_fusion=False,
        )
        reduced = partial.sum(0).to(read_base.dtype)
        return (
            grad_residual,
            grad_projections,
            reduced[:n].reshape_as(read_base),
            reduced[n : 2 * n].reshape_as(write_base),
            reduced[2 * n : 2 * n + 1],
            reduced[2 * n + 1 : 2 * n + 2],
        )


def identity_read(residual, projections, read_base, write_base, read_scale, write_scale):
    return _IdentityRead.apply(
        residual, projections, read_base, write_base, read_scale, write_scale
    )


@triton.jit
def _identity_mix_forward(
    X,
    W,
    RB,
    WB,
    RS,
    WS,
    P,
    R,
    Y,
    G,
    D: tl.constexpr,
    N: tl.constexpr,
    OUT: tl.constexpr,
    BD: tl.constexpr,
    BO: tl.constexpr,
    EPS: tl.constexpr,
    LOW_PRECISION: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BD)
    o = tl.arange(0, BO)
    squared = tl.zeros((), tl.float32)
    for i in tl.static_range(N):
        x = tl.load(X + row * N * D + i * D + d, d < D, 0).to(tl.float32)
        squared += tl.sum(x * x, 0)
    inv = tl.rsqrt(squared / (N * D) + EPS)
    tl.store(R + row, inv)
    p = tl.zeros((BO,), tl.float32)
    for i in tl.static_range(N):
        x = tl.load(X + row * N * D + i * D + d, d < D, 0).to(tl.float32)
        n = (x * inv).to(X.dtype.element_ty).to(tl.float32)
        w = tl.load(
            W + o[:, None] * (N * D) + i * D + d[None, :],
            (o[:, None] < OUT) & (d[None, :] < D),
            0,
        ).to(tl.float32)
        p += tl.sum(w * n[None, :], 1)
    p = p.to(X.dtype.element_ty).to(tl.float32)
    tl.store(P + row * OUT + o, p, o < OUT)
    read_scale = tl.load(RS).to(tl.float32)
    write_scale = tl.load(WS).to(tl.float32)
    mixed = tl.zeros((BD,), tl.float32)
    for i in tl.static_range(N):
        rp = tl.sum(tl.where(o == i, p, 0.0), 0)
        wp = tl.sum(tl.where(o == N + i, p, 0.0), 0)
        read_logits = rp * read_scale
        write_logits = wp * write_scale
        if LOW_PRECISION:
            read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
            write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
        read_logits += tl.load(RB + i).to(tl.float32)
        write_logits += tl.load(WB + i).to(tl.float32)
        if LOW_PRECISION:
            read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
            write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
        read_gate = tl.sigmoid(read_logits).to(X.dtype.element_ty).to(tl.float32)
        write_gate = tl.sigmoid(write_logits).to(X.dtype.element_ty).to(tl.float32)
        tl.store(G + row * N + i, write_gate * 2)
        x = tl.load(X + row * N * D + i * D + d, d < D, 0).to(tl.float32)
        mixed += (x * read_gate).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * D + d, mixed, d < D)


@triton.jit
def _identity_mix_backward(
    X,
    W,
    P,
    RB,
    WB,
    RS,
    WS,
    R,
    DY,
    DG,
    DRES,
    DX,
    DP,
    PARTIAL,
    D: tl.constexpr,
    N: tl.constexpr,
    OUT: tl.constexpr,
    BD: tl.constexpr,
    BO: tl.constexpr,
    BN: tl.constexpr,
    HAS_DRES: tl.constexpr,
    LOW_PRECISION: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BD)
    o = tl.arange(0, BO)
    s = tl.arange(0, BN)
    inv = tl.load(R + row).to(tl.float32)
    dy = tl.load(DY + row * D + d, d < D, 0).to(tl.float32)
    read_scale = tl.load(RS).to(tl.float32)
    write_scale = tl.load(WS).to(tl.float32)
    dp = tl.zeros((BO,), tl.float32)
    read_gates = tl.zeros((BN,), tl.float32)
    read_scale_grad = tl.zeros((), tl.float32)
    write_scale_grad = tl.zeros((), tl.float32)
    # Each stream is read once. The gate pass needs it, and so does the projection pass that
    # runs after ``dp`` is complete; keeping it in registers avoids streaming the whole
    # residual a second time.
    streams = ()
    for i in tl.static_range(N):
        # Triton rebinds compiler-visible values and does not accept starred unpacking
        # here, so the tuple grows by concatenation.
        stream = tl.load(X + row * N * D + i * D + d, d < D, 0)
        streams = streams + (stream,)  # noqa: RUF005
        xi = streams[i].to(tl.float32)
        rp = tl.load(P + row * OUT + i).to(tl.float32)
        wp = tl.load(P + row * OUT + N + i).to(tl.float32)
        read_logits = rp * read_scale
        write_logits = wp * write_scale
        if LOW_PRECISION:
            read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
            write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
        read_logits += tl.load(RB + i).to(tl.float32)
        write_logits += tl.load(WB + i).to(tl.float32)
        if LOW_PRECISION:
            read_logits = read_logits.to(X.dtype.element_ty).to(tl.float32)
            write_logits = write_logits.to(X.dtype.element_ty).to(tl.float32)
        read_gate = tl.sigmoid(read_logits).to(X.dtype.element_ty).to(tl.float32)
        write_gate = tl.sigmoid(write_logits).to(X.dtype.element_ty).to(tl.float32)
        read_gates = tl.where(s == i, read_gate, read_gates)
        product = (dy * xi).to(X.dtype.element_ty).to(tl.float32)
        dr = tl.sum(product, 0).to(X.dtype.element_ty).to(tl.float32)
        dw = (tl.load(DG + row * N + i).to(tl.float32) * 2).to(X.dtype.element_ty).to(tl.float32)
        if LOW_PRECISION:
            dr_complement = (1 - read_gate).to(X.dtype.element_ty).to(tl.float32)
            dw_complement = (1 - write_gate).to(X.dtype.element_ty).to(tl.float32)
            dr = (dr * dr_complement).to(X.dtype.element_ty).to(tl.float32)
            dw = (dw * dw_complement).to(X.dtype.element_ty).to(tl.float32)
        else:
            dr = dr * (1 - read_gate)
            dw = dw * (1 - write_gate)
        dr = (dr * read_gate).to(X.dtype.element_ty).to(tl.float32)
        dw = (dw * write_gate).to(X.dtype.element_ty).to(tl.float32)
        dp_read = (dr * read_scale).to(X.dtype.element_ty).to(tl.float32)
        dp_write = (dw * write_scale).to(X.dtype.element_ty).to(tl.float32)
        dp = tl.where(o == i, dp_read, dp)
        dp = tl.where(o == N + i, dp_write, dp)
        tl.store(PARTIAL + row * (2 * N + 2) + i, dr)
        tl.store(PARTIAL + row * (2 * N + 2) + N + i, dw)
        read_scale_grad += (dr * rp).to(X.dtype.element_ty).to(tl.float32)
        write_scale_grad += (dw * wp).to(X.dtype.element_ty).to(tl.float32)
    tl.store(DP + row * OUT + o, dp, o < OUT)
    tl.store(PARTIAL + row * (2 * N + 2) + 2 * N, read_scale_grad)
    tl.store(PARTIAL + row * (2 * N + 2) + 2 * N + 1, write_scale_grad)
    p = tl.load(P + row * OUT + o, o < OUT, 0).to(tl.float32)
    dnorm_scale = inv * inv * tl.sum(dp * p, 0) / (N * D)
    for i in tl.static_range(N):
        xi = streams[i].to(tl.float32)
        dnorm = tl.zeros((BD,), tl.float32)
        for j in tl.static_range(OUT):
            dp_j = tl.sum(tl.where(o == j, dp, 0.0), 0)
            w = tl.load(W + j * (N * D) + i * D + d, d < D, 0).to(tl.float32)
            dnorm += dp_j * w
        rg = tl.sum(tl.where(s == i, read_gates, 0.0), 0)
        projected = inv * dnorm - dnorm_scale * xi
        identity = dy * rg
        dx = (
            identity.to(X.dtype.element_ty).to(tl.float32)
            + projected.to(X.dtype.element_ty).to(tl.float32)
        ).to(X.dtype.element_ty)
        if HAS_DRES:
            # The residual also passes straight through the stream update that writes this
            # read output back, so that update's gradient for it arrives here as another
            # output gradient. Folding it in here replaces a separate elementwise add over
            # the full residual with one extra load.
            incoming = tl.load(DRES + row * N * D + i * D + d, d < D, 0).to(tl.float32)
            dx = (dx.to(tl.float32) + incoming).to(X.dtype.element_ty)
        tl.store(DX + row * N * D + i * D + d, dx, d < D)


class _IdentityMix(torch.autograd.Function):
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
        n = read_base.numel()
        o = weights.shape[0]
        d = residual.shape[-1] // n
        rows = residual.numel() // (n * d)
        output = residual.new_empty((*residual.shape[:-1], d))
        write = residual.new_empty((*residual.shape[:-1], n, 1))
        projections = residual.new_empty((*residual.shape[:-1], o))
        inv_rms = torch.empty(rows, device=residual.device, dtype=torch.float32)
        low_precision = residual.dtype == weights.dtype == torch.bfloat16
        _identity_mix_forward[(rows,)](
            residual,
            weights,
            read_base,
            write_base,
            read_scale,
            write_scale,
            projections,
            inv_rms,
            output,
            write,
            d,
            n,
            o,
            triton.next_power_of_2(d),
            max(16, triton.next_power_of_2(o)),
            eps,
            low_precision,
            num_warps=1,
        )
        ctx.save_for_backward(
            residual,
            weights,
            projections,
            read_base,
            write_base,
            read_scale,
            write_scale,
            inv_rms,
        )
        ctx.low_precision = low_precision
        ctx.eps = eps
        ctx.passthrough = passthrough
        # With ``passthrough`` the residual reaches this function twice, so either output
        # gradient can be absent. Leave absent gradients absent rather than materialising
        # full-size zeros for them.
        ctx.set_materialize_grads(False)
        if passthrough:
            # This zero-copy alias is what the caller passes on as the matching stream
            # update's residual. That update's gradient for the residual then arrives here
            # as a third output gradient, which the backward kernel folds into ``DX``.
            return output, write, residual.view_as(residual)
        return output, write

    @staticmethod
    def backward(ctx, *grad_outputs):
        (
            residual,
            weights,
            projections,
            read_base,
            write_base,
            read_scale,
            write_scale,
            inv_rms,
        ) = ctx.saved_tensors
        grad_output, grad_write = grad_outputs[0], grad_outputs[1]
        grad_incoming = grad_outputs[2] if ctx.passthrough else None
        if torch.is_grad_enabled():

            def reference(residual, weights, rb, wb, rs, ws):
                n = rb.numel()
                d = residual.shape[-1] // n
                # The gate bases are indexed as one scalar per stream by the kernel, so
                # flattening them here keeps ``(streams,)`` and ``(streams, 1)`` layouts
                # both broadcasting against the per-stream gate logits.
                rb, wb = rb.reshape(n, 1), wb.reshape(n, 1)
                normalized = F.rms_norm(residual.float(), (residual.shape[-1],), eps=ctx.eps).to(
                    weights.dtype
                )
                projections = F.linear(normalized, weights)
                read, write = projections.split(n, -1)
                read_gate = (read.unflatten(-1, (n, 1)) * rs + rb).sigmoid()
                write_gate = 2 * (write.unflatten(-1, (n, 1)) * ws + wb).sigmoid()
                mixed = (residual.unflatten(-1, (n, d)) * read_gate).sum(-2)
                if ctx.passthrough:
                    return mixed, write_gate, residual.view_as(residual)
                return mixed, write_gate

            return (
                *_higher_order_backward(
                    reference,
                    (
                        residual,
                        weights,
                        read_base,
                        write_base,
                        read_scale,
                        write_scale,
                    ),
                    grad_outputs,
                ),
                None,
                None,
            )
        n = read_base.numel()
        o = weights.shape[0]
        d = residual.shape[-1] // n
        rows = residual.numel() // (n * d)
        if grad_output is None:
            grad_output = torch.zeros_like(residual[..., :d])
        if grad_write is None:
            grad_write = torch.zeros((rows, n), device=residual.device, dtype=residual.dtype)
        grad_residual = torch.empty_like(residual)
        grad_projections = torch.empty((rows, o), device=residual.device, dtype=residual.dtype)
        partial = torch.empty((rows, 2 * n + 2), dtype=torch.float32, device=residual.device)
        has_incoming = grad_incoming is not None
        _identity_mix_backward[(rows,)](
            residual,
            weights,
            projections,
            read_base,
            write_base,
            read_scale,
            write_scale,
            inv_rms,
            grad_output.contiguous(),
            grad_write.contiguous(),
            grad_incoming.contiguous() if has_incoming else residual,
            grad_residual,
            grad_projections,
            partial,
            d,
            n,
            o,
            triton.next_power_of_2(d),
            max(16, triton.next_power_of_2(o)),
            triton.next_power_of_2(n),
            has_incoming,
            ctx.low_precision,
            num_warps=8,
        )
        # The weight gradient contracts the normalized residual, which is the residual scaled
        # by one reciprocal RMS per row. Scaling the much smaller projection gradient by that
        # factor instead avoids writing a full-size normalized copy in the kernel and reading
        # it back here.
        scaled_projections = (grad_projections.float() * inv_rms.unsqueeze(1)).to(residual.dtype)
        grad_weights = scaled_projections.t() @ residual.view(rows, n * d)
        reduced = partial.sum(0).to(read_base.dtype)
        return (
            grad_residual,
            grad_weights,
            reduced[:n].reshape_as(read_base),
            reduced[n : 2 * n].reshape_as(write_base),
            reduced[2 * n : 2 * n + 1],
            reduced[2 * n + 1 : 2 * n + 2],
            None,
            None,
        )


def identity_mix(
    residual, weights, read_base, write_base, read_scale, write_scale, eps, *, passthrough=False
):
    """Fused identity hyperconnection read.

    Returns ``(mixed, write)``. With ``passthrough`` it returns
    ``(mixed, write, residual)``, where the third element is a zero-copy alias of the
    ``residual`` argument: pass it as the residual of the stream update that writes
    ``mixed`` back, and the update's gradient for the residual arrives here instead of
    being added to ``DX`` by a separate pass.
    """
    return _IdentityMix.apply(
        residual,
        weights,
        read_base,
        write_base,
        read_scale,
        write_scale,
        eps,
        passthrough,
    )


@triton.jit
def expand_queries_kernel(
    Q,
    W,
    Y,
    ROWS: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    g = tl.program_id(1)
    i = tl.arange(0, BD)
    j = tl.arange(0, BD)
    token = m // P
    head = m % P
    q = tl.load(Q + m[:, None] * D + i[None, :], (m[:, None] < ROWS * P) & (i[None, :] < D), 0)
    w = tl.load(
        W + g * D * D + i[:, None] * D + j[None, :],
        (i[:, None] < D) & (j[None, :] < D),
        0,
    )
    result = tl.dot(q, w.to(Q.dtype.element_ty))
    tl.store(
        Y + token[:, None] * G * P * D + g * P * D + head[:, None] * D + j[None, :],
        result,
        (m[:, None] < ROWS * P) & (j[None, :] < D),
    )


@triton.jit
def expand_queries_backward_q_kernel(
    GRAD,
    W,
    DQ,
    ROWS: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    i = tl.arange(0, BD)
    j = tl.arange(0, BD)
    token = m // P
    head = m % P
    acc = tl.full((BM, BD), 0, tl.float32)
    for g in range(G):
        grad = tl.load(
            GRAD + token[:, None] * G * P * D + g * P * D + head[:, None] * D + i[None, :],
            (m[:, None] < ROWS * P) & (i[None, :] < D),
            0,
        )
        weight = tl.load(
            W + g * D * D + j[None, :] * D + i[:, None],
            (i[:, None] < D) & (j[None, :] < D),
            0,
        ).to(GRAD.dtype.element_ty)
        acc = tl.dot(grad, weight, acc)
    tl.store(
        DQ + m[:, None] * D + j[None, :],
        acc,
        (m[:, None] < ROWS * P) & (j[None, :] < D),
    )


def _expand_backward_num_stages(limit: int, itemsize: int, bm: int, bd: int) -> int:
    """Stage count for the pipelined G loop that fits the device's shared memory.

    Triton's default num_stages=3 buffers three iterations of (bm, bd) gradient and
    (bd, bd) weight tiles. At bd=128 that exceeds the opt-in shared memory of Ada-class
    GPUs (99KB), so scale the stage count by the device limit instead. The 1.25 factor
    leaves headroom for Triton's mma buffering beyond the raw tiles.
    """
    per_stage = int((bm * bd + bd * bd) * itemsize * 1.25)
    return max(1, min(3, limit // per_stage))


class _ExpandQueries(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, premix):
        b, t, p, d = q.shape
        g = premix.shape[0]
        output = torch.empty((b, t, g, p, d), device=q.device, dtype=q.dtype)
        expand_queries_kernel[(triton.cdiv(b * t * p, 32), g)](
            q, premix, output, b * t, p, d, g, 32, triton.next_power_of_2(d)
        )
        ctx.save_for_backward(q, premix)
        return output

    @staticmethod
    def backward(ctx, grad):
        q, premix = ctx.saved_tensors
        if torch.is_grad_enabled():
            grad_q = torch.einsum("btgie,gde->btid", grad, premix.to(q.dtype))
        else:
            b, t, p, d = q.shape
            g = premix.shape[0]
            grad = grad.contiguous()
            grad_q = torch.empty_like(q)
            bd = triton.next_power_of_2(d)
            stages = 3
            if grad.device.type == "cuda":
                props = torch.cuda.get_device_properties(grad.device)
                limit = getattr(
                    props, "shared_memory_per_block_optin", props.shared_memory_per_block
                )
                stages = _expand_backward_num_stages(limit, grad.element_size(), 32, bd)
            expand_queries_backward_q_kernel[(triton.cdiv(b * t * p, 32),)](
                grad,
                premix,
                grad_q,
                b * t,
                p,
                d,
                g,
                32,
                bd,
                num_stages=stages,
            )
        # The bare einsum contracts over the whole sequence, which PyTorch lowers to a
        # broadcasted elementwise reduction. Flattening the token/head axes instead turns
        # it into one GEMM per expansion row pair, which is several times faster at the
        # real sequence length.
        grad_premix = (
            (q.reshape(-1, d).T @ grad.permute(0, 1, 3, 2, 4).reshape(-1, g * d))
            .reshape(d, g, d)
            .permute(1, 0, 2)
            .to(premix.dtype)
        )
        return grad_q, grad_premix


def expand_queries(q, premix):
    return _ExpandQueries.apply(q, premix)
