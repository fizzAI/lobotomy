import torch
import triton
import triton.language as tl


@triton.jit
def _forward(X, Y, R, D: tl.constexpr, EPS: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, B)
    x = tl.load(X + row * D + c, c < D, 0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    tl.store(Y + row * D + c, x * r, c < D)
    tl.store(R + row, r)


@triton.jit
def _project(
    X,
    W,
    P,
    R,
    D: tl.constexpr,
    OUT: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, B)
    h = tl.arange(0, H)
    x = tl.load(X + row * D + c, c < D, 0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    y = (x * r).to(X.dtype.element_ty).to(tl.float32)
    w = tl.load(W + h[:, None] * D + c[None, :], (h[:, None] < OUT) & (c[None, :] < D), 0).to(
        tl.float32
    )
    p = tl.sum(w * y[None, :], 1)
    tl.store(P + row * OUT + h, p, h < OUT)
    tl.store(R + row, r)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        d, o = x.shape[-1], w.shape[0]
        p = torch.empty((*x.shape[:-1], o), device=x.device, dtype=x.dtype)
        r = torch.empty(x.numel() // d, device=x.device, dtype=torch.float32)
        _project[(r.numel(),)](
            x, w, p, r, d, o, eps, triton.next_power_of_2(d), triton.next_power_of_2(o), num_warps=4
        )
        ctx.save_for_backward(x, w, r)
        ctx.eps = eps
        return p

    @staticmethod
    def backward(ctx, dp):
        x, w, r = ctx.saved_tensors
        dp = dp.reshape(-1, w.shape[0]).contiguous()
        dx = torch.empty_like(x)
        _project_dx[(r.numel(),)](
            x,
            w,
            dp,
            r,
            dx,
            x.shape[-1],
            w.shape[0],
            triton.next_power_of_2(x.shape[-1]),
            triton.next_power_of_2(w.shape[0]),
            num_warps=8,
        )
        y = torch.empty_like(x)
        _forward[(r.numel(),)](x, y, r, x.shape[-1], ctx.eps, triton.next_power_of_2(x.shape[-1]))
        dw = dp.T @ y.reshape(-1, x.shape[-1])
        return dx, dw, None


def project(x, w, eps):
    return _Projection.apply(x, w, eps)


@triton.jit
def _project_dx(
    X, W, DP, R, DX, D: tl.constexpr, OUT: tl.constexpr, B: tl.constexpr, H: tl.constexpr
):
    row = tl.program_id(0)
    c = tl.arange(0, B)
    h = tl.arange(0, H)
    x = tl.load(X + row * D + c, c < D, 0).to(tl.float32)
    w = tl.load(W + h[:, None] * D + c[None, :], (h[:, None] < OUT) & (c[None, :] < D), 0).to(
        tl.float32
    )
    dp = tl.load(DP + row * OUT + h, h < OUT, 0).to(tl.float32)
    dy = tl.sum(w * dp[:, None], 0).to(X.dtype.element_ty).to(tl.float32)
    r = tl.load(R + row)
    dx = r * (dy - x * (r * r * tl.sum(dy * x, 0) / D))
    tl.store(DX + row * D + c, dx, c < D)
