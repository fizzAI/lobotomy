"""Time individual HC/VHA Triton kernels with alternative launch shapes."""

import argparse
from functools import partial

import torch
import triton

from lobotomy.modeling.kernels.cuda import hyper_mix


def cuda_ms(fn, repeats=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def bench_postmix(batch, tokens, heads, width, rank):
    device = "cuda"
    dtype = torch.bfloat16
    x = torch.randn(batch, tokens, heads, width, device=device, dtype=dtype)
    a = torch.randn(heads, rank, device=device, dtype=dtype)
    b = torch.randn(heads, rank, device=device, dtype=dtype)
    y = torch.empty_like(x)
    dy = torch.randn_like(x)
    dx = torch.empty_like(x)
    bh = triton.next_power_of_2(heads)
    bd = triton.next_power_of_2(width)
    rows = batch * tokens
    for block in (1, 2, 4, 8):
        blocks = triton.cdiv(rows, block)
        partials = torch.empty((blocks, 2, heads, rank), device=device, dtype=torch.float32)
        fwd = cuda_ms(
            partial(
                hyper_mix.postmix_kernel[(rows,)],
                x,
                a,
                b,
                y,
                heads,
                width,
                rank,
                tokens,
                *x.stride(),
                bh,
                bd,
                enable_fp_fusion=False,
            )
        )
        bwd = cuda_ms(
            partial(
                hyper_mix.postmix_backward_kernel[(blocks,)],
                x,
                a,
                b,
                dy,
                dx,
                partials,
                rows,
                heads,
                width,
                rank,
                tokens,
                *x.stride(),
                block,
                bh,
                bd,
                enable_fp_fusion=False,
            )
        )
        print(
            f"postmix block={block:2d} fwd_ms={fwd:.4f} bwd_ms={bwd:.4f} total={fwd + bwd:.4f}",
            flush=True,
        )


def bench_expand(batch, tokens, physical, width, expansion):
    device = "cuda"
    dtype = torch.bfloat16
    q = torch.randn(batch, tokens, physical * width, device=device, dtype=dtype)
    premix = torch.randn(expansion, width, width, device=device, dtype=dtype)
    out = torch.empty(batch, tokens, expansion, physical, width, device=device, dtype=dtype)
    grad = torch.randn_like(out)
    dq = torch.empty_like(q)
    bd = triton.next_power_of_2(width)
    rows = batch * tokens * physical
    for block in (16, 32, 64, 128):
        grid = (triton.cdiv(rows, block), expansion)
        fwd = cuda_ms(
            partial(
                hyper_mix.expand_queries_kernel[grid],
                q,
                premix,
                out,
                batch * tokens,
                physical,
                width,
                expansion,
                block,
                bd,
            )
        )
        bgrid = (triton.cdiv(rows, block),)
        bwd = cuda_ms(
            partial(
                hyper_mix.expand_queries_backward_q_kernel[bgrid],
                grad,
                premix,
                dq,
                batch * tokens,
                physical,
                width,
                expansion,
                block,
                bd,
            )
        )
        print(
            f"expand block={block:3d} fwd_ms={fwd:.4f} bwd_ms={bwd:.4f} total={fwd + bwd:.4f}",
            flush=True,
        )


def bench_update(batch, tokens, streams, width):
    device = "cuda"
    dtype = torch.bfloat16
    residual = torch.randn(batch, tokens, streams * width, device=device, dtype=dtype)
    output = torch.randn(batch, tokens, width, device=device, dtype=dtype)
    write = torch.randn(batch, tokens, streams, 1, device=device, dtype=dtype)
    result = torch.empty_like(residual)
    grad = torch.randn_like(residual)
    grad_output = torch.empty_like(output)
    grad_write = torch.empty_like(write)
    bd = triton.next_power_of_2(width)
    rows = batch * tokens
    for warps in (1, 2, 4, 8):
        fwd = cuda_ms(
            partial(
                hyper_mix.update_kernel[(rows,)],
                residual,
                output,
                write,
                result,
                width,
                streams,
                bd,
                False,
                False,
                enable_fp_fusion=False,
                num_warps=warps,
            )
        )
        bwd = cuda_ms(
            partial(
                hyper_mix.update_backward_kernel[(rows,)],
                grad,
                output,
                write,
                grad_output,
                grad_write,
                width,
                streams,
                bd,
                False,
                False,
                enable_fp_fusion=False,
                num_warps=warps,
            )
        )
        print(
            f"update warps={warps} fwd_ms={fwd:.4f} bwd_ms={bwd:.4f} total={fwd + bwd:.4f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--physical", type=int, default=8)
    parser.add_argument("--expansion", type=int, default=2)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--stream-width", type=int, default=448)
    args = parser.parse_args()
    print("postmix", flush=True)
    bench_postmix(args.batch, args.tokens, args.heads, args.width, args.rank)
    print("expand", flush=True)
    bench_expand(args.batch, args.tokens, args.physical, args.width, args.expansion)
    print("update", flush=True)
    bench_update(args.batch, args.tokens, args.streams, args.stream_width)


if __name__ == "__main__":
    main()
