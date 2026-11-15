"""Microbenchmark the identity-HC read/update path at production shapes.

Usage: python hc_micro.py [--variant baseline|projection|fused] [--compile]
"""

import argparse
import statistics
import time

import torch
import torch.nn.functional as F

from lobotomy.modeling.kernels import hyper_mix


def make_inputs(batch, tokens, width, streams, outputs, device="cuda"):
    generator = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(
        batch, tokens, streams * width, device=device, dtype=torch.bfloat16,
        generator=generator,
    )
    weights = torch.randn(
        outputs, streams * width, device=device, dtype=torch.bfloat16,
        generator=generator,
    ) * 0.02
    read_base = torch.randn(streams, device=device, dtype=torch.bfloat16, generator=generator)
    write_base = torch.randn(streams, device=device, dtype=torch.bfloat16, generator=generator)
    read_scale = torch.randn(1, device=device, dtype=torch.bfloat16, generator=generator)
    write_scale = torch.randn(1, device=device, dtype=torch.bfloat16, generator=generator)
    return x, weights, read_base, write_base, read_scale, write_scale


def baseline(x, weights, read_base, write_base, read_scale, write_scale, eps):
    streams = read_base.numel()
    width = x.shape[-1] // streams
    normalized = F.rms_norm(x.float(), (x.shape[-1],), eps=eps)
    projections = F.linear(normalized.to(weights.dtype), weights)
    mixed, write = hyper_mix.identity_read(
        x, projections, read_base, write_base, read_scale, write_scale
    )
    output = torch.randn_like(mixed)
    updated = hyper_mix.stream_update(x, output, write)
    return mixed, updated


def projection(x, weights, read_base, write_base, read_scale, write_scale, eps):
    from hc_projection import project

    projections = project(x, weights, eps)
    mixed, write = hyper_mix.identity_read(
        x, projections, read_base, write_base, read_scale, write_scale
    )
    output = torch.randn_like(mixed)
    updated = hyper_mix.stream_update(x, output, write)
    return mixed, updated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("baseline", "projection", "fused"), default="baseline")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--outputs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    x, weights, read_base, write_base, read_scale, write_scale = make_inputs(
        args.batch, args.tokens, args.width, args.streams, args.outputs
    )
    for tensor in (x, weights, read_base, write_base, read_scale, write_scale):
        tensor.requires_grad_(True)
    eps = 1e-6
    if args.variant == "baseline":
        fn = baseline
    elif args.variant == "projection":
        fn = projection
    else:
        fn = hyper_mix.identity_mix

    if args.compile:
        fn = torch.compile(fn, fullgraph=False)

    def step():
        mixed, updated = fn(
            x, weights, read_base, write_base, read_scale, write_scale, eps
        )
        loss = mixed.float().square().mean() + updated.float().square().mean()
        return torch.autograd.grad(
            loss,
            (x, weights, read_base, write_base, read_scale, write_scale),
        )

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    samples = []
    for _ in range(args.steps):
        start = time.perf_counter()
        step()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    print(
        f"{args.variant} compiled={args.compile} batch={args.batch} tokens={args.tokens} "
        f"median_ms={statistics.median(samples):.3f} "
        f"mean_ms={statistics.mean(samples):.3f} "
        f"min_ms={min(samples):.3f} peak_gib={torch.cuda.max_memory_allocated() / 1024**3:.2f}"
    )


if __name__ == "__main__":
    main()