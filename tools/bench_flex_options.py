"""Compare FlexAttention kernel launch options for the production VHA shape."""

import argparse
import statistics
import time

import torch
from torch.nn.attention.flex_attention import AuxRequest, flex_attention

from lobotomy.modeling.nn.attention import backend as attention_backend

CONFIGS = {
    "auto": None,
    "64x64": {"BLOCK_M": 64, "BLOCK_N": 64},
    "128x64": {"BLOCK_M": 128, "BLOCK_N": 64},
    "64x128": {"BLOCK_M": 64, "BLOCK_N": 128},
    "128x128": {"BLOCK_M": 128, "BLOCK_N": 128},
    "bwd64": {
        "fwd_BLOCK_M": 64,
        "fwd_BLOCK_N": 64,
        "bwd_BLOCK_M1": 64,
        "bwd_BLOCK_N1": 64,
        "bwd_BLOCK_M2": 64,
        "bwd_BLOCK_N2": 64,
    },
    "warps8": {"num_warps": 8, "num_stages": 2},
}


def bench(name, window, batch, seq, heads, kv_heads, dim, warmup, steps, mask_block):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    q = torch.randn(batch, heads, seq, dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch, kv_heads, seq, dim, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch, kv_heads, seq, dim, device=device, dtype=dtype, requires_grad=True)
    sink = torch.randn(heads, device=device, dtype=dtype)
    scale = dim**-0.5
    block = (mask_block, mask_block)
    if window == "full":
        mask = attention_backend._get_flex_block_mask(seq, (-1, -1), device, block)
    else:
        mask = attention_backend._get_flex_block_mask(seq, (127, 0), device, block)
    options = CONFIGS[name]

    def step():
        kwargs = {"block_mask": mask, "scale": scale, "enable_gqa": True}
        if options:
            kwargs["kernel_options"] = options
        output, aux = flex_attention(q, k, v, return_aux=AuxRequest(lse=True), **kwargs)
        factor = (aux.lse.float() - sink[None, :, None]).sigmoid().unsqueeze(-1)
        output = (output.float() * factor).to(output.dtype)
        loss = output.float().square().mean()
        torch.autograd.grad(loss, (q, k, v))

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    samples = []
    for _ in range(steps):
        start = time.perf_counter()
        step()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    print(
        f"window={window} mask_block={mask_block} config={name} batch={batch} median_ms={statistics.median(samples):.3f} "
        f"min_ms={min(samples):.3f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    parser.add_argument("--window", choices=("full", "sliding"), required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--mask-block", type=int, default=64)
    args = parser.parse_args()
    torch.manual_seed(0)
    bench(
        args.config,
        args.window,
        args.batch,
        args.seq,
        args.heads,
        args.kv_heads,
        args.dim,
        args.warmup,
        args.steps,
        args.mask_block,
    )


if __name__ == "__main__":
    main()
