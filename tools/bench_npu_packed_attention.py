"""Compare packed TND attention with padded, fixed-length BNSD groups on Ascend.

The JSON input describes one training call: ``shape`` and ``stride`` for Q, K and V,
``dtype`` (a torch dtype name), ``ends`` (cumulative document endpoints without the
leading zero), and ``scale``. Inputs are randomized with those shapes and strides.
The padded path is an experiment, not a training backend.

To collect metadata, replace ``lobotomy-fizz-pretrain`` with
``python tools/bench_npu_packed_attention.py --capture attention.json`` in an eager
packed training command. The capture exits on the first real packed attention call.
"""

import argparse
import json
import statistics
import sys
import time
from itertools import pairwise
from pathlib import Path

import torch
import torch_npu

from lobotomy.modeling.nn.attention.backend import causal_attention_mask


def capture(path: Path, pretrain_args: list[str]):
    from lobotomy.cli.trainer import Trainer
    from lobotomy.pretrain.pretrain import main as pretrain_main

    vendor = torch_npu.npu_fusion_attention

    def record(q, k, v, heads, layout, **kwargs):
        if layout != "TND":
            return vendor(q, k, v, heads, layout, **kwargs)
        path.write_text(
            json.dumps(
                {
                    "shape": [list(t.shape) for t in (q, k, v)],
                    "stride": [list(t.stride()) for t in (q, k, v)],
                    "dtype": str(q.dtype).split(".")[-1],
                    "ends": list(kwargs["actual_seq_qlen"]),
                    "scale": kwargs["scale"],
                }
            )
        )
        print(f"Captured {path}", flush=True)
        raise SystemExit(0)

    # The trainer otherwise starts with synthetic lengths from a mock batch.
    Trainer._dry_run_batch = lambda _: None  # noqa: SLF001
    torch_npu.npu_fusion_attention = record
    sys.argv[1:] = pretrain_args
    pretrain_main()


def grouped_attention(ends, widths, device, scale, window):
    """Precompute the token permutation and causal masks, once per microbatch."""
    docs = list(pairwise([0, *ends]))
    groups = {width: [] for width in widths}
    for start, end in docs:
        groups[next(width for width in widths if end - start <= width)].append((start, end))

    gather = []
    restore = [0] * ends[-1]
    batches = []
    for width, docs in groups.items():
        if not docs:
            continue
        for start, end in docs:
            offset = len(gather)
            length = end - start
            restore[start:end] = range(offset, offset + length)
            gather.extend(range(start, end))
            gather.extend([ends[-1]] * (width - length))
        batches.append((len(docs), width))
    take = torch.tensor(gather, dtype=torch.int32, device=device)
    undo = torch.tensor(restore, dtype=torch.int32, device=device)
    compressed = (
        torch.ones(2048, 2048, dtype=torch.bool, device=device).triu_(1) if window >= 0 else None
    )
    masks = [
        compressed if compressed is not None else causal_attention_mask(width, width, device)
        for _, width in batches
    ]
    window_args = (
        {"sparse_mode": 4, "pre_tockens": window, "next_tockens": 0}
        if window >= 0
        else {"sparse_mode": 0}
    )

    def attend(q, k, v):
        padded = [
            torch.cat((t, t.new_zeros((1, *t.shape[1:])))).index_select(0, take) for t in (q, k, v)
        ]
        outputs = []
        offset = 0
        for (batch, width), mask in zip(batches, masks, strict=True):
            length = batch * width
            tensors = [
                t[offset : offset + length].unflatten(0, (batch, width)).transpose(1, 2)
                for t in padded
            ]
            out = torch_npu.npu_fusion_attention(
                *tensors, q.shape[1], "BNSD", scale=scale, atten_mask=mask, **window_args
            )[0]
            outputs.append(out.transpose(1, 2).flatten(0, 1))
            offset += length
        return torch.cat(outputs).index_select(0, undo)

    return attend, len(gather) / ends[-1], batches


def check(name, attend, qkv, grad, reference, first_end):
    output = attend(*qkv)
    grads = torch.autograd.grad(output, qkv, grad)
    for label, actual, expected in zip(
        ("out", "dq", "dk", "dv"), (output, *grads), reference, strict=True
    ):
        diff = (actual.float() - expected.float()).abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2, msg=f"{name} {label}")
        print(f"{name} {label} max_abs_error={diff:.5g}", flush=True)

    with torch.no_grad():
        changed = qkv[2].clone()
        changed[:first_end].zero_()
        isolated = attend(qkv[0], qkv[1], changed)
    torch.testing.assert_close(isolated[first_end:], output[first_end:], rtol=0, atol=0)


def measure(name, attend, qkv, grad, warmup, repeats):
    for _ in range(warmup):
        torch.autograd.grad(attend(*qkv), qkv, grad)
    torch.npu.synchronize()
    forward = []
    backward = []
    for _ in range(repeats):
        start = time.perf_counter()
        output = attend(*qkv)
        torch.npu.synchronize()
        midpoint = time.perf_counter()
        torch.autograd.grad(output, qkv, grad)
        torch.npu.synchronize()
        forward.append((midpoint - start) * 1000)
        backward.append((time.perf_counter() - midpoint) * 1000)
    print(
        f"{name} forward_ms={statistics.median(forward):.3f} "
        f"backward_ms={statistics.median(backward):.3f} "
        f"total_ms={statistics.median(f + b for f, b in zip(forward, backward, strict=True)):.3f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument(
        "--left-window", type=int, default=127, help="Number of earlier keys to keep"
    )
    parser.add_argument(
        "--bucket-widths", type=int, nargs="+", default=(64, 128, 256, 512, 1024, 2048)
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    meta = json.loads(args.metadata.read_text())
    ends, scale = meta["ends"], meta["scale"]
    lengths = [end - start for start, end in pairwise([0, *ends])]
    widths = sorted(set(args.bucket_widths))
    if not max(lengths) <= max(widths) <= 2048:
        parser.error("bucket widths must cover the longest document and not exceed 2048")
    device = torch.device("npu")
    dtype = getattr(torch, meta["dtype"])
    torch.manual_seed(0)
    qkv = tuple(
        torch.empty_strided(shape, stride, device=device, dtype=dtype).normal_().requires_grad_()
        for shape, stride in zip(meta["shape"], meta["stride"], strict=True)
    )
    grad = torch.randn_like(qkv[0])
    print(
        f"documents={len(lengths)} tokens={ends[-1]} "
        f"doc_lengths={min(lengths)}/{statistics.median(lengths)}/{max(lengths)} "
        f"Q/K/V shapes={meta['shape']} strides={meta['stride']}",
        flush=True,
    )
    for name, window in (("full", -1), ("window", args.left_window)):
        span = (window, 0) if window >= 0 else (-1, -1)
        mask = causal_attention_mask(max(lengths), max(lengths), device, span)

        def packed(q, k, v, mask=mask):
            return torch_npu.npu_fusion_attention(
                q,
                k,
                v,
                q.shape[1],
                "TND",
                scale=scale,
                atten_mask=mask,
                sparse_mode=0,
                actual_seq_qlen=ends,
                actual_seq_kvlen=ends,
            )[0]

        start = time.perf_counter()
        grouped, padding, batches = grouped_attention(ends, widths, device, scale, window)
        torch.npu.synchronize()
        print(
            f"{name} groups={batches} padded_token_ratio={padding:.3f} "
            f"group_setup_ms={(time.perf_counter() - start) * 1000:.3f}",
            flush=True,
        )
        packed_out = packed(*qkv)
        reference = (packed_out.detach(), *torch.autograd.grad(packed_out, qkv, grad))
        check(f"{name} grouped", grouped, qkv, grad, reference, ends[0])
        measure(f"{name} packed", packed, qkv, grad, args.warmup, args.repeats)
        measure(f"{name} grouped", grouped, qkv, grad, args.warmup, args.repeats)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--capture"]:
        capture(Path(sys.argv[2]), sys.argv[3:])
    else:
        main()
