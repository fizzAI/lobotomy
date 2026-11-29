"""Summarize the kernel table in a hyper_mix benchmark profile log."""

import re
import sys
from collections import defaultdict
from pathlib import Path

LINE = re.compile(r"^\s*([0-9.]+) ms\s+(\d+)\s+(.*)$")


def category(name: str) -> str:
    lowered = name.lower()
    if "flex_attention" in lowered:
        return "flex_attention"
    if "fused_rms_norm" in lowered:
        return "rms_norm"
    if "rms_norm" in lowered:
        return "rms_norm_other"
    if "postmix" in lowered:
        return "postmix"
    if "expand_queries" in lowered:
        return "expand_queries"
    if "_identity_read" in lowered:
        return "identity_read"
    if "update_" in lowered:
        return "stream_update"
    if "_scaled_mm" in lowered:
        return "fp8_scaled_mm"
    if "nvjet" in lowered or "cutlass" in lowered or "gemm" in lowered:
        return "gemm"
    if "elementwise_kernel" in lowered or "vectorized_elementwise" in lowered:
        return "elementwise"
    if "direct_copy" in lowered or "copy_kernel" in lowered:
        return "copy"
    if "sigmoid" in lowered:
        return "sigmoid"
    if "abs_max" in lowered or "silu" in lowered or "rsqrt" in lowered:
        return "pointwise_math"
    if "cat" in lowered or "split" in lowered or "unbind" in lowered:
        return "layout"
    return "other"


def main(path: str) -> None:
    totals = defaultdict(lambda: [0.0, 0])
    rows = []
    in_table = False
    with Path(path).open() as handle:
        for line in handle:
            if "GPU kernels by total time" in line:
                in_table = True
                continue
            if not in_table:
                continue
            match = LINE.match(line)
            if not match:
                if rows:
                    break
                continue
            elapsed, count, name = float(match.group(1)), int(match.group(2)), match.group(3)
            rows.append((elapsed, count, name))
            total = totals[category(name)]
            total[0] += elapsed
            total[1] += count
    print(f"{'category':22s} {'ms':>10s} {'calls':>7s} {'share':>7s}")
    grand = sum(value[0] for value in totals.values())
    for name, (elapsed, count) in sorted(totals.items(), key=lambda item: -item[1][0]):
        print(f"{name:22s} {elapsed:10.3f} {count:7d} {elapsed / grand:7.2%}")
    print(f"{'total':22s} {grand:10.3f}")
    print()
    for elapsed, count, name in rows:
        print(f"{elapsed:9.3f} {count:6d} {name[:150]}")


if __name__ == "__main__":
    main(sys.argv[1])
