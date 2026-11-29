#!/usr/bin/env python3
"""Run every test suite in the workspace, one pytest process per package.

    uv run python tools/run_tests.py                    # fast lane: no GPU, network, or slow tests
    uv run python tools/run_tests.py --suite modeling
    uv run python tools/run_tests.py -m "not slow"      # include GPU and network tests
    uv run python tools/run_tests.py -n 4 --empty-cache # 4 workers per suite, bounded device memory

Why a process per suite
-----------------------
Each package owns its own ``tests`` directory, and most of them declare a
``tests/__init__.py`` (``libs/cli``, ``libs/data``, ``libs/eval``, ``libs/modeling``,
``libs/runtime``, ``libs/train``, ``libs/experiments``, ``apps/pretrain``). They all claim
the Python module name ``tests``, so collecting them into one session fails during import,
before any test runs. The fixtures they share live in the root ``conftest.py``.

Separate processes also bound cost. These tests build real models; a single long-lived
process accumulates every one of them, which is enough to exhaust a laptop. A fresh process
per suite releases all of it, and a crash in one suite (a native fault in a kernel, say)
cannot take the rest of the run with it.

Disk
----
The checkpoint and conversion suites write real multi-gigabyte model files under ``tmp_path``,
and pytest keeps the three most recent runs. This command refuses to start unless the
temporary directory has enough room, because a suite that runs out of space fails in ways
that look like bugs in the code. Reclaim scratch from earlier runs with
``rm -rf "${TMPDIR:-/tmp}/pytest-of-$USER"``.
"""

from __future__ import annotations

import argparse
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT = Path(__file__).resolve().parents[1]

#: Excluded by default. ``gpu`` covers CUDA and Apple MPS alike, so the default lane is
#: CPU-only on any machine: it collects quickly, never needs a device, and its peak memory
#: stays low enough to run something else at the same time.
DEFAULT_MARKER = "not gpu and not slow and not network"

#: Exit code pytest uses when nothing was collected, which the default marker causes on
#: purpose for a suite with no CPU-only tests. It is not a failure.
PYTEST_NO_TESTS_COLLECTED = 5

#: Free space required in the temporary directory before starting.
#: The checkpoint and conversion suites write real model files under ``tmp_path``; one run
#: of ``libs/cli/tests`` peaks above 1.5 GB, and pytest keeps the three most recent runs.
#: Running out of space partway through produces failures that look like code bugs (a child
#: process dying on ``FileNotFoundError: No usable temporary directory``), so check up front.
MIN_FREE_BYTES = 4 * 1024**3

#: ``ru_maxrss`` is reported in bytes on macOS and kibibytes on Linux.
_RSS_SCALE = 1 if sys.platform == "darwin" else 1024


def peak_child_rss() -> int:
    """High-water mark of resident memory across every child waited for so far.

    This is a running maximum, not a per-process sample, so a suite's value only moves
    when that suite sets a new record. That is the useful signal here: it tells you which
    suite is worth gigabytes of memory, which is what matters on a machine without room
    to swap.
    """
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * _RSS_SCALE


def check_free_space(min_free: int, force: bool) -> None:
    usage = shutil.disk_usage(tempfile.gettempdir())
    print(
        f"free space in {tempfile.gettempdir()}: "
        f"{usage.free / 1024**3:.1f} GiB "
        f"({usage.total / 1024**3:.0f} GiB volume)"
    )
    if usage.free >= min_free:
        return
    message = (
        f"less than {min_free / 1024**3:.0f} GiB free; the checkpoint suites will likely run "
        f"out of space and report failures that are not real. Delete "
        f"{tempfile.gettempdir()}/pytest-of-$USER to reclaim scratch from previous runs"
    )
    if force:
        print(f"warning: {message}", file=sys.stderr)
    else:
        raise SystemExit(f"error: {message}\n(or pass --force)")


def discover_suites() -> list[Path]:
    """Every test suite in the workspace, base packages first, then applications."""
    suites = [ROOT / "tests"]
    for group in ("libs", "apps"):
        for package in sorted((ROOT / group).iterdir()):
            tests = package / "tests"
            if tests.is_dir():
                suites.append(tests)
    return suites


@dataclass
class Result:
    suite: str
    returncode: int
    seconds: float
    peak_rss: int = 0

    @property
    def status(self) -> str:
        if self.returncode == 0:
            return "passed"
        if self.returncode == PYTEST_NO_TESTS_COLLECTED:
            return "empty"
        return "FAILED"


def build_command(
    suite: Path,
    marker: str,
    workers: int,
    empty_cache: bool,
    extra: Sequence[str],
) -> list[str]:
    command = [sys.executable, "-m", "pytest", str(suite.relative_to(ROOT)), "-m", marker]
    if workers > 1:
        command += ["-n", str(workers), "--dist", "worksteal"]
    if empty_cache:
        command.append("--empty-cache-after-test")
    command += list(extra)
    return command


def run_suite(
    suite: Path,
    marker: str,
    workers: int,
    empty_cache: bool,
    extra: Sequence[str],
    dry_run: bool,
) -> Result | None:
    command = build_command(suite, marker, workers, empty_cache, extra)
    print(f"\n$ {' '.join(shlex.quote(part) for part in command)}", flush=True)
    if dry_run:
        return None

    started = time.monotonic()
    completed = subprocess.run(command, cwd=ROOT, check=False)  # noqa: S603
    return Result(
        suite=str(suite.relative_to(ROOT)),
        returncode=completed.returncode,
        seconds=time.monotonic() - started,
        peak_rss=peak_child_rss(),
    )


def select_suites(patterns: Sequence[str]) -> list[Path]:
    suites = discover_suites()
    if not patterns:
        return suites
    selected = [s for s in suites if any(p in str(s.relative_to(ROOT)) for p in patterns)]
    if not selected:
        available = ", ".join(str(s.relative_to(ROOT)) for s in suites)
        raise SystemExit(f"no suite matches {list(patterns)}; available: {available}")
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-m",
        "--marker",
        default=DEFAULT_MARKER,
        help=f"pytest marker expression (default: '{DEFAULT_MARKER}')",
    )
    parser.add_argument(
        "-n",
        "--workers",
        type=int,
        default=1,
        help=(
            "xdist workers per suite (default: 1). Each worker imports torch and holds its "
            "own device context, so memory scales with this number; keep it under the "
            "count of physical cores divided by however much headroom the device has."
        ),
    )
    parser.add_argument(
        "--empty-cache",
        action="store_true",
        help="ask the caching allocator to return freed blocks to the driver after each test",
    )
    parser.add_argument(
        "--min-free",
        type=float,
        default=MIN_FREE_BYTES / 1024**3,
        metavar="GIB",
        help="refuse to start unless the temporary directory has this much free (default: 4)",
    )
    parser.add_argument(
        "--force", action="store_true", help="run even if the free-space check fails"
    )
    parser.add_argument(
        "--suite",
        action="append",
        default=[],
        metavar="SUBSTR",
        help="only run suites whose path contains SUBSTR (repeatable)",
    )
    parser.add_argument(
        "--list", action="store_true", help="print the suites that would run and exit"
    )
    parser.add_argument(
        "-x", "--exitfirst", action="store_true", help="stop after the first failure"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print commands without running them"
    )
    parser.add_argument(
        "pytest_args",
        nargs=argparse.REMAINDER,
        help="anything after '--' is passed through to each pytest invocation",
    )
    args = parser.parse_args(argv)

    if args.list:
        for suite in select_suites(args.suite):
            print(suite.relative_to(ROOT))
        return 0

    check_free_space(int(args.min_free * 1024**3), force=args.force)

    extra = [a for a in args.pytest_args if a != "--"]
    suites = select_suites(args.suite)
    started = time.monotonic()
    results: list[Result] = []

    for suite in suites:
        result = run_suite(
            suite,
            marker=args.marker,
            workers=args.workers,
            empty_cache=args.empty_cache,
            extra=extra,
            dry_run=args.dry_run,
        )
        if result is None:
            continue
        results.append(result)
        print(f"-> {result.suite}: {result.status} ({result.seconds:.1f}s)", flush=True)
        if result.returncode not in (0, PYTEST_NO_TESTS_COLLECTED) and args.exitfirst:
            break

    if args.dry_run:
        return 0

    total = time.monotonic() - started
    failed = [r for r in results if r.status == "FAILED"]
    empty = [r for r in results if r.status == "empty"]

    print(f"\n{'suite':<28} {'status':<8} {'high-water':>10}  seconds")
    high_water = 0
    for result in results:
        high_water = max(high_water, result.peak_rss)
        print(
            f"{result.suite:<28} {result.status:<8} "
            f"{result.peak_rss / 1024**3:>8.1f}G  {result.seconds:.1f}"
        )
    print(f"\npeak resident memory across the run: {high_water / 1024**3:.1f} GiB")
    summary = f"{len(results) - len(failed) - len(empty)}/{len(results)} suites passed"
    if empty:
        summary += f", {len(empty)} had no tests matching '{args.marker}'"
    print(f"\n{summary} in {total:.1f}s")
    if failed:
        print("failed: " + ", ".join(r.suite for r in failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
