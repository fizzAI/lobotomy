#!/usr/bin/env python3
"""Run the workspace's formatter, linter, and type checker.

    uv run python tools/lint.py            # verify: formatting, lint rules, types
    uv run python tools/lint.py --fix      # apply the formatter and safe lint fixes

Each tool runs over the whole workspace from the repository root, so a change in one
package is held to the same standard as a change in another. All three run before the
summary is printed: a formatting failure should not hide the type errors behind it.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Result:
    name: str
    returncode: int
    seconds: float

    @property
    def status(self) -> str:
        return "passed" if self.returncode == 0 else "FAILED"


def require(tool: str) -> None:
    if shutil.which(tool) is None:
        raise SystemExit(
            f"error: '{tool}' is not installed; run 'uv sync' to install the dev group"
        )


def run(name: str, command: Sequence[str]) -> Result:
    print(f"\n$ {' '.join(command)}", flush=True)
    started = time.monotonic()
    completed = subprocess.run(command, cwd=ROOT, check=False)  # noqa: S603
    return Result(name=name, returncode=completed.returncode, seconds=time.monotonic() - started)


def commands(fix: bool) -> list[tuple[str, list[str]]]:
    if fix:
        return [
            ("ruff format", ["ruff", "format", "."]),
            ("ruff check", ["ruff", "check", "--fix", "."]),
            ("pyrefly", ["pyrefly", "check"]),
        ]
    return [
        ("ruff format", ["ruff", "format", "--check", "."]),
        ("ruff check", ["ruff", "check", "."]),
        ("pyrefly", ["pyrefly", "check"]),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="apply the formatter and ruff's safe fixes instead of checking",
    )
    args = parser.parse_args(argv)

    for tool in ("ruff", "pyrefly"):
        require(tool)

    started = time.monotonic()
    results = [run(name, command) for name, command in commands(args.fix)]
    total = time.monotonic() - started

    print(f"\n{'check':<16} {'status':<8} {'seconds':>8}")
    for result in results:
        print(f"{result.name:<16} {result.status:<8} {result.seconds:>8.1f}")

    failed = [result.name for result in results if result.returncode != 0]
    if failed:
        print(
            f"\n{len(failed)} of {len(results)} checks failed in {total:.1f}s: {', '.join(failed)}"
        )
        return 1
    print(f"\nall {len(results)} checks passed in {total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
