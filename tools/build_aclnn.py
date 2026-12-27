#!/usr/bin/env python3
"""Build the C++/ACLNN torch extension on an Ascend host.

The extension links PyTorch, torch-npu, and CANN's ACLNN libraries and is written to
``build/aclnn/_lobotomy_aclnn.so`` by default. It is intentionally built on the target
host rather than shipped in wheels because torch-npu and CANN binaries are platform and
version specific.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = ROOT / "libs" / "modeling" / "csrc" / "aclnn"
DEFAULT_OUTPUT = ROOT / "build" / "aclnn" / "_lobotomy_aclnn.so"
EXTENSION_NAME = "_lobotomy_aclnn"
_CANN_ARCH_NAMES = {"aarch64": "aarch64-linux", "x86_64": "x86_64-linux"}


def _cann_base() -> Path:
    candidates = [
        os.environ.get("ASCEND_HOME_PATH"),
        os.environ.get("ASCEND_TOOLKIT_HOME"),
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
    ]
    candidates.extend(str(path) for path in sorted(Path("/usr/local/Ascend").glob("cann-*")))
    arch_name = _CANN_ARCH_NAMES.get(platform.machine())
    for raw in candidates:
        if not raw:
            continue
        root = Path(raw).expanduser()
        if root.exists():
            root = root.resolve()
        bases = [root / arch_name, root] if arch_name else [root]
        for base in bases:
            if (base / "include" / "acl" / "acl_base.h").is_file() and (
                base / "lib64" / "libascendcl.so"
            ).exists():
                return base
    raise SystemExit(
        "Could not find the CANN toolkit. Source your Ascend environment "
        "(for example /usr/local/Ascend/ascend-toolkit/set_env.sh) or set ASCEND_HOME_PATH."
    )


def _package_dir(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit(f"Python package {name!r} is not installed.")
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def _torch_abi() -> int:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is not installed.") from exc
    return int(torch._C._GLIBCXX_USE_CXX11_ABI)  # noqa: SLF001


def build_command(
    *,
    source_dir: Path,
    output: Path,
    compiler: str,
) -> list[str]:
    cann_base = _cann_base()
    torch_dir = _package_dir("torch")
    torch_npu_dir = _package_dir("torch_npu")
    python_include = Path(sysconfig.get_path("include"))
    include_dirs = [
        python_include,
        torch_dir / "include",
        torch_dir / "include" / "torch" / "csrc" / "api" / "include",
        torch_npu_dir / "include",
        torch_npu_dir / "include" / "third_party" / "op-plugin",
        cann_base / "include",
        cann_base / "include" / "aclnnop",
    ]
    library_dirs = [torch_dir / "lib", torch_npu_dir / "lib", cann_base / "lib64"]
    sources = sorted(source_dir.glob("*.cpp"))
    if not sources:
        raise SystemExit(f"No C++ sources found under {source_dir}")
    command = [
        compiler,
        "-std=c++20",
        "-O2",
        "-fPIC",
        "-shared",
        f"-D_GLIBCXX_USE_CXX11_ABI={_torch_abi()}",
        f"-DTORCH_EXTENSION_NAME={EXTENSION_NAME}",
    ]
    command.extend(f"-I{include_dir}" for include_dir in include_dirs if include_dir.is_dir())
    command.extend(str(source) for source in sources)
    for library_dir in library_dirs:
        if library_dir.is_dir():
            command.append(f"-L{library_dir}")
            command.append(f"-Wl,-rpath,{library_dir}")
    command.extend(
        [
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_python",
            "-lc10",
            "-ltorch_npu",
            "-lopapi",
            "-lnnopbase",
            "-lascendcl",
            "-o",
            str(output),
        ]
    )
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--compiler", default=os.environ.get("CXX", "g++"))
    parser.add_argument("--check", action="store_true", help="print the build configuration")
    parser.add_argument("--verbose", action="store_true", help="print the compiler command")
    args = parser.parse_args(argv)

    compiler = shutil.which(args.compiler)
    if compiler is None:
        raise SystemExit(f"C++ compiler {args.compiler!r} was not found in PATH.")
    output = args.output if args.output.is_absolute() else Path.cwd() / args.output
    command = build_command(
        source_dir=args.source_dir.resolve(),
        output=output,
        compiler=compiler,
    )
    if args.check:
        print(shlex.join(command))
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    command[-1] = str(temporary)
    if args.verbose:
        print(shlex.join(command), flush=True)
    try:
        subprocess.run(command, check=True)  # noqa: S603
    except subprocess.CalledProcessError as exc:
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"ACLNN extension build failed with exit code {exc.returncode}.") from exc
    temporary.replace(output)
    print(f"Built {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
