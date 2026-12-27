#!/usr/bin/env python3
"""Build Ascend C device kernels on an Ascend host.

Each ``.asc`` source under ``libs/modeling/csrc/ascendc`` is compiled and linked with
``bisheng`` into one shared library, ``build/ascendc/_lobotomy_ascendc.so`` by default.
The host launch functions are plain C symbols using the triple-chevron launch ABI, so
they can be called from the Python loader or linked into the C++/ACLNN extension.
"""

from __future__ import annotations

import argparse
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = ROOT / "libs" / "modeling" / "csrc" / "ascendc"
DEFAULT_OUTPUT = ROOT / "build" / "ascendc" / "_lobotomy_ascendc.so"
_CANN_ARCH_NAMES = {"aarch64": "aarch64-linux", "x86_64": "x86_64-linux"}
_SOC_ARCH_PREFIXES = (
    (("Ascend910B", "Ascend910_93"), "dav-2201"),
    (("Ascend950",), "dav-3510"),
)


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


def _find_bisheng(cann_base: Path) -> str:
    root = cann_base.parent if cann_base.name.endswith("-linux") else cann_base
    candidates = [
        os.environ.get("BISHENG_REAL_PATH"),
        shutil.which("bisheng"),
        str(root / "bin" / "bisheng"),
        str(root / "tools" / "bisheng_compiler" / "bin" / "bisheng"),
        str(cann_base / "ccec_compiler" / "bin" / "bisheng"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.is_file():
            return str(path)
    raise SystemExit("bisheng was not found. Source the CANN environment or set ASCEND_HOME_PATH.")


def _default_arch() -> str:
    configured = os.environ.get("ASCEND_NPU_ARCH")
    if configured:
        return configured
    try:
        import torch
        import torch_npu  # noqa: F401

        npu = getattr(torch, "npu")  # noqa: B009
        if npu.is_available():
            name = npu.get_device_name(0)
            for prefixes, arch in _SOC_ARCH_PREFIXES:
                if name.startswith(prefixes):
                    return arch
    except (ImportError, AttributeError, RuntimeError):
        pass
    return "dav-2201"


def build_command(
    *,
    source_dir: Path,
    output: Path,
    compiler: str,
    arch: str,
    cann_base: Path,
) -> list[str]:
    sources = sorted(source_dir.glob("*.asc"))
    if not sources:
        raise SystemExit(f"No Ascend C sources found under {source_dir}")
    root = cann_base.parent if cann_base.name.endswith("-linux") else cann_base
    command = [
        compiler,
        "-x",
        "asc",
        f"--npu-arch={arch}",
        "-O2",
        "-fPIC",
        "-shared",
        "-Wno-ignored-attributes",
    ]
    for library_dir in (root / "lib64", cann_base / "lib64"):
        if library_dir.is_dir():
            command.append(f"-L{library_dir}")
            command.append(f"-Wl,-rpath,{library_dir}")
    command.extend(str(source) for source in sources)
    command.extend(["-o", str(output)])
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--compiler", default=None)
    parser.add_argument("--arch", default=None, help="NPU architecture, e.g. dav-2201 or dav-3510")
    parser.add_argument("--check", action="store_true", help="print the build configuration")
    parser.add_argument("--verbose", action="store_true", help="print the compiler command")
    args = parser.parse_args(argv)

    cann_base = _cann_base()
    if args.compiler is not None:
        compiler = shutil.which(args.compiler)
        if compiler is None:
            raise SystemExit(f"Ascend C compiler {args.compiler!r} was not found in PATH.")
    else:
        compiler = _find_bisheng(cann_base)
    arch = args.arch or _default_arch()
    output = args.output if args.output.is_absolute() else Path.cwd() / args.output
    command = build_command(
        source_dir=args.source_dir.resolve(),
        output=output,
        compiler=compiler,
        arch=arch,
        cann_base=cann_base,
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
        raise SystemExit(f"Ascend C kernel build failed with exit code {exc.returncode}.") from exc
    temporary.replace(output)
    print(f"Built {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
