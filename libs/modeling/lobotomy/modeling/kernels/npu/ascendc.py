"""Load and expose the optional Ascend C kernel library.

Ascend C sources live under ``libs/modeling/csrc/ascendc`` and are compiled on the host
with ``python tools/build_ascendc.py``. Set ``LOBOTOMY_ASCENDC_LIBRARY`` to load a
different build.
"""

from __future__ import annotations

import ctypes
import os
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from lobotomy.runtime.accelerator import resolve

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "ascendc_add_f32",
    "ascendc_eigh_cube_round",
    "ascendc_eigh_solve_blocks",
    "ascendc_library_path",
    "has_ascendc_kernels",
    "load_ascendc_kernels",
    "make_ascendc_eigh_cube_round_solver",
    "make_ascendc_eigh_solver",
]

_LIBRARY_FILENAME = "_lobotomy_ascendc.so"
_EIGH_BLOCK = 16
_EIGH_M = 32
_EIGH_MAX_TILE = 512


def _repository_root() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "libs").is_dir():
            return parent
    return None


def ascendc_library_path() -> Path | None:
    """Return the built Ascend C library path, or ``None`` when it is absent."""
    candidates: list[Path] = []
    override = os.environ.get("LOBOTOMY_ASCENDC_LIBRARY")
    if override:
        candidates.append(Path(override).expanduser())
    root = _repository_root()
    if root is not None:
        candidates.append(root / "build" / "ascendc" / _LIBRARY_FILENAME)
    candidates.append(Path(__file__).resolve().with_name(_LIBRARY_FILENAME))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def has_ascendc_kernels() -> bool:
    """Whether the compiled Ascend C kernel library is available."""
    return ascendc_library_path() is not None


@cache
def load_ascendc_kernels() -> ctypes.CDLL:
    """Load the Ascend C kernel shared library, raising with build instructions if absent."""
    path = ascendc_library_path()
    if path is None:
        raise ImportError(
            "The Ascend C kernel library is not built. Run `python tools/build_ascendc.py` "
            "on an Ascend host with CANN installed."
        )
    return ctypes.CDLL(str(path))


@cache
def _stream_getters():
    try:
        import torch_npu

        get_raw = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)  # noqa: SLF001
        if get_raw is not None:
            return get_raw, None
    except ImportError:
        pass
    module = resolve("npu").module

    def get_stream(device: torch.device) -> int:
        return int(module.current_stream(device).npu_stream)

    return None, get_stream


def _current_stream_ptr(device: torch.device) -> int:
    """Return the raw current NPU stream after flushing pending task-queue work.

    torch-npu queues launches from PyTorch and Triton through a host task queue, while
    ctypes Ascend C launches go directly to the stream. Reading the raw stream through
    ``_npu_getCurrentRawStream`` flushes that queue first so the direct launch observes
    all previously queued work in order.
    """
    get_raw, fallback = _stream_getters()
    if get_raw is not None:
        index = device.index
        if index is None:
            index = resolve("npu").module.current_device()
        return int(get_raw(index))
    if fallback is None:
        raise RuntimeError("no NPU stream getter is available")
    return fallback(device)


@cache
def _add_launcher() -> Callable[..., None]:
    library = load_ascendc_kernels()
    function = library.launch_ascendc_add
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


def ascendc_add_f32(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Example Ascend C kernel call used to validate the build and launch path."""
    if self.device.type != "npu" or other.device.type != "npu":
        raise ValueError("ascendc_add_f32 expects NPU tensors")
    if self.device != other.device:
        raise ValueError("ascendc_add_f32 expects tensors on the same NPU")
    if self.dtype != torch.float32 or other.dtype != torch.float32:
        raise ValueError("ascendc_add_f32 expects float32 tensors")
    if self.shape != other.shape:
        raise ValueError("ascendc_add_f32 expects tensors with the same shape")
    if not self.is_contiguous() or not other.is_contiguous():
        raise ValueError("ascendc_add_f32 expects contiguous tensors")
    out = torch.empty_like(self)
    stream = _current_stream_ptr(self.device)
    _add_launcher()(
        self.data_ptr(),
        other.data_ptr(),
        out.data_ptr(),
        self.numel(),
        1,
        ctypes.c_void_p(stream),
    )
    return out


@cache
def _eigh_tables(device: torch.device) -> tuple[torch.Tensor, ...]:
    """Precompute the 32x32 Jacobi round schedule and gather offsets on ``device``."""
    m = _EIGH_M
    idx = torch.arange(m, dtype=torch.int64)
    n = m - 1
    partner_bases: list[torch.Tensor] = []
    partner_bytes: list[torch.Tensor] = []
    orientations: list[torch.Tensor] = []
    for r in range(n):
        partner = (2 * r - idx + 2 * n) % n
        partner = torch.where(idx == r, torch.full_like(partner, m - 1), partner)
        partner = torch.where(idx == m - 1, torch.full_like(partner, r), partner)
        partner_bases.append((partner * m * 4).to(torch.int32))
        partner_bytes.append((partner * 4).to(torch.int32))
        orientations.append(torch.where(idx < partner, 1.0, -1.0).to(torch.float32))

    row_base = (idx * m * 4).to(torch.int32)
    row_select = (idx[:, None].expand(m, m) * 4).to(torch.int32)
    col_base = ((torch.zeros(m, dtype=torch.int64)[:, None] + idx[None, :]) * 4).to(torch.int32)
    diag_off = ((idx * m + idx) * 4).to(torch.int32)
    tensors = (
        torch.stack(partner_bases),
        torch.stack(partner_bytes),
        torch.stack(orientations),
        row_select,
        row_base,
        col_base,
        diag_off,
    )
    return tuple(tensor.contiguous().to(device=device) for tensor in tensors)


@cache
def _eigh_launcher() -> Callable[..., None]:
    library = load_ascendc_kernels()
    function = getattr(library, "launch_ascendc_eigh_solve_blocks", None)
    if function is None:
        raise ImportError(
            "The Ascend C kernel library does not contain the eigensolver kernel. "
            "Rebuild it with `python tools/build_ascendc.py`."
        )
    function.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int32] * 5 + [ctypes.c_void_p]
    function.restype = None
    return function


def _require_eigh_library_function(name: str):
    library = load_ascendc_kernels()
    function = getattr(library, name, None)
    if function is None:
        raise ImportError(
            f"The Ascend C kernel library does not contain {name}. "
            "Rebuild it with `python tools/build_ascendc.py`."
        )
    return function


def _validate_eigh_inputs(
    matrix: torch.Tensor,
    rotations: torch.Tensor,
    rotations_t: torch.Tensor,
    nb: int,
    p_blocks: int,
    inner_sweeps: int,
) -> None:
    if matrix.device.type != "npu" or rotations.device.type != "npu":
        raise ValueError("ascendc_eigh_solve_blocks expects NPU tensors")
    if matrix.device != rotations.device or rotations.device != rotations_t.device:
        raise ValueError("ascendc_eigh_solve_blocks expects tensors on the same NPU")
    if (
        matrix.dtype != torch.float32
        or rotations.dtype != torch.float32
        or rotations_t.dtype != torch.float32
    ):
        raise ValueError("ascendc_eigh_solve_blocks expects float32 tensors")
    if (
        not matrix.is_contiguous()
        or not rotations.is_contiguous()
        or not rotations_t.is_contiguous()
    ):
        raise ValueError("ascendc_eigh_solve_blocks expects contiguous tensors")
    if nb != p_blocks * _EIGH_BLOCK:
        raise ValueError(f"nb must equal p_blocks * {_EIGH_BLOCK}")
    if p_blocks < 2 or p_blocks % 2:
        raise ValueError("p_blocks must be an even integer of at least 2")
    if matrix.shape != (nb, nb):
        raise ValueError(f"matrix must have shape ({nb}, {nb}), got {tuple(matrix.shape)}")
    expected_rotations = (p_blocks // 2, _EIGH_M, _EIGH_M)
    if tuple(rotations.shape) != expected_rotations:
        raise ValueError(
            f"rotations must have shape {expected_rotations}, got {tuple(rotations.shape)}"
        )
    if tuple(rotations_t.shape) != expected_rotations:
        raise ValueError(
            f"rotations_t must have shape {expected_rotations}, got {tuple(rotations_t.shape)}"
        )
    if inner_sweeps < 1:
        raise ValueError("inner_sweeps must be positive")


def make_ascendc_eigh_solver(
    matrix: torch.Tensor,
    rotations: torch.Tensor,
    rotations_t: torch.Tensor,
    nb: int,
    p_blocks: int,
    inner_sweeps: int = 1,
):
    """Prepare a callable that launches one round of the blocked Jacobi tile solver.

    The tensor pointers, schedule tables, and ctypes signature are resolved once so the
    caller's per-round loop only pays for the stream fetch and kernel launch.
    """
    _validate_eigh_inputs(matrix, rotations, rotations_t, nb, p_blocks, inner_sweeps)
    device = matrix.device
    tables = _eigh_tables(device)
    matrix_ptr = matrix.data_ptr()
    rotations_ptr = rotations.data_ptr()
    rotations_t_ptr = rotations_t.data_ptr()
    table_ptrs = tuple(table.data_ptr() for table in tables)
    launcher = _eigh_launcher()
    pairs = p_blocks // 2
    rounds = p_blocks - 1

    def solve(round_index: int) -> None:
        if not 0 <= round_index < rounds:
            raise ValueError("round_index is out of range")
        stream = _current_stream_ptr(device)
        launcher(
            matrix_ptr,
            rotations_ptr,
            rotations_t_ptr,
            *table_ptrs,
            round_index,
            nb,
            p_blocks,
            inner_sweeps,
            pairs,
            ctypes.c_void_p(stream),
        )

    return solve


def ascendc_eigh_solve_blocks(
    matrix: torch.Tensor,
    rotations: torch.Tensor,
    rotations_t: torch.Tensor,
    round_index: int,
    nb: int,
    p_blocks: int,
    inner_sweeps: int,
) -> None:
    """Diagonalize the block pairs selected by ``round_index`` into ``rotations``.

    ``matrix`` is the padded ``nb x nb`` symmetric matrix, split into ``p_blocks``
    blocks of 16 rows. ``rotations`` and ``rotations_t`` hold a 32x32 rotation and its
    transpose per pair.
    """
    solve = make_ascendc_eigh_solver(matrix, rotations, rotations_t, nb, p_blocks, inner_sweeps)
    solve(round_index)


@cache
def _eigh_orth_constants(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    eye = torch.eye(_EIGH_M, dtype=torch.float32) * 1.5
    neg = torch.eye(_EIGH_M, dtype=torch.float32) * -0.5
    return eye.contiguous().to(device), neg.contiguous().to(device)


@cache
def _eigh_cube_launcher() -> Callable[..., None]:
    function = _require_eigh_library_function("launch_ascendc_eigh_cube_round")
    function.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int32] * 7 + [ctypes.c_void_p]
    function.restype = None
    return function


def _validate_eigh_tile(nb: int, tile: int) -> None:
    if tile <= 0 or tile > _EIGH_MAX_TILE or tile % 16:
        raise ValueError("tile must be a positive multiple of 16 no larger than 512")
    if nb % tile:
        raise ValueError("tile must divide the padded matrix width")


def make_ascendc_eigh_cube_round_solver(
    matrix: torch.Tensor,
    vt: torch.Tensor,
    rotations: torch.Tensor,
    rotations_t: torch.Tensor,
    scratch_g: torch.Tensor,
    scratch_gn: torch.Tensor,
    nb: int,
    p_blocks: int,
    row_tile: int,
    col_tile: int,
):
    """Prepare the fused Cube round kernel for orthonormalize/right/left phases."""
    if any(
        t.device.type != "npu" for t in (matrix, vt, rotations, rotations_t, scratch_g, scratch_gn)
    ):
        raise ValueError("Ascend C eigensolver kernels expect NPU tensors")
    if any(
        t.device != matrix.device or t.dtype != torch.float32 or not t.is_contiguous()
        for t in (vt, rotations, rotations_t, scratch_g, scratch_gn)
    ):
        raise ValueError("Ascend C eigensolver kernels expect matching contiguous float32 tensors")
    if vt.shape != matrix.shape:
        raise ValueError("vt must have the same shape as matrix")
    if nb != p_blocks * _EIGH_BLOCK:
        raise ValueError(f"nb must equal p_blocks * {_EIGH_BLOCK}")
    if p_blocks < 2 or p_blocks % 2:
        raise ValueError("p_blocks must be an even integer of at least 2")
    if matrix.shape != (nb, nb):
        raise ValueError(f"matrix must have shape ({nb}, {nb}), got {tuple(matrix.shape)}")
    pairs = p_blocks // 2
    expected = (pairs, _EIGH_M, _EIGH_M)
    if any(tuple(t.shape) != expected for t in (rotations, rotations_t, scratch_g, scratch_gn)):
        raise ValueError(f"rotation tensors must have shape {expected}")
    _validate_eigh_tile(nb, row_tile)
    _validate_eigh_tile(nb, col_tile)
    device = matrix.device
    i15, ineg05 = _eigh_orth_constants(device)
    launcher = _eigh_cube_launcher()
    pointers = (
        matrix.data_ptr(),
        vt.data_ptr(),
        rotations.data_ptr(),
        rotations_t.data_ptr(),
        scratch_g.data_ptr(),
        scratch_gn.data_ptr(),
        i15.data_ptr(),
        ineg05.data_ptr(),
    )
    row_tiles = nb // row_tile
    col_tiles = nb // col_tile
    rounds = p_blocks - 1

    def cube_round(round_index: int) -> None:
        if not 0 <= round_index < rounds:
            raise ValueError("round_index is out of range")
        stream = _current_stream_ptr(device)
        launcher(
            *pointers,
            round_index,
            nb,
            p_blocks,
            row_tile,
            row_tiles,
            col_tile,
            col_tiles,
            ctypes.c_void_p(stream),
        )

    return cube_round


def ascendc_eigh_cube_round(
    matrix: torch.Tensor,
    vt: torch.Tensor,
    rotations: torch.Tensor,
    rotations_t: torch.Tensor,
    scratch_g: torch.Tensor,
    scratch_gn: torch.Tensor,
    round_index: int,
    nb: int,
    p_blocks: int,
    row_tile: int,
    col_tile: int,
) -> None:
    """Run the fused orthonormalize/right-apply/left-apply Cube round."""
    make_ascendc_eigh_cube_round_solver(
        matrix,
        vt,
        rotations,
        rotations_t,
        scratch_g,
        scratch_gn,
        nb,
        p_blocks,
        row_tile,
        col_tile,
    )(round_index)
