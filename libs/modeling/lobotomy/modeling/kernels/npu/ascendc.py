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
    "ascendc_eigh_fused",
    "ascendc_ihc_backward",
    "ascendc_ihc_forward",
    "ascendc_library_path",
    "ascendc_relu2_backward",
    "ascendc_relu2_forward",
    "ascendc_rms_norm_backward",
    "ascendc_rms_norm_forward",
    "ascendc_stream_update_backward",
    "has_ascendc_kernels",
    "load_ascendc_kernels",
    "make_ascendc_eigh_fused_solver",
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


@torch.compiler.assume_constant_result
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
def _device_core_counts(device: torch.device) -> tuple[int, int]:
    """Return ``(cube_core_num, vector_core_num)`` for ``device``."""
    npu = resolve("npu").module
    props = npu.get_device_properties(device)
    cube = int(props.cube_core_num)
    vector = int(props.vector_core_num)
    if cube < 1 or vector < 1:
        raise RuntimeError(f"Invalid NPU core counts for {device}: cube={cube}, vector={vector}")
    return cube, vector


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
    col_base = (idx[None, :].expand(m, m) * 4).to(torch.int32)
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
    function = _require_library_function("launch_ascendc_eigh_fused")
    function.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_int32] * 9 + [ctypes.c_void_p]
    function.restype = None
    return function


def _require_library_function(name: str):
    library = load_ascendc_kernels()
    function = getattr(library, name, None)
    if function is None:
        raise ImportError(
            f"The Ascend C kernel library does not contain {name}. "
            "Rebuild it with `python tools/build_ascendc.py`."
        )
    return function


@cache
def _eigh_orth_constants(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    eye = torch.eye(_EIGH_M, dtype=torch.float32) * 1.5
    neg = torch.eye(_EIGH_M, dtype=torch.float32) * -0.5
    return eye.contiguous().to(device), neg.contiguous().to(device)


def _validate_eigh_tile(nb: int, tile: int) -> None:
    if tile <= 0 or tile > _EIGH_MAX_TILE or tile % 16:
        raise ValueError("tile must be a positive multiple of 16 no larger than 512")
    if nb % tile:
        raise ValueError("tile must divide the padded matrix width")


def _validate_eigh_fused_inputs(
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
    inner_sweeps: int,
    sweeps: int,
) -> None:
    tensors = (matrix, vt, rotations, rotations_t, scratch_g, scratch_gn)
    if any(t.device.type != "npu" for t in tensors):
        raise ValueError("Ascend C eigensolver kernels expect NPU tensors")
    if any(
        t.device != matrix.device or t.dtype != torch.float32 or not t.is_contiguous()
        for t in tensors
    ):
        raise ValueError("Ascend C eigensolver kernels expect matching contiguous float32 tensors")
    if nb != p_blocks * _EIGH_BLOCK:
        raise ValueError(f"nb must equal p_blocks * {_EIGH_BLOCK}")
    if p_blocks < 2 or p_blocks % 2:
        raise ValueError("p_blocks must be an even integer of at least 2")
    if matrix.shape != (nb, nb):
        raise ValueError(f"matrix must have shape ({nb}, {nb}), got {tuple(matrix.shape)}")
    if vt.shape != matrix.shape:
        raise ValueError("vt must have the same shape as matrix")
    pairs = p_blocks // 2
    expected = (pairs, _EIGH_M, _EIGH_M)
    if any(tuple(t.shape) != expected for t in (rotations, rotations_t, scratch_g, scratch_gn)):
        raise ValueError(f"rotation tensors must have shape {expected}")
    _validate_eigh_tile(nb, row_tile)
    _validate_eigh_tile(nb, col_tile)
    if inner_sweeps < 1:
        raise ValueError("inner_sweeps must be positive")
    if sweeps < 1:
        raise ValueError("sweeps must be positive")


def make_ascendc_eigh_fused_solver(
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
    inner_sweeps: int,
    sweeps: int,
):
    """Prepare a callable that runs the full fused MIX eigendecomposition kernel.

    All sweeps and block-pair rounds execute inside one MIX kernel launch. The tensor
    pointers, schedule tables, and ctypes signature are resolved once here.
    """
    _validate_eigh_fused_inputs(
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
        inner_sweeps,
        sweeps,
    )
    device = matrix.device
    tables = _eigh_tables(device)
    i15, ineg05 = _eigh_orth_constants(device)
    launcher = _eigh_launcher()
    pointers = (
        matrix.data_ptr(),
        vt.data_ptr(),
        rotations.data_ptr(),
        rotations_t.data_ptr(),
        scratch_g.data_ptr(),
        scratch_gn.data_ptr(),
        i15.data_ptr(),
        ineg05.data_ptr(),
        *(table.data_ptr() for table in tables),
    )
    row_tiles = nb // row_tile
    col_tiles = nb // col_tile
    cube_cores, _ = _device_core_counts(device)

    def run() -> None:
        stream = _current_stream_ptr(device)
        launcher(
            *pointers,
            nb,
            p_blocks,
            inner_sweeps,
            sweeps,
            row_tile,
            row_tiles,
            col_tile,
            col_tiles,
            cube_cores,
            ctypes.c_void_p(stream),
        )

    return run


def ascendc_eigh_fused(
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
    inner_sweeps: int,
    sweeps: int,
) -> None:
    """Run the full fused MIX eigendecomposition kernel."""
    make_ascendc_eigh_fused_solver(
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
        inner_sweeps,
        sweeps,
    )()


@cache
def _ihc_forward_launcher() -> Callable[..., None]:
    function = _require_library_function("launch_ascendc_ihc_forward")
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


@cache
def _ihc_backward_launcher() -> Callable[..., None]:
    function = _require_library_function("launch_ascendc_ihc_backward")
    function.argtypes = [ctypes.c_void_p] * 22 + [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


_IHC_DRAW_SLAB = 32768
_IHC_MAX_K = 4096
_IHC_ROW_BLOCK = 16


def _validate_ihc_common(
    name: str,
    residual: torch.Tensor,
    weights: torch.Tensor,
    read_base: torch.Tensor,
    write_base: torch.Tensor,
    read_scale: torch.Tensor,
    write_scale: torch.Tensor,
) -> tuple[int, int, int]:
    if residual.device.type != "npu":
        raise ValueError(f"{name} expects NPU tensors")
    if residual.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"{name} expects float32 or bfloat16 tensors")
    if residual.ndim < 2:
        raise ValueError(f"{name} expects residual with at least 2 dimensions")
    tensors = (residual, weights, read_base, write_base, read_scale, write_scale)
    if any(t.device != residual.device or t.dtype != residual.dtype for t in tensors):
        raise ValueError(f"{name} expects matching device and dtype tensors")
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError(f"{name} expects contiguous tensors")
    k = residual.shape[-1]
    if k <= 0 or k > _IHC_MAX_K or k % 256:
        raise ValueError(
            f"{name} expects residual width to be a positive multiple of 256 up to {_IHC_MAX_K}"
        )
    rows = residual.numel() // k
    if rows < _IHC_ROW_BLOCK or rows % _IHC_ROW_BLOCK:
        raise ValueError(f"{name} expects row count to be a positive multiple of {_IHC_ROW_BLOCK}")
    if weights.shape != (8, k):
        raise ValueError(f"{name} expects weights with shape (8, {k}), got {tuple(weights.shape)}")
    if (
        read_base.numel() != 4
        or write_base.numel() != 4
        or read_scale.numel() != 1
        or write_scale.numel() != 1
    ):
        raise ValueError(f"{name} expects 4-element bases and 1-element scales")
    return rows, k, k // 4


def ascendc_ihc_forward(
    residual: torch.Tensor,
    weights: torch.Tensor,
    read_base: torch.Tensor,
    write_base: torch.Tensor,
    read_scale: torch.Tensor,
    write_scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused Ascend C identity-HC read forward kernel."""
    rows, k, d = _validate_ihc_common(
        "ascendc_ihc_forward",
        residual,
        weights,
        read_base,
        write_base,
        read_scale,
        write_scale,
    )
    device = residual.device
    cube_cores, _ = _device_core_counts(device)
    mixed = residual.new_empty((*residual.shape[:-1], d))
    write = residual.new_empty((*residual.shape[:-1], 4, 1))
    raw = torch.empty((rows, 16), device=device, dtype=residual.dtype)
    inv = torch.empty((rows,), device=device, dtype=torch.float32)
    launcher = _ihc_forward_launcher()
    stream = _current_stream_ptr(device)
    launcher(
        residual.data_ptr(),
        weights.data_ptr(),
        read_base.data_ptr(),
        write_base.data_ptr(),
        read_scale.data_ptr(),
        write_scale.data_ptr(),
        mixed.data_ptr(),
        write.data_ptr(),
        raw.data_ptr(),
        inv.data_ptr(),
        rows,
        k,
        eps,
        1 if residual.dtype == torch.bfloat16 else 0,
        cube_cores,
        ctypes.c_void_p(stream),
    )
    return mixed, write, raw, inv


def ascendc_ihc_backward(
    residual: torch.Tensor,
    weights: torch.Tensor,
    raw: torch.Tensor,
    inv: torch.Tensor,
    read_base: torch.Tensor,
    write_base: torch.Tensor,
    read_scale: torch.Tensor,
    write_scale: torch.Tensor,
    grad_mixed: torch.Tensor,
    grad_write: torch.Tensor,
    grad_skip: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run the fused Ascend C identity-HC read backward kernel."""
    rows, k, d = _validate_ihc_common(
        "ascendc_ihc_backward",
        residual,
        weights,
        read_base,
        write_base,
        read_scale,
        write_scale,
    )
    device = residual.device
    dtype = residual.dtype
    for tensor, expected_dtype, label in (
        (raw, dtype, "raw"),
        (inv, torch.float32, "inv"),
        (grad_mixed, dtype, "grad_mixed"),
        (grad_write, dtype, "grad_write"),
    ):
        if tensor.device != device or tensor.dtype != expected_dtype or not tensor.is_contiguous():
            raise ValueError(
                f"ascendc_ihc_backward expects contiguous {expected_dtype} {label} on {device}"
            )
    if raw.shape != (rows, 16):
        raise ValueError(
            f"ascendc_ihc_backward expects raw with shape ({rows}, 16), got {tuple(raw.shape)}"
        )
    if inv.shape != (rows,):
        raise ValueError(
            f"ascendc_ihc_backward expects inv with shape ({rows},), got {tuple(inv.shape)}"
        )
    expected_mixed_shape = (*residual.shape[:-1], d)
    if grad_mixed.shape != expected_mixed_shape:
        raise ValueError(
            f"ascendc_ihc_backward expects grad_mixed with shape {expected_mixed_shape}, "
            f"got {tuple(grad_mixed.shape)}"
        )
    expected_write_shape = (*residual.shape[:-1], 4, 1)
    if grad_write.shape != expected_write_shape:
        raise ValueError(
            f"ascendc_ihc_backward expects grad_write with shape {expected_write_shape}, "
            f"got {tuple(grad_write.shape)}"
        )
    has_skip = grad_skip is not None
    if grad_skip is not None and (
        grad_skip.device != device
        or grad_skip.dtype != dtype
        or not grad_skip.is_contiguous()
        or grad_skip.shape != residual.shape
    ):
        raise ValueError(
            f"ascendc_ihc_backward expects contiguous {dtype} grad_skip with shape "
            f"{tuple(residual.shape)} on {device}"
        )
    fold_skip = has_skip and dtype == torch.bfloat16
    cube_cores, _ = _device_core_counts(device)
    grid = max(1, min(rows // _IHC_ROW_BLOCK, cube_cores))
    grad_residual = torch.empty_like(residual)
    grad_weights = torch.empty_like(weights)
    grad_read_base = torch.empty_like(read_base)
    grad_write_base = torch.empty_like(write_base)
    grad_read_scale = torch.empty_like(read_scale)
    grad_write_scale = torch.empty_like(write_scale)
    draw_stride = min(rows, _IHC_DRAW_SLAB)
    nslabs = (rows + draw_stride - 1) // draw_stride
    dP = torch.empty((rows, 16), device=device, dtype=dtype)
    draw_t = torch.empty((nslabs, 16, draw_stride), device=device, dtype=dtype)
    d_inv = torch.empty((rows,), device=device, dtype=torch.float32)
    read_gate = torch.empty((rows, 4), device=device, dtype=dtype)
    partial = torch.empty((grid * 2, 128), device=device, dtype=torch.float32)
    launcher = _ihc_backward_launcher()
    stream = _current_stream_ptr(device)
    launcher(
        residual.data_ptr(),
        weights.data_ptr(),
        raw.data_ptr(),
        inv.data_ptr(),
        read_base.data_ptr(),
        write_base.data_ptr(),
        read_scale.data_ptr(),
        write_scale.data_ptr(),
        grad_mixed.data_ptr(),
        grad_write.data_ptr(),
        grad_skip.data_ptr() if fold_skip and grad_skip is not None else 0,
        grad_residual.data_ptr(),
        grad_weights.data_ptr(),
        grad_read_base.data_ptr(),
        grad_write_base.data_ptr(),
        grad_read_scale.data_ptr(),
        grad_write_scale.data_ptr(),
        dP.data_ptr(),
        draw_t.data_ptr(),
        d_inv.data_ptr(),
        read_gate.data_ptr(),
        partial.data_ptr(),
        rows,
        k,
        draw_stride,
        1 if dtype == torch.bfloat16 else 0,
        1 if fold_skip else 0,
        cube_cores,
        ctypes.c_void_p(stream),
    )
    if has_skip and not fold_skip and grad_skip is not None:
        grad_residual = grad_residual + grad_skip
    return (
        grad_residual,
        grad_weights,
        grad_read_base,
        grad_write_base,
        grad_read_scale,
        grad_write_scale,
    )


@cache
def _relu2_forward_launcher() -> Callable[..., None]:
    function = _require_library_function("launch_ascendc_relu2_forward")
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


@cache
def _relu2_backward_launcher() -> Callable[..., None]:
    function = _require_library_function("launch_ascendc_relu2_backward")
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


def ascendc_relu2_forward(x: torch.Tensor) -> torch.Tensor:
    """Fused squared-ReLU activation on Ascend NPUs."""
    if x.device.type != "npu":
        raise ValueError("ascendc_relu2_forward expects NPU tensors")
    if x.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("ascendc_relu2_forward expects float32 or bfloat16 tensors")
    if not x.is_contiguous():
        raise ValueError("ascendc_relu2_forward expects contiguous tensors")
    if x.numel() <= 0 or x.numel() % 16:
        raise ValueError("ascendc_relu2_forward expects a positive multiple of 16 elements")
    _, vector_cores = _device_core_counts(x.device)
    out = torch.empty_like(x)
    stream = _current_stream_ptr(x.device)
    _relu2_forward_launcher()(
        x.data_ptr(),
        out.data_ptr(),
        x.numel(),
        1 if x.dtype == torch.bfloat16 else 0,
        vector_cores,
        ctypes.c_void_p(stream),
    )
    return out


def ascendc_relu2_backward(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Fused squared-ReLU backward on Ascend NPUs."""
    if x.device.type != "npu" or dy.device != x.device:
        raise ValueError("ascendc_relu2_backward expects NPU tensors on the same device")
    if x.dtype not in (torch.float32, torch.bfloat16) or dy.dtype != x.dtype:
        raise ValueError("ascendc_relu2_backward expects matching float32 or bfloat16 tensors")
    if not x.is_contiguous() or not dy.is_contiguous() or x.shape != dy.shape:
        raise ValueError("ascendc_relu2_backward expects matching contiguous tensors")
    if x.numel() <= 0 or x.numel() % 16:
        raise ValueError("ascendc_relu2_backward expects a positive multiple of 16 elements")
    _, vector_cores = _device_core_counts(x.device)
    out = torch.empty_like(x)
    stream = _current_stream_ptr(x.device)
    _relu2_backward_launcher()(
        x.data_ptr(),
        dy.data_ptr(),
        out.data_ptr(),
        x.numel(),
        1 if x.dtype == torch.bfloat16 else 0,
        vector_cores,
        ctypes.c_void_p(stream),
    )
    return out


@cache
def _rms_norm_forward_launcher() -> Callable[..., None]:
    function = _require_library_function("launch_ascendc_rms_norm_forward")
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


@cache
def _rms_norm_backward_launcher() -> Callable[..., None]:
    function = _require_library_function("launch_ascendc_rms_norm_backward")
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


def ascendc_rms_norm_forward(
    x: torch.Tensor, width: int, eps: float, weight: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 RMSNorm forward on Ascend NPUs."""
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("ascendc_rms_norm_forward expects contiguous BF16 NPU tensors")
    if width <= 0 or width > 2048 or width % 16:
        raise ValueError("ascendc_rms_norm_forward expects width multiple of 16 up to 2048")
    rows = x.numel() // width
    if rows < 16 or rows % 16:
        raise ValueError("ascendc_rms_norm_forward expects row count multiple of 16")
    if weight is not None and (
        weight.device != x.device
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.numel() != width
    ):
        raise ValueError("ascendc_rms_norm_forward expects matching contiguous BF16 weight")
    _, vector_cores = _device_core_counts(x.device)
    y = torch.empty_like(x)
    inv = torch.empty((rows,), device=x.device, dtype=torch.float32)
    stream = _current_stream_ptr(x.device)
    _rms_norm_forward_launcher()(
        x.data_ptr(),
        weight.data_ptr() if weight is not None else 0,
        y.data_ptr(),
        inv.data_ptr(),
        rows,
        width,
        eps,
        1 if weight is not None else 0,
        vector_cores,
        ctypes.c_void_p(stream),
    )
    return y, inv


def ascendc_rms_norm_backward(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    dy: torch.Tensor,
    inv: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused BF16 RMSNorm backward on Ascend NPUs."""
    if (
        x.device.type != "npu"
        or dy.device != x.device
        or x.dtype != torch.bfloat16
        or dy.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not dy.is_contiguous()
        or x.shape != dy.shape
    ):
        raise ValueError("ascendc_rms_norm_backward expects matching contiguous BF16 NPU tensors")
    if width <= 0 or width > 2048 or width % 16:
        raise ValueError("ascendc_rms_norm_backward expects width multiple of 16 up to 2048")
    rows = x.numel() // width
    if rows < 16 or rows % 16:
        raise ValueError("ascendc_rms_norm_backward expects row count multiple of 16")
    if inv.device != x.device or inv.dtype != torch.float32 or not inv.is_contiguous():
        raise ValueError("ascendc_rms_norm_backward expects contiguous float32 inv")
    if inv.shape != (rows,):
        raise ValueError(f"ascendc_rms_norm_backward expects inv shape ({rows},)")
    has_weight = weight is not None
    if has_weight and (
        weight.device != x.device
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.numel() != width
    ):
        raise ValueError("ascendc_rms_norm_backward expects matching contiguous BF16 weight")
    _, vector_cores = _device_core_counts(x.device)
    grid = max(1, min(rows // 16, vector_cores))
    dx = torch.empty_like(x)
    dw = torch.empty((width,), device=x.device, dtype=torch.bfloat16) if has_weight else None
    partial = (
        torch.empty((grid, width), device=x.device, dtype=torch.float32) if has_weight else None
    )
    stream = _current_stream_ptr(x.device)
    _rms_norm_backward_launcher()(
        x.data_ptr(),
        weight.data_ptr() if weight is not None else 0,
        dy.data_ptr(),
        inv.data_ptr(),
        dx.data_ptr(),
        dw.data_ptr() if dw is not None else 0,
        partial.data_ptr() if partial is not None else 0,
        rows,
        width,
        1 if has_weight else 0,
        vector_cores,
        ctypes.c_void_p(stream),
    )
    return dx, dw


@cache
def _stream_update_backward_launcher() -> Callable[..., None]:
    function = _require_library_function("launch_ascendc_stream_update_backward")
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


def ascendc_stream_update_backward(
    output: torch.Tensor, gate: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 4-stream scalar update backward on Ascend NPUs."""
    if (
        output.device.type != "npu"
        or gate.device != output.device
        or dy.device != output.device
        or output.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or dy.dtype != torch.bfloat16
        or not output.is_contiguous()
        or not gate.is_contiguous()
        or not dy.is_contiguous()
    ):
        raise ValueError("ascendc_stream_update_backward expects contiguous BF16 NPU tensors")
    width = output.shape[-1]
    if width <= 0 or width > 2048 or width % 16:
        raise ValueError("ascendc_stream_update_backward expects width multiple of 16 up to 2048")
    rows = output.numel() // width
    if rows < 16 or rows % 16:
        raise ValueError("ascendc_stream_update_backward expects row count multiple of 16")
    if gate.numel() != rows * 4 or dy.numel() != rows * 4 * width:
        raise ValueError("ascendc_stream_update_backward expects matching 4-stream shapes")
    _, vector_cores = _device_core_counts(output.device)
    doutput = torch.empty_like(output)
    dgate = torch.empty_like(gate)
    stream = _current_stream_ptr(output.device)
    _stream_update_backward_launcher()(
        output.data_ptr(),
        gate.data_ptr(),
        dy.data_ptr(),
        doutput.data_ptr(),
        dgate.data_ptr(),
        rows,
        width,
        vector_cores,
        ctypes.c_void_p(stream),
    )
    return doutput, dgate
