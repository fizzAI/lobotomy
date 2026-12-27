"""Blocked Jacobi symmetric eigendecomposition on Ascend NPUs.

``torch.linalg.eigh`` has no NPU kernel on Ascend and silently falls back to the CPU,
copying the covariance to the host and back on every call. FOAM refreshes its input-side
eigenbasis every few steps, so that fallback stalls the training loop and leaves the
accelerator idle.

This kernel partitions an ``n x n`` symmetric matrix into ``B x B`` blocks and runs the
block Jacobi method on the device. Each sweep pairs every block with every other block
once, in ``p - 1`` rounds of disjoint block pairs for ``p`` blocks:

* For each pair in a round, one program absorbs the two diagonal blocks and their
  connecting block into a ``2B x 2B`` symmetric tile and diagonalizes it with cyclic
  Jacobi. Rotations within the tile are applied in parallel rounds of disjoint pairs;
  each round writes the tile to a per-pair scratch buffer and loads partner rows as
  contiguous vectors, because an in-register gather is scalarized on Ascend and a dense
  rotation product does more arithmetic than the small tile needs.
* The block rotations are then applied to the full matrix on the right and left, and to
  the accumulated eigenvectors, in tiled matrix products. Right-multiplying the two
  block columns separately keeps every load contiguous along its minor axis, which
  matters on Ascend (an index vector in the minor axis defeats coalescing).
* A single Newton-Schulz step keeps each accumulated block rotation orthogonal.

When the optional Ascend C library is built (``python tools/build_ascendc.py``), the
64x64 tile solve runs in ``eigh_solve.asc`` on the device; the global block updates and
re-orthogonalization stay in Triton. The Triton solver above remains the fallback when
the library is absent.

The matrix is padded to a multiple of ``2B`` with zero rows and columns. The extra
eigenvalues are dropped before sorting, so padded coordinates never enter the result.
Eigenvalues are returned in ascending order, matching ``torch.linalg.eigh``.
"""

import torch
import triton
import triton.language as tl

from . import ascendc
from ._dispatch import npu_op

__all__ = ["blocked_jacobi_eigh"]

_BLOCK = 16
_LARGE_BLOCK = 32
_LARGE_BLOCK_MIN_DIM = 704
_TILE = 64
_SWEEPS = 8
_REFINE_SWEEPS = 1
_SMALL_INNER_SWEEPS = 6
_ASCENDC_BLOCK = 32
_ASCENDC_M = 64


@triton.jit
def _init_padded(
    A_IN,
    A,
    VT,
    n,
    nb,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    valid = (rows[:, None] < nb) & (cols[None, :] < nb)
    in_bounds = (rows[:, None] < n) & (cols[None, :] < n)
    value = tl.load(A_IN + rows[:, None] * n + cols[None, :], mask=in_bounds, other=0.0)
    tl.store(A + rows[:, None] * nb + cols[None, :], value, mask=valid)
    identity = tl.where(rows[:, None] == cols[None, :], 1.0, 0.0)
    tl.store(VT + rows[:, None] * nb + cols[None, :], identity, mask=valid)


@triton.jit
def _solve_blocks(
    A,
    ROT,
    SCRATCH_M,
    SCRATCH_V,
    round_index,
    nb,
    P_BLOCKS: tl.constexpr,
    B: tl.constexpr,
    M: tl.constexpr,
    SWEEPS: tl.constexpr,
):
    pair = tl.program_id(0)
    # Circle-method round robin on P_BLOCKS (even): pair 0 always uses the fixed block.
    N: tl.constexpr = P_BLOCKS - 1
    is_fixed = pair == 0
    d = pair
    bi = tl.where(is_fixed, P_BLOCKS - 1, (round_index + d) % N)
    bj = tl.where(is_fixed, round_index, (round_index - d + 2 * N) % N)

    idx = tl.arange(0, M)
    coords = tl.where(idx < B, bi * B + idx, bj * B + (idx - B))
    matrix = tl.load(A + coords[:, None] * nb + coords[None, :]).to(tl.float32)
    identity = tl.where(idx[:, None] == idx[None, :], 1.0, 0.0).to(tl.float32)
    basis_t = identity
    N_M: tl.constexpr = M - 1
    scratch_offset = pair * M * M
    scratch_m = SCRATCH_M + scratch_offset
    scratch_v = SCRATCH_V + scratch_offset

    for _ in range(SWEEPS):
        for r in range(M - 1):
            partner = (2 * r - idx + 2 * N_M) % N_M
            partner = tl.where(idx == r, M - 1, partner)
            partner = tl.where(idx == M - 1, r, partner)
            orient = tl.where(idx < partner, 1.0, -1.0)
            perm = tl.where(partner[:, None] == idx[None, :], 1.0, 0.0)

            a_ii = tl.sum(identity * matrix, 1)
            a_ij = tl.sum(perm * matrix, 1)
            a_jj = tl.sum(perm * a_ii[None, :], 1)

            nonzero = a_ij != 0.0
            safe = tl.where(nonzero, a_ij, 1.0)
            tau = orient * (a_jj - a_ii) / (2.0 * safe)
            abs_tau = tl.abs(tau)
            t_abs = 1.0 / (abs_tau + tl.sqrt(1.0 + tau * tau))
            t = tl.where(tau >= 0.0, t_abs, -t_abs)
            t = tl.where(nonzero, t, 0.0)
            c = tl.rsqrt(1.0 + t * t)
            s_row = orient * (t * c)

            # Mix rows through a per-pair scratch tile. A direct in-register gather is
            # scalarized on Ascend; loading partner rows from scratch keeps each row a
            # contiguous vector load.
            tl.store(scratch_m + idx[:, None] * M + idx[None, :], matrix)
            tl.store(scratch_v + idx[:, None] * M + idx[None, :], basis_t)
            matrix_partner = tl.load(scratch_m + partner[:, None] * M + idx[None, :])
            basis_partner = tl.load(scratch_v + partner[:, None] * M + idx[None, :])
            matrix_row = c[:, None] * matrix - s_row[:, None] * matrix_partner
            basis_t = c[:, None] * basis_t - s_row[:, None] * basis_partner

            # The matrix is symmetric after each rotation, so row-mixing its transpose
            # applies the matching column rotation.
            matrix_row_t = tl.trans(matrix_row)
            tl.store(scratch_m + idx[:, None] * M + idx[None, :], matrix_row_t)
            matrix_row_t_partner = tl.load(scratch_m + partner[:, None] * M + idx[None, :])
            matrix_t = c[:, None] * matrix_row_t - s_row[:, None] * matrix_row_t_partner
            matrix = tl.trans(matrix_t)

    # One Newton-Schulz step removes the rounding drift of the accumulated rotations.
    basis = tl.trans(basis_t)
    gram = tl.dot(basis, basis_t)
    basis = 1.5 * basis - 0.5 * tl.dot(gram, basis)

    offset = pair * M * M
    tl.store(ROT + offset + idx[:, None] * M + idx[None, :], basis)


@triton.jit
def _orthonormalize_rotations(ROT, M: tl.constexpr):
    pair = tl.program_id(0)
    idx = tl.arange(0, M)
    base = ROT + pair * M * M
    rotation = tl.load(base + idx[:, None] * M + idx[None, :])
    gram = tl.dot(tl.trans(rotation), rotation)
    rotation = 1.5 * rotation - 0.5 * tl.dot(rotation, gram)
    tl.store(base + idx[:, None] * M + idx[None, :], rotation)


@triton.jit
def _apply_right(
    A,
    ROT,
    round_index,
    nb,
    P_BLOCKS: tl.constexpr,
    B: tl.constexpr,
    M: tl.constexpr,
    BR: tl.constexpr,
):
    pair = tl.program_id(0)
    row_block = tl.program_id(1)
    N: tl.constexpr = P_BLOCKS - 1
    is_fixed = pair == 0
    d = pair
    bi = tl.where(is_fixed, P_BLOCKS - 1, (round_index + d) % N)
    bj = tl.where(is_fixed, round_index, (round_index - d + 2 * N) % N)

    b = tl.arange(0, B)
    base = ROT + pair * M * M
    u00 = tl.load(base + b[:, None] * M + b[None, :])
    u01 = tl.load(base + b[:, None] * M + (B + b)[None, :])
    u10 = tl.load(base + (B + b)[:, None] * M + b[None, :])
    u11 = tl.load(base + (B + b)[:, None] * M + (B + b)[None, :])

    rows = row_block * BR + tl.arange(0, BR)
    row_mask = rows[:, None] < nb
    cols_i = bi * B + b
    cols_j = bj * B + b
    tile_i = tl.load(A + rows[:, None] * nb + cols_i[None, :], mask=row_mask, other=0.0)
    tile_j = tl.load(A + rows[:, None] * nb + cols_j[None, :], mask=row_mask, other=0.0)
    out_i = tl.dot(tile_i, u00) + tl.dot(tile_j, u10)
    out_j = tl.dot(tile_i, u01) + tl.dot(tile_j, u11)
    tl.store(A + rows[:, None] * nb + cols_i[None, :], out_i, mask=row_mask)
    tl.store(A + rows[:, None] * nb + cols_j[None, :], out_j, mask=row_mask)


@triton.jit
def _apply_left(
    A,
    VT,
    ROT,
    round_index,
    nb,
    P_BLOCKS: tl.constexpr,
    B: tl.constexpr,
    M: tl.constexpr,
    BC: tl.constexpr,
):
    pair = tl.program_id(0)
    col_block = tl.program_id(1)
    N: tl.constexpr = P_BLOCKS - 1
    is_fixed = pair == 0
    d = pair
    bi = tl.where(is_fixed, P_BLOCKS - 1, (round_index + d) % N)
    bj = tl.where(is_fixed, round_index, (round_index - d + 2 * N) % N)

    idx = tl.arange(0, M)
    rows = tl.where(idx < B, bi * B + idx, bj * B + (idx - B))
    base = ROT + pair * M * M
    rotation = tl.load(base + idx[:, None] * M + idx[None, :])
    rotation_t = tl.trans(rotation)

    cols = col_block * BC + tl.arange(0, BC)
    col_mask = cols[None, :] < nb
    tile_a = tl.load(A + rows[:, None] * nb + cols[None, :], mask=col_mask, other=0.0)
    tile_v = tl.load(VT + rows[:, None] * nb + cols[None, :], mask=col_mask, other=0.0)
    out_a = tl.dot(rotation_t, tile_a)
    out_v = tl.dot(rotation_t, tile_v)
    tl.store(A + rows[:, None] * nb + cols[None, :], out_a, mask=col_mask)
    tl.store(VT + rows[:, None] * nb + cols[None, :], out_v, mask=col_mask)


def _tile_size(nb: int) -> int:
    return min(_TILE, triton.next_power_of_2(nb))


def _triton_eigh_impl(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = matrix.shape[0]
    # A 32-wide block halves the number of global round trips at large sizes, while
    # 16-wide blocks expose more parallel block pairs at moderate widths.
    block = _LARGE_BLOCK if n >= _LARGE_BLOCK_MIN_DIM else _BLOCK
    blocks = (n + block - 1) // block
    if blocks % 2:
        blocks += 1
    blocks = max(blocks, 2)
    nb = blocks * block
    m = 2 * block

    device = matrix.device
    a = torch.empty((nb, nb), device=device, dtype=torch.float32)
    vt = torch.empty((nb, nb), device=device, dtype=torch.float32)
    tile = _tile_size(nb)
    tiles = triton.cdiv(nb, tile)
    _init_padded[(tiles, tiles)](matrix, a, vt, n, nb, tile, tile)

    pairs = blocks // 2
    rotations = torch.empty((pairs, m, m), device=device, dtype=torch.float32)
    scratch_m = torch.empty((pairs, m, m), device=device, dtype=torch.float32)
    scratch_v = torch.empty((pairs, m, m), device=device, dtype=torch.float32)
    # With two blocks there is only one pair, whose internal solver already diagonalizes
    # the whole padded matrix, so a single sweep is enough. Larger matrices converge with
    # one inner sweep per outer sweep because each sweep rotates every block pair again.
    inner_sweeps = (_SMALL_INNER_SWEEPS,) if blocks == 2 else (_REFINE_SWEEPS,) * _SWEEPS

    for sweep_inner_sweeps in inner_sweeps:
        for round_index in range(blocks - 1):
            _solve_blocks[(pairs,)](
                a,
                rotations,
                scratch_m,
                scratch_v,
                round_index,
                nb,
                blocks,
                block,
                m,
                sweep_inner_sweeps,
            )
            _apply_right[(pairs, tiles)](a, rotations, round_index, nb, blocks, block, m, tile)
            _apply_left[(pairs, tiles)](a, vt, rotations, round_index, nb, blocks, block, m, tile)

    eigenvalues = torch.diagonal(a)[:n]
    eigenvectors_t = vt[:n, :n]
    order = torch.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = torch.index_select(eigenvectors_t, 0, order).T.contiguous()
    return eigenvalues, eigenvectors


def _ascendc_eigh_impl(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = matrix.shape[0]
    block = _ASCENDC_BLOCK
    blocks = (n + block - 1) // block
    if blocks % 2:
        blocks += 1
    blocks = max(blocks, 2)
    nb = blocks * block
    m = _ASCENDC_M

    device = matrix.device
    a = torch.empty((nb, nb), device=device, dtype=torch.float32)
    vt = torch.empty((nb, nb), device=device, dtype=torch.float32)
    tile = _tile_size(nb)
    tiles = triton.cdiv(nb, tile)
    _init_padded[(tiles, tiles)](matrix, a, vt, n, nb, tile, tile)

    pairs = blocks // 2
    rotations = torch.empty((pairs, m, m), device=device, dtype=torch.float32)
    for _ in range(_SWEEPS):
        for round_index in range(blocks - 1):
            ascendc.ascendc_eigh_solve_blocks(a, rotations, round_index, nb, blocks, _REFINE_SWEEPS)
            _orthonormalize_rotations[(pairs,)](rotations, m)
            _apply_right[(pairs, tiles)](a, rotations, round_index, nb, blocks, block, m, tile)
            _apply_left[(pairs, tiles)](a, vt, rotations, round_index, nb, blocks, block, m, tile)

    eigenvalues = torch.diagonal(a)[:n]
    eigenvectors_t = vt[:n, :n]
    order = torch.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = torch.index_select(eigenvectors_t, 0, order).T.contiguous()
    return eigenvalues, eigenvectors


def _blocked_jacobi_eigh_impl(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if ascendc.has_ascendc_kernels():
        return _ascendc_eigh_impl(matrix)
    return _triton_eigh_impl(matrix)


@npu_op("blocked_jacobi_eigh")
def _blocked_jacobi_eigh_op(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _blocked_jacobi_eigh_impl(matrix)


@torch.library.register_fake(_blocked_jacobi_eigh_op)
def _(matrix):
    n = matrix.shape[0]
    return (
        torch.empty((n,), device=matrix.device, dtype=torch.float32),
        torch.empty((n, n), device=matrix.device, dtype=torch.float32),
    )


def blocked_jacobi_eigh(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric eigendecomposition of an FP32 matrix on an Ascend NPU.

    Returns ascending eigenvalues and eigenvectors as columns, matching
    ``torch.linalg.eigh``.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"expected a square 2D matrix, got shape {tuple(matrix.shape)}")
    if matrix.dtype != torch.float32:
        raise ValueError(f"expected a float32 matrix, got {matrix.dtype}")
    if matrix.device.type != "npu":
        raise ValueError(f"expected an NPU matrix, got device {matrix.device}")
    if not matrix.is_contiguous():
        matrix = matrix.contiguous()
    return _blocked_jacobi_eigh_op(matrix)
