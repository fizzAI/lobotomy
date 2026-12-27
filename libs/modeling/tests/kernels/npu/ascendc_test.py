"""Build/load test for the optional Ascend C kernel infrastructure."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lobotomy.modeling.kernels.npu import ascendc
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.accelerator import resolve

ROOT = Path(__file__).resolve().parents[5]


def _ensure_kernels() -> None:
    if ascendc.has_ascendc_kernels():
        return
    build_script = ROOT / "tools" / "build_ascendc.py"
    result = subprocess.run(
        [sys.executable, str(build_script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(
            f"Ascend C kernel build failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )


@requires_npu
def test_ascendc_kernel_adds_tensors():
    _ensure_kernels()
    torch.manual_seed(0)
    self = torch.randn(32, 32, device="npu", dtype=torch.float32)
    other = torch.randn(32, 32, device="npu", dtype=torch.float32)
    output = ascendc.ascendc_add_f32(self, other)
    resolve("npu").synchronize()
    assert output.device == self.device
    torch.testing.assert_close(output, self + other, atol=1e-5, rtol=1e-5)


@requires_npu
def test_ascendc_kernel_validates_inputs():
    _ensure_kernels()
    self = torch.randn(8, 8, device="npu", dtype=torch.float32)
    with pytest.raises(ValueError, match="same shape"):
        ascendc.ascendc_add_f32(self, torch.randn(4, 4, device="npu", dtype=torch.float32))
    with pytest.raises(ValueError, match="float32"):
        ascendc.ascendc_add_f32(self, self.to(torch.float16))


@requires_npu
def test_ascendc_eigh_solve_blocks_validates_inputs():
    _ensure_kernels()
    matrix = torch.zeros((32, 32), device="npu", dtype=torch.float32)
    rotations = torch.empty((1, 32, 32), device="npu", dtype=torch.float32)
    rotations_t = torch.empty((1, 32, 32), device="npu", dtype=torch.float32)
    with pytest.raises(ValueError, match="even"):
        ascendc.ascendc_eigh_solve_blocks(
            torch.zeros((16, 16), device="npu", dtype=torch.float32),
            torch.empty((0, 32, 32), device="npu", dtype=torch.float32),
            torch.empty((0, 32, 32), device="npu", dtype=torch.float32),
            0,
            16,
            1,
            1,
        )
    with pytest.raises(ValueError, match="shape"):
        ascendc.ascendc_eigh_solve_blocks(
            torch.zeros((16, 16), device="npu", dtype=torch.float32),
            rotations,
            rotations_t,
            0,
            32,
            2,
            1,
        )
    with pytest.raises(ValueError, match="round_index"):
        ascendc.ascendc_eigh_solve_blocks(matrix, rotations, rotations_t, 1, 32, 2, 1)


@requires_npu
def test_ascendc_eigh_kernel_matches_torch():
    _ensure_kernels()
    pytest.importorskip("triton")
    from lobotomy.modeling.kernels.npu.eigh import blocked_jacobi_eigh

    torch.manual_seed(0)
    n = 128
    g = torch.randn(n, n, device="npu", dtype=torch.float32)
    matrix = g @ g.T / n + 1e-3 * torch.eye(n, device="npu", dtype=torch.float32)
    values, vectors = blocked_jacobi_eigh(matrix)
    expected = torch.linalg.eigh(matrix.cpu().double())[0]
    torch.testing.assert_close(values.cpu().double(), expected, atol=2e-3, rtol=2e-3)
    residual = matrix.cpu().double() @ vectors.cpu().double()
    residual -= vectors.cpu().double() * values.cpu().double()
    assert float(residual.abs().max().item()) < 2e-3


@requires_npu
def test_ascendc_eigh_cube_round_validates_inputs():
    _ensure_kernels()
    matrix = torch.zeros((32, 32), device="npu", dtype=torch.float32)
    vt = torch.zeros_like(matrix)
    rot = torch.empty((1, 32, 32), device="npu", dtype=torch.float32)
    rot_t = torch.empty_like(rot)
    scratch_g = torch.empty_like(rot)
    scratch_gn = torch.empty_like(rot)
    with pytest.raises(ValueError, match="tile"):
        ascendc.ascendc_eigh_cube_round(
            matrix, vt, rot, rot_t, scratch_g, scratch_gn, 0, 32, 2, 24, 32
        )
    with pytest.raises(ValueError, match="same shape"):
        ascendc.ascendc_eigh_cube_round(
            matrix,
            torch.zeros((16, 16), device="npu"),
            rot,
            rot_t,
            scratch_g,
            scratch_gn,
            0,
            32,
            2,
            32,
            32,
        )
