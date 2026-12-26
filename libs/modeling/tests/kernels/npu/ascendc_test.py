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
