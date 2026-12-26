"""Build/load test for the optional C++/ACLNN extension infrastructure."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lobotomy.modeling.kernels.npu import aclnn
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.accelerator import resolve

ROOT = Path(__file__).resolve().parents[5]


def _ensure_extension() -> None:
    if aclnn.has_aclnn_extension():
        return
    build_script = ROOT / "tools" / "build_aclnn.py"
    result = subprocess.run(
        [sys.executable, str(build_script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(
            f"ACLNN extension build failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )


@requires_npu
def test_aclnn_extension_adds_tensors():
    _ensure_extension()
    torch.manual_seed(0)
    self = torch.randn(64, 64, device="npu", dtype=torch.float32)
    other = torch.randn(64, 64, device="npu", dtype=torch.float32)
    output = aclnn.aclnn_add_f32(self, other)
    resolve("npu").synchronize()
    assert output.device == self.device
    torch.testing.assert_close(output, self + other, atol=1e-5, rtol=1e-5)


@requires_npu
def test_aclnn_extension_validates_inputs():
    _ensure_extension()
    self = torch.randn(8, 8, device="npu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="same shape"):
        aclnn.aclnn_add_f32(self, torch.randn(4, 4, device="npu", dtype=torch.float32))
    with pytest.raises(RuntimeError, match="float32"):
        aclnn.aclnn_add_f32(self, self.to(torch.float16))
