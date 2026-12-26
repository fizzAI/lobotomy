"""FOAM uses the Ascend eigendecomposition kernel on NPU matrices."""

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("triton")
pytest.importorskip("lobotomy.modeling.kernels.npu.eigh")

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.optimizer import FOAM
from lobotomy.runtime.accelerator import resolve

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.npu,
    pytest.mark.skipif(not resolve("npu").is_available(), reason="Requires an Ascend NPU"),
    pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton"),
]


def _run_foam(device, initial, gradients):
    parameter = torch.nn.Parameter(initial.to(device).clone())
    optimizer = FOAM(
        [parameter],
        lr=0.05,
        betas=(0.8, 0.9),
        eps=1e-8,
        weight_decay=0.0,
        precondition_frequency=2,
        tolerance=0.0,
        dtype=torch.float32,
        preconditioner_dtype=torch.float32,
    )
    for gradient in gradients:
        parameter.grad = gradient.to(device)
        optimizer.step()
    return parameter.detach().cpu(), optimizer


def test_foam_uses_the_blocked_jacobi_eigh_kernel_on_npu(monkeypatch):
    torch.manual_seed(0)
    initial = torch.randn(4, 6, dtype=torch.float32)
    gradients = [torch.randn_like(initial) for _ in range(5)]
    expected, _ = _run_foam("cpu", initial, gradients)

    def fail_eigh(*args, **kwargs):
        raise AssertionError("FOAM fell back to torch.linalg.eigh on NPU")

    monkeypatch.setattr(torch.linalg, "eigh", fail_eigh)
    actual, optimizer = _run_foam("npu", initial, gradients)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    state = next(iter(optimizer.state.values()))
    orthogonal = state["foam_input_orthogonal"].cpu()
    torch.testing.assert_close(
        orthogonal.T @ orthogonal,
        torch.eye(6, dtype=torch.float32),
        atol=2e-3,
        rtol=2e-3,
    )
