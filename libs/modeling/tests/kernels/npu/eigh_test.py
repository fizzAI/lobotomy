"""The blocked Jacobi eigendecomposition for Ascend NPUs."""

import pytest

pytest.importorskip("triton")

import torch

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.kernels.npu.eigh import blocked_jacobi_eigh
from lobotomy.modeling.testing import requires_npu

requires_npu_triton = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")


def test_rejects_non_square_input():
    with pytest.raises(ValueError, match="square"):
        blocked_jacobi_eigh(torch.randn(4, 3))


def test_rejects_non_float32_input():
    with pytest.raises(ValueError, match="float32"):
        blocked_jacobi_eigh(torch.eye(4, dtype=torch.float64))


def test_rejects_non_npu_input():
    with pytest.raises(ValueError, match="NPU"):
        blocked_jacobi_eigh(torch.eye(4))


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("n", [1, 3, 8, 16, 17, 32, 64, 128, 256, 512, 768, 1024])
def test_matches_torch_eigh_on_covariance_matrices(n):
    torch.manual_seed(0)
    g = torch.randn(n, n, device="npu", dtype=torch.float32)
    matrix = g @ g.T / n + 1e-3 * torch.eye(n, device="npu", dtype=torch.float32)

    values, vectors = blocked_jacobi_eigh(matrix)
    assert values.device.type == "npu"
    assert vectors.device.type == "npu"
    assert values.dtype == torch.float32
    assert vectors.dtype == torch.float32
    assert values.shape == (n,)
    assert vectors.shape == (n, n)

    expected_values, _ = torch.linalg.eigh(matrix.cpu().double())
    values_cpu = values.cpu().double()
    vectors_cpu = vectors.cpu().double()
    matrix_cpu = matrix.cpu().double()
    torch.testing.assert_close(values_cpu, expected_values, atol=2e-3, rtol=2e-3)
    if n > 1:
        assert float(torch.diff(values_cpu).min().item()) >= 0.0
    residual = matrix_cpu @ vectors_cpu - vectors_cpu * values_cpu
    assert float(residual.abs().max().item()) < 2e-3
    orthogonality = vectors_cpu.T @ vectors_cpu - torch.eye(n, dtype=torch.float64)
    assert float(orthogonality.abs().max().item()) < 2e-3


@requires_npu
@requires_npu_triton
def test_matches_torch_eigh_on_indefinite_matrix():
    torch.manual_seed(1)
    raw = torch.randn(48, 48, device="npu", dtype=torch.float32)
    matrix = 0.5 * (raw + raw.T)

    values, vectors = blocked_jacobi_eigh(matrix)
    expected_values, _ = torch.linalg.eigh(matrix.cpu().double())
    values_cpu = values.cpu().double()
    vectors_cpu = vectors.cpu().double()
    torch.testing.assert_close(values_cpu, expected_values, atol=2e-3, rtol=2e-3)
    residual = matrix.cpu().double() @ vectors_cpu - vectors_cpu * values_cpu
    assert float(residual.abs().max().item()) < 2e-3


@requires_npu
@requires_npu_triton
def test_sorts_eigenvalues_and_vectors_ascending():
    matrix = torch.diag(torch.tensor([3.0, 1.0, 2.0], device="npu"))
    values, vectors = blocked_jacobi_eigh(matrix)
    torch.testing.assert_close(values.cpu(), torch.tensor([1.0, 2.0, 3.0]), atol=1e-4, rtol=1e-4)
    expected = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    torch.testing.assert_close(vectors.cpu(), expected, atol=1e-4, rtol=1e-4)


@requires_npu
@requires_npu_triton
def test_accepts_non_contiguous_matrix():
    torch.manual_seed(2)
    g = torch.randn(20, 20, device="npu", dtype=torch.float32)
    matrix = (g @ g.T + torch.eye(20, device="npu")).T
    assert not matrix.is_contiguous()
    values, vectors = blocked_jacobi_eigh(matrix)
    residual = matrix.cpu().double() @ vectors.cpu().double() - (
        vectors.cpu().double() * values.cpu().double()
    )
    assert float(residual.abs().max().item()) < 2e-3
