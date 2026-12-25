"""Tests for the theoretical KL-FOAM variants."""

from __future__ import annotations

import copy

import pytest
import torch

from lobotomy.optimizer import FOAM, KLFOAM, SkipStepKLFOAM


def _matrix(dtype=torch.float64, shape=(3, 4)):
    torch.manual_seed(3)
    return torch.nn.Parameter(torch.randn(shape, dtype=dtype))


def _refresh_reference_basis(covariance, orthogonal, step, frequency, tolerance):
    if step % frequency != 0:
        return orthogonal
    rotated = orthogonal.T @ covariance @ orthogonal
    off_diagonal = rotated - torch.diag(torch.diag(rotated))
    norm = torch.linalg.matrix_norm(rotated)
    ratio = 0.0 if norm == 0 else (torch.linalg.matrix_norm(off_diagonal) / norm).item()
    if tolerance == 0.0 or ratio > tolerance:
        _, orthogonal = torch.linalg.eigh(covariance)
    return orthogonal


def _reference_partial_kl(
    initial,
    grads,
    *,
    lr,
    betas,
    eps,
    precondition_frequency,
    tolerance,
    correct_trace_bias=True,
):
    beta1, beta2 = betas
    rows, cols = initial.shape
    weight = initial.clone()
    moment = torch.zeros_like(initial)
    row_moment = torch.zeros(rows, dtype=initial.dtype)
    column_moment = torch.zeros(cols, dtype=initial.dtype)
    raw_trace = torch.zeros((), dtype=initial.dtype)
    covariance = torch.zeros((cols, cols), dtype=initial.dtype)
    orthogonal = torch.eye(cols, dtype=initial.dtype)

    for step, grad in enumerate(grads, start=1):
        previous_correction = 1.0 - beta2 ** (step - 1) if step > 1 else 1.0
        if row_moment.abs().sum() > 0:
            previous_rows = row_moment / previous_correction
        else:
            previous_rows = grad.square().mean(dim=1)
        inverse_rows = previous_rows.clamp_min(eps).reciprocal()
        weighted = grad * inverse_rows[:, None]
        covariance = beta2 * covariance + (1.0 - beta2) * (weighted.T @ weighted / rows)
        orthogonal = _refresh_reference_basis(
            covariance, orthogonal, step, precondition_frequency, tolerance
        )
        rotated = grad @ orthogonal
        squared = rotated.square()
        row_moment = beta2 * row_moment + (1.0 - beta2) * squared.mean(dim=1)
        column_moment = beta2 * column_moment + (1.0 - beta2) * squared.mean(dim=0)
        raw_trace = beta2 * raw_trace + (1.0 - beta2) * grad.square().sum()
        moment = beta1 * moment + (1.0 - beta1) * grad

        corrected_rows = row_moment / (1.0 - beta2**step)
        corrected_columns = column_moment / (1.0 - beta2**step)
        corrected_moment = (moment @ orthogonal) / (1.0 - beta1**step)
        normalizer = corrected_rows.abs().sum() * corrected_columns.abs().sum()
        trace = raw_trace / (1.0 - beta2**step) if correct_trace_bias else raw_trace
        scale = trace / normalizer if normalizer > 0 else torch.tensor(0.0)
        second_moment = scale * corrected_rows[:, None] * corrected_columns[None, :]
        rotated_direction = corrected_moment / (second_moment.sqrt() + eps)
        weight = weight - lr * (rotated_direction @ orthogonal.T)
    return weight, row_moment, column_moment, covariance, orthogonal, raw_trace


def _reference_full_kl(
    initial,
    grads,
    *,
    lr,
    betas,
    eps,
    precondition_frequency,
    tolerance,
):
    beta1, beta2 = betas
    rows, cols = initial.shape
    weight = initial.clone()
    moment = torch.zeros_like(initial)
    row_moment = torch.zeros(rows, dtype=initial.dtype)
    column_moment = torch.zeros(cols, dtype=initial.dtype)
    covariance = torch.zeros((cols, cols), dtype=initial.dtype)
    orthogonal = torch.eye(cols, dtype=initial.dtype)

    for step, grad in enumerate(grads, start=1):
        previous_correction = 1.0 - beta2 ** (step - 1) if step > 1 else 1.0
        fresh = row_moment.abs().sum() == 0 or column_moment.abs().sum() == 0
        if fresh:
            row_energy = grad.square().mean(dim=1)
            mean_energy = row_energy.mean()
            if mean_energy > 0:
                previous_rows = row_energy / mean_energy
            else:
                previous_rows = torch.ones_like(row_energy)
            inverse_rows = previous_rows.clamp_min(eps).reciprocal()
            weighted = grad * inverse_rows[:, None]
            covariance = beta2 * covariance + (1.0 - beta2) * (weighted.T @ weighted / rows)
            orthogonal = _refresh_reference_basis(
                covariance, orthogonal, step, precondition_frequency, tolerance
            )
            rotated = grad @ orthogonal
            squared = rotated.square()
            column_target = (squared * inverse_rows[:, None]).mean(dim=0)
            inverse_columns = column_target.clamp_min(eps).reciprocal()
            row_target = (squared * inverse_columns[None, :]).mean(dim=1)
        else:
            previous_rows = row_moment / previous_correction
            previous_columns = column_moment / previous_correction
            inverse_rows = previous_rows.clamp_min(eps).reciprocal()
            inverse_columns = previous_columns.clamp_min(eps).reciprocal()
            weighted = grad * inverse_rows[:, None]
            covariance = beta2 * covariance + (1.0 - beta2) * (weighted.T @ weighted / rows)
            orthogonal = _refresh_reference_basis(
                covariance, orthogonal, step, precondition_frequency, tolerance
            )
            rotated = grad @ orthogonal
            squared = rotated.square()
            row_target = (squared * inverse_columns[None, :]).mean(dim=1)
            column_target = (squared * inverse_rows[:, None]).mean(dim=0)

        row_moment = beta2 * row_moment + (1.0 - beta2) * row_target
        column_moment = beta2 * column_moment + (1.0 - beta2) * column_target
        mean_row = row_moment.mean()
        if mean_row > 0:
            row_moment = row_moment / mean_row
            column_moment = column_moment * mean_row
            covariance = covariance * mean_row

        moment = beta1 * moment + (1.0 - beta1) * grad
        corrected_rows = row_moment / (1.0 - beta2**step)
        corrected_columns = column_moment / (1.0 - beta2**step)
        corrected_moment = (moment @ orthogonal) / (1.0 - beta1**step)
        second_moment = corrected_rows[:, None] * corrected_columns[None, :]
        rotated_direction = corrected_moment / (second_moment.sqrt() + eps)
        weight = weight - lr * (rotated_direction @ orthogonal.T)
    return weight, row_moment, column_moment, covariance, orthogonal


def test_partial_kl_foam_matches_literal_algorithm() -> None:
    torch.manual_seed(4)
    parameter = _matrix()
    initial = parameter.detach().clone()
    grads = [torch.randn_like(initial) for _ in range(5)]
    optimizer = FOAM(
        [parameter],
        lr=0.1,
        betas=(0.7, 0.85),
        eps=1e-10,
        weight_decay=0.0,
        precondition_frequency=2,
        tolerance=0.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
        mode="partial_kl",
    )
    for grad in grads:
        parameter.grad = grad
        optimizer.step()

    expected = _reference_partial_kl(
        initial,
        grads,
        lr=0.1,
        betas=(0.7, 0.85),
        eps=1e-10,
        precondition_frequency=2,
        tolerance=0.0,
    )
    state = optimizer.state[parameter]
    torch.testing.assert_close(parameter, expected[0], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(state["foam_row_second_moment"], expected[1])
    torch.testing.assert_close(state["foam_column_second_moment"], expected[2])
    torch.testing.assert_close(state["foam_input_covariance"], expected[3])
    torch.testing.assert_close(state["foam_input_orthogonal"], expected[4])
    torch.testing.assert_close(state["foam_raw_trace"], expected[5])


def test_partial_kl_foam_trace_bias_ablation() -> None:
    torch.manual_seed(4)
    grads = [torch.randn(3, 4, dtype=torch.float64) for _ in range(5)]
    for correct_trace_bias in (True, False):
        parameter = _matrix()
        initial = parameter.detach().clone()
        optimizer = FOAM(
            [parameter],
            lr=0.1,
            betas=(0.7, 0.85),
            eps=1e-10,
            weight_decay=0.0,
            precondition_frequency=2,
            tolerance=0.0,
            dtype=torch.float64,
            preconditioner_dtype=torch.float64,
            mode="partial_kl",
            correct_trace_bias=correct_trace_bias,
        )
        for grad in grads:
            parameter.grad = grad
            optimizer.step()
        expected = _reference_partial_kl(
            initial,
            grads,
            lr=0.1,
            betas=(0.7, 0.85),
            eps=1e-10,
            precondition_frequency=2,
            tolerance=0.0,
            correct_trace_bias=correct_trace_bias,
        )
        torch.testing.assert_close(parameter, expected[0], rtol=1e-11, atol=1e-11)


def test_full_kl_foam_matches_literal_algorithm() -> None:
    torch.manual_seed(5)
    parameter = _matrix()
    initial = parameter.detach().clone()
    grads = [torch.randn_like(initial) for _ in range(5)]
    optimizer = KLFOAM(
        [parameter],
        lr=0.1,
        betas=(0.7, 0.85),
        eps=1e-10,
        weight_decay=0.0,
        precondition_frequency=2,
        tolerance=0.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
    )
    for grad in grads:
        parameter.grad = grad
        optimizer.step()

    expected = _reference_full_kl(
        initial,
        grads,
        lr=0.1,
        betas=(0.7, 0.85),
        eps=1e-10,
        precondition_frequency=2,
        tolerance=0.0,
    )
    state = optimizer.state[parameter]
    torch.testing.assert_close(parameter, expected[0], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(state["foam_row_second_moment"], expected[1])
    torch.testing.assert_close(state["foam_column_second_moment"], expected[2])
    torch.testing.assert_close(state["foam_input_covariance"], expected[3])
    torch.testing.assert_close(state["foam_input_orthogonal"], expected[4])
    assert "foam_raw_trace" not in state


def test_full_kl_foam_rank_one_second_moment_and_gauge() -> None:
    parameter = torch.nn.Parameter(torch.zeros(3, 4, dtype=torch.float64))
    gradient = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0], [3.0, 6.0, 9.0, 12.0]],
        dtype=torch.float64,
    )
    optimizer = KLFOAM(
        [parameter],
        lr=0.1,
        betas=(0.0, 0.0),
        eps=1e-12,
        weight_decay=0.0,
        precondition_frequency=100,
        tolerance=0.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
    )
    parameter.grad = gradient
    optimizer.step()

    state = optimizer.state[parameter]
    rows = state["foam_row_second_moment"]
    columns = state["foam_column_second_moment"]
    torch.testing.assert_close(rows.mean(), torch.tensor(1.0, dtype=torch.float64))
    torch.testing.assert_close(rows[:, None] * columns[None, :], gradient.square())
    torch.testing.assert_close(parameter, -0.1 * gradient.sign(), rtol=1e-12, atol=1e-12)


def test_full_kl_foam_state_size_matches_foam() -> None:
    rows, cols = 5, 7
    parameter = torch.nn.Parameter(torch.zeros(rows, cols, dtype=torch.float32))
    optimizer = KLFOAM([parameter], dtype=torch.float32, preconditioner_dtype=torch.float32)
    parameter.grad = torch.randn_like(parameter)
    optimizer.step()
    state = optimizer.state[parameter]
    assert "foam_raw_trace" not in state
    tensor_elements = sum(
        value.numel() for value in state.values() if isinstance(value, torch.Tensor)
    )
    assert tensor_elements == rows * cols + 2 * cols * cols + rows + cols


@pytest.mark.parametrize("mode", ["partial_kl", "full_kl"])
def test_kl_foam_accepts_zero_gradients_and_recovers(mode) -> None:
    parameter = torch.nn.Parameter(torch.zeros(3, 4, dtype=torch.float64))
    optimizer = FOAM(
        [parameter],
        lr=0.1,
        betas=(0.8, 0.9),
        eps=0.0,
        weight_decay=0.0,
        precondition_frequency=1,
        tolerance=0.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
        mode=mode,
    )
    for value in (0.0, 0.0, 1.0, 0.5):
        parameter.grad = torch.full_like(parameter, value)
        optimizer.step()
        assert torch.isfinite(parameter).all()
        for tensor in optimizer.state[parameter].values():
            if isinstance(tensor, torch.Tensor):
                assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("mode", ["partial_kl", "full_kl"])
def test_kl_foam_checkpoint_restores_state_and_continues_identically(mode) -> None:
    torch.manual_seed(6)
    parameter = _matrix(dtype=torch.bfloat16)
    optimizer = KLFOAM(
        [parameter],
        lr=0.02,
        betas=(0.8, 0.9),
        eps=1e-8,
        weight_decay=0.0,
        precondition_frequency=2,
        tolerance=0.0,
        dtype=torch.float32,
        preconditioner_dtype=torch.float32,
        mode=mode,
    )
    for _ in range(3):
        parameter.grad = torch.randn_like(parameter)
        optimizer.step()

    checkpoint = copy.deepcopy(optimizer.state_dict())
    restored_parameter = torch.nn.Parameter(parameter.detach().clone())
    restored = KLFOAM([restored_parameter], lr=1.0, mode=mode)
    restored.load_state_dict(checkpoint)
    assert restored.state[restored_parameter]["foam_input_covariance"].dtype == torch.float32
    assert restored.state[restored_parameter]["moment1_ema"].dtype == torch.float32
    if mode == "partial_kl":
        assert restored.state[restored_parameter]["foam_raw_trace"].dtype == torch.float32

    torch.manual_seed(7)
    parameter.grad = torch.randn_like(parameter)
    restored_parameter.grad = parameter.grad.clone()
    optimizer.step()
    restored.step()
    torch.testing.assert_close(restored_parameter, parameter)


def test_skip_step_kl_foam_preserves_state_on_rejected_steps() -> None:
    parameter = _matrix(dtype=torch.float32)
    optimizer = SkipStepKLFOAM(
        [parameter],
        lr=0.02,
        weight_decay=0.1,
        precondition_frequency=2,
    )
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    before_parameter = parameter.detach().clone()
    before_state = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in optimizer.state[parameter].items()
    }
    parameter.grad = torch.full_like(parameter, 3.0)
    optimizer.latest_loss = torch.tensor(float("nan"))
    optimizer.step()

    assert optimizer.step_skipped.item() == 1.0
    torch.testing.assert_close(parameter, before_parameter)
    for key, value in before_state.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(optimizer.state[parameter][key], value)
        else:
            assert optimizer.state[parameter][key] == value


def test_kl_foam_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unknown FOAM mode"):
        FOAM([_matrix(dtype=torch.float32)], mode="typo")
