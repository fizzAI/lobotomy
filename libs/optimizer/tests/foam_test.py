"""Tests for the matrix-only FOAM optimizer."""

from __future__ import annotations

import copy

import pytest
import torch

from lobotomy.optimizer import FOAM, SkipStepFOAM


def _matrix_parameter(dtype=torch.float64):
    return torch.nn.Parameter(
        torch.tensor(
            [[1.2, -0.7, 0.4], [0.3, 0.8, -1.1]],
            dtype=dtype,
        )
    )


def _reference_foam(
    initial,
    grads,
    *,
    lr,
    betas,
    eps,
    precondition_frequency,
    tolerance,
    correct_trace_bias=True,
    refresh_column_moments=True,
):
    """Literal Algorithm 1 implementation with optional bias and basis fixes."""
    beta1, beta2 = betas
    rows, cols = initial.shape
    weight = initial.clone()
    moment = torch.zeros_like(initial)
    row_moment = torch.zeros(rows, dtype=initial.dtype)
    column_moment = torch.zeros(cols, dtype=initial.dtype)
    covariance = torch.zeros((cols, cols), dtype=initial.dtype)
    orthogonal = torch.eye(cols, dtype=initial.dtype)

    for step, grad in enumerate(grads, start=1):
        covariance = beta2 * covariance + (1.0 - beta2) * (grad.T @ grad)
        refreshed_eigenvalues = None
        if step % precondition_frequency == 0:
            rotated = orthogonal.T @ covariance @ orthogonal
            off_diagonal = rotated - torch.diag(torch.diag(rotated))
            norm = torch.linalg.matrix_norm(rotated)
            ratio = 0.0 if norm == 0 else (torch.linalg.matrix_norm(off_diagonal) / norm).item()
            if tolerance == 0.0 or ratio > tolerance:
                refreshed_eigenvalues, orthogonal = torch.linalg.eigh(
                    covariance + 1e-30 * torch.eye(cols, dtype=initial.dtype)
                )

        moment = beta1 * moment + (1.0 - beta1) * grad
        rotated_grad = grad @ orthogonal
        rotated_moment = moment @ orthogonal
        row_moment = beta2 * row_moment + (1.0 - beta2) * rotated_grad.square().mean(dim=1)
        if refresh_column_moments and refreshed_eigenvalues is not None:
            column_moment = refreshed_eigenvalues.clamp_min(0) / rows
        else:
            column_moment = beta2 * column_moment + (1.0 - beta2) * rotated_grad.square().mean(
                dim=0
            )
        corrected_moment = rotated_moment / (1.0 - beta1**step)
        corrected_rows = row_moment / (1.0 - beta2**step)
        corrected_columns = column_moment / (1.0 - beta2**step)
        normalizer = corrected_rows.abs().sum() * corrected_columns.abs().sum()
        trace = covariance.trace()
        if correct_trace_bias:
            trace = trace / (1.0 - beta2**step)
        scale = trace / normalizer if normalizer > 0 else torch.tensor(0.0)
        second_moment = scale * corrected_rows.unsqueeze(1) * corrected_columns.unsqueeze(0)
        rotated_direction = corrected_moment / (second_moment.sqrt() + eps)
        weight = weight - lr * (rotated_direction @ orthogonal.T)
    return weight


def _state_snapshot(state):
    return {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in state.items()
    }


def test_foam_matches_literal_algorithm_without_basis_refresh() -> None:
    torch.manual_seed(0)
    parameter = _matrix_parameter()
    initial = parameter.detach().clone()
    grads = [torch.randn_like(initial) for _ in range(4)]
    optimizer = FOAM(
        [parameter],
        lr=0.15,
        betas=(0.8, 0.9),
        eps=1e-8,
        weight_decay=0.0,
        precondition_frequency=100,
        tolerance=0.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
    )

    for grad in grads:
        parameter.grad = grad
        optimizer.step()

    expected = _reference_foam(
        initial,
        grads,
        lr=0.15,
        betas=(0.8, 0.9),
        eps=1e-8,
        precondition_frequency=100,
        tolerance=0.0,
    )
    torch.testing.assert_close(parameter, expected, rtol=1e-12, atol=1e-12)
    state = optimizer.state[parameter]
    assert state["_foam_step"] == 4
    assert state["foam_row_second_moment"].shape == (2,)
    assert state["foam_column_second_moment"].shape == (3,)
    assert state["foam_input_covariance"].shape == (3, 3)
    assert state["foam_input_orthogonal"].shape == (3, 3)


def test_foam_matches_literal_algorithm_across_basis_refreshes() -> None:
    torch.manual_seed(1)
    parameter = _matrix_parameter()
    initial = parameter.detach().clone()
    grads = [torch.randn_like(initial) for _ in range(6)]
    optimizer = FOAM(
        [parameter],
        lr=0.1,
        betas=(0.7, 0.8),
        eps=1e-6,
        weight_decay=0.0,
        precondition_frequency=2,
        tolerance=0.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
    )

    for grad in grads:
        parameter.grad = grad
        optimizer.step()

    expected = _reference_foam(
        initial,
        grads,
        lr=0.1,
        betas=(0.7, 0.8),
        eps=1e-6,
        precondition_frequency=2,
        tolerance=0.0,
    )
    torch.testing.assert_close(parameter, expected, rtol=1e-11, atol=1e-11)
    state = optimizer.state[parameter]
    orthogonal = state["foam_input_orthogonal"]
    torch.testing.assert_close(
        orthogonal.T @ orthogonal,
        torch.eye(3, dtype=torch.float64),
        atol=1e-12,
        rtol=1e-12,
    )


def test_foam_flags_preserve_previous_behavior() -> None:
    torch.manual_seed(2)
    grads = [torch.randn(2, 3, dtype=torch.float64) for _ in range(5)]
    for correct_trace_bias in (True, False):
        for refresh_column_moments in (True, False):
            parameter = _matrix_parameter(torch.float64)
            initial = parameter.detach().clone()
            optimizer = FOAM(
                [parameter],
                lr=0.1,
                betas=(0.7, 0.8),
                eps=1e-6,
                weight_decay=0.0,
                precondition_frequency=2,
                tolerance=0.0,
                dtype=torch.float64,
                preconditioner_dtype=torch.float64,
                correct_trace_bias=correct_trace_bias,
                refresh_column_moments=refresh_column_moments,
            )
            for grad in grads:
                parameter.grad = grad
                optimizer.step()
            expected = _reference_foam(
                initial,
                grads,
                lr=0.1,
                betas=(0.7, 0.8),
                eps=1e-6,
                precondition_frequency=2,
                tolerance=0.0,
                correct_trace_bias=correct_trace_bias,
                refresh_column_moments=refresh_column_moments,
            )
            torch.testing.assert_close(parameter, expected, rtol=1e-11, atol=1e-11)


def test_foam_refreshed_column_moments_use_covariance_eigenvalues() -> None:
    gradient = torch.tensor(
        [[1.0, 0.2, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.7]],
        dtype=torch.float64,
    )
    parameter = torch.nn.Parameter(torch.zeros(3, 3, dtype=torch.float64))
    optimizer = FOAM(
        [parameter],
        lr=0.01,
        betas=(0.0, 0.5),
        weight_decay=0.0,
        precondition_frequency=1,
        tolerance=0.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
        refresh_column_moments=True,
    )
    parameter.grad = gradient
    optimizer.step()
    state = optimizer.state[parameter]
    covariance = state["foam_input_covariance"] + 1e-30 * torch.eye(3, dtype=torch.float64)
    eigenvalues = torch.linalg.eigvalsh(covariance)
    torch.testing.assert_close(
        state["foam_column_second_moment"],
        eigenvalues.clamp_min(0) / gradient.shape[0],
        rtol=1e-12,
        atol=1e-12,
    )
    rotated = gradient @ state["foam_input_orthogonal"]
    torch.testing.assert_close(
        state["foam_row_second_moment"],
        0.5 * rotated.square().mean(dim=1),
        rtol=1e-12,
        atol=1e-12,
    )


def test_foam_tolerance_skip_keeps_column_moment_ema() -> None:
    gradient = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    parameter = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.float64))
    optimizer = FOAM(
        [parameter],
        lr=0.01,
        betas=(0.0, 0.5),
        weight_decay=0.0,
        precondition_frequency=1,
        tolerance=1.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
        refresh_column_moments=True,
    )
    parameter.grad = gradient
    optimizer.step()
    state = optimizer.state[parameter]
    rotated = gradient @ state["foam_input_orthogonal"]
    torch.testing.assert_close(
        state["foam_column_second_moment"],
        0.5 * rotated.square().mean(dim=0),
        rtol=1e-12,
        atol=1e-12,
    )


def test_foam_rejects_column_refresh_for_kl_modes() -> None:
    with pytest.raises(ValueError, match="refresh_column_moments"):
        FOAM(
            [_matrix_parameter(torch.float64)],
            mode="partial_kl",
            refresh_column_moments=True,
        )
    # The default resolves to the previous behavior for KL modes.
    FOAM([_matrix_parameter(torch.float64)], mode="partial_kl")


def test_foam_trace_match_and_rank_one_second_moment() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.float64))
    gradient = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], dtype=torch.float64)
    optimizer = FOAM(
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
    covariance = state["foam_input_covariance"]
    scale = covariance.trace() / (rows.abs().sum() * columns.abs().sum())
    second_moment = scale * rows.unsqueeze(1) * columns.unsqueeze(0)
    torch.testing.assert_close(second_moment, gradient.square(), rtol=1e-12, atol=1e-12)
    # With beta1 = beta2 = 0, the update is the sign of a rank-one gradient.
    torch.testing.assert_close(
        parameter,
        -0.1 * gradient.sign(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_foam_skips_scheduled_eigendecomposition_above_tolerance() -> None:
    gradient = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    parameter = torch.nn.Parameter(torch.zeros(3, 3, dtype=torch.float64))
    optimizer = FOAM(
        [parameter],
        lr=0.01,
        betas=(0.0, 0.5),
        weight_decay=0.0,
        precondition_frequency=1,
        tolerance=1.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
    )
    parameter.grad = gradient
    optimizer.step()
    state = optimizer.state[parameter]
    torch.testing.assert_close(
        state["foam_input_orthogonal"],
        torch.eye(3, dtype=torch.float64),
    )
    assert state["_foam_step"] == 1


def test_foam_refreshes_basis_at_scheduled_step_with_zero_tolerance() -> None:
    parameter = torch.nn.Parameter(torch.zeros(3, 3, dtype=torch.float64))
    first_gradient = torch.tensor(
        [[1.0, 0.2, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.7]],
        dtype=torch.float64,
    )
    optimizer = FOAM(
        [parameter],
        lr=0.01,
        betas=(0.0, 0.5),
        weight_decay=0.0,
        precondition_frequency=1,
        tolerance=0.0,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
    )
    parameter.grad = first_gradient
    optimizer.step()
    state = optimizer.state[parameter]
    covariance = state["foam_input_covariance"]
    orthogonal = state["foam_input_orthogonal"]
    rotated = orthogonal.T @ covariance @ orthogonal
    torch.testing.assert_close(rotated, torch.diag(torch.diag(rotated)), atol=1e-12, rtol=1e-12)


def test_foam_checkpoint_restores_state_and_continues_identically() -> None:
    parameter = _matrix_parameter(dtype=torch.bfloat16)
    optimizer = FOAM(
        [parameter],
        lr=0.02,
        betas=(0.8, 0.9),
        eps=1e-8,
        weight_decay=0.0,
        precondition_frequency=2,
        tolerance=0.0,
        dtype=torch.float32,
        preconditioner_dtype=torch.float32,
    )
    for multiplier in (1.0, 0.7, -0.4):
        parameter.grad = torch.full_like(parameter, multiplier)
        optimizer.step()

    checkpoint = copy.deepcopy(optimizer.state_dict())
    restored_parameter = torch.nn.Parameter(parameter.detach().clone())
    restored = FOAM([restored_parameter], lr=1.0)
    restored.load_state_dict(checkpoint)

    original_state = optimizer.state[parameter]
    restored_state = restored.state[restored_parameter]
    assert restored_state["moment1_ema"].dtype == torch.float32
    assert restored_state["foam_row_second_moment"].dtype == torch.float32
    assert restored_state["foam_input_covariance"].dtype == torch.float32
    assert restored_state["foam_input_orthogonal"].dtype == torch.float32
    for key, value in original_state.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(restored_state[key], value)
        else:
            assert restored_state[key] == value

    parameter.grad = torch.full_like(parameter, 0.3)
    restored_parameter.grad = parameter.grad.clone()
    optimizer.step()
    restored.step()
    torch.testing.assert_close(restored_parameter, parameter)


def test_foam_old_checkpoint_groups_get_new_option_defaults() -> None:
    parameter = _matrix_parameter(torch.float32)
    optimizer = FOAM(
        [parameter],
        lr=0.02,
        weight_decay=0.0,
        precondition_frequency=2,
        tolerance=0.0,
    )
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    checkpoint = copy.deepcopy(optimizer.state_dict())
    for group in checkpoint["param_groups"]:
        group.pop("correct_trace_bias", None)
        group.pop("refresh_column_moments", None)
    restored_parameter = torch.nn.Parameter(parameter.detach().clone())
    restored = FOAM([restored_parameter], lr=1.0)
    restored.load_state_dict(checkpoint)
    assert restored.param_groups[0]["correct_trace_bias"] is True
    assert restored.param_groups[0]["refresh_column_moments"] is True
    parameter.grad = torch.full_like(parameter, 0.3)
    restored_parameter.grad = parameter.grad.clone()
    optimizer.step()
    restored.step()
    torch.testing.assert_close(restored_parameter, parameter)


def test_skip_step_foam_preserves_state_on_rejected_steps() -> None:
    parameter = _matrix_parameter(dtype=torch.float32)
    optimizer = SkipStepFOAM(
        [parameter],
        lr=0.02,
        weight_decay=0.1,
        precondition_frequency=2,
        tolerance=0.0,
    )

    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    before_parameter = parameter.detach().clone()
    before_state = _state_snapshot(optimizer.state[parameter])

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


def test_foam_auxiliary_adamw_group_updates_vectors() -> None:
    matrix = _matrix_parameter(dtype=torch.float32)
    vector = torch.nn.Parameter(torch.zeros(3, dtype=torch.float32))
    initial_vector = vector.detach().clone()
    optimizer = FOAM(
        [
            {"params": [matrix], "algorithm": "foam"},
            {"params": [vector], "algorithm": "adamw"},
        ],
        lr=0.1,
        weight_decay=0.0,
    )
    matrix.grad = torch.ones_like(matrix)
    vector.grad = torch.ones_like(vector)
    optimizer.step()

    assert optimizer.state[matrix]["_foam_step"] == 1
    assert optimizer.state[vector]["step"] == 1
    assert "foam_input_covariance" not in optimizer.state[vector]
    assert not torch.equal(vector, initial_vector)
    assert torch.isfinite(matrix).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": -1.0},
        {"betas": (0.9, 1.0)},
        {"eps": -1.0},
        {"weight_decay": -1.0},
        {"precondition_frequency": 0},
        {"tolerance": -1.0},
    ],
)
def test_foam_validates_hyperparameters(kwargs) -> None:
    with pytest.raises(
        ValueError, match=r"lr|betas|eps|weight_decay|precondition_frequency|tolerance"
    ):
        FOAM([_matrix_parameter(dtype=torch.float32)], **kwargs)


def test_foam_rejects_non_matrix_parameters_by_default() -> None:
    with pytest.raises(ValueError, match="requires every parameter to be 2D"):
        FOAM([torch.nn.Parameter(torch.ones(4))])


def test_foam_hyperball_projects_matrix_to_initial_norm() -> None:
    parameter = _matrix_parameter(dtype=torch.float32)
    initial_norm = parameter.norm()
    optimizer = FOAM(
        [parameter],
        lr=0.1,
        weight_decay_mode="hyperball",
        tolerance=0.0,
    )
    for _ in range(3):
        parameter.grad = torch.randn_like(parameter)
        optimizer.step()
    torch.testing.assert_close(parameter.norm(), initial_norm)


def test_foam_zero_normalizer_with_nonzero_trace_stays_finite() -> None:
    from lobotomy.optimizer.algorithms.foam import foam_direction

    state: dict[str, object] = {
        "foam_input_covariance": torch.eye(6, dtype=torch.float32),
        "foam_input_orthogonal": torch.eye(6, dtype=torch.float32),
        "moment1_ema": torch.ones(4, 6, dtype=torch.float32),
        "foam_row_second_moment": torch.zeros(4, dtype=torch.float32),
        "foam_column_second_moment": torch.zeros(6, dtype=torch.float32),
    }
    direction, denominator = foam_direction(
        torch.zeros(4, 6, dtype=torch.float32),
        state,
        betas=(0.9, 0.99),
        step=2,
        eps=1e-8,
        precondition_frequency=10,
        tolerance=0.0,
        mode="foam",
        correct_trace_bias=False,
    )
    assert torch.isfinite(direction).all()
    assert torch.isfinite(denominator).all()


@pytest.mark.parametrize("weight_decay_mode", ["adamw", "none"])
@pytest.mark.parametrize("correct_trace_bias", [True, False])
def test_foam_batched_step_matches_sequential(
    weight_decay_mode: str, correct_trace_bias: bool
) -> None:
    from lobotomy.optimizer.algorithms.foam import foam_step, foam_step_batched, init_foam_state

    torch.manual_seed(7)
    params_b = [torch.nn.Parameter(torch.randn(8, 12)) for _ in range(4)]
    params_s = [torch.nn.Parameter(p.detach().clone()) for p in params_b]
    states_b: list[dict[str, object]] = [{} for _ in params_b]
    states_s: list[dict[str, object]] = [{} for _ in params_s]
    for p, s in zip(params_b, states_b, strict=True):
        init_foam_state(s, p, dtype=torch.float32, preconditioner_dtype=torch.float32, mode="foam")
    for p, s in zip(params_s, states_s, strict=True):
        init_foam_state(s, p, dtype=torch.float32, preconditioner_dtype=torch.float32, mode="foam")
    with torch.no_grad():
        for _ in range(3):
            grads = [torch.randn_like(p) for p in params_b]
            foam_step_batched(
                params_b,
                grads,
                states_b,
                lr=0.01,
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=0.1,
                weight_decay_mode=weight_decay_mode,  # type: ignore[arg-type]
                step_factor=1.0,
                correct_trace_bias=correct_trace_bias,
            )
            for p, g, s in zip(params_s, grads, states_s, strict=True):
                foam_step(
                    p,
                    g,
                    s,
                    lr=0.01,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                    weight_decay=0.1,
                    precondition_frequency=10,
                    tolerance=0.0,
                    weight_decay_mode=weight_decay_mode,  # type: ignore[arg-type]
                    step_factor=1.0,
                    mode="foam",
                    correct_trace_bias=correct_trace_bias,
                )
    for pb, ps, sb, ss in zip(params_b, params_s, states_b, states_s, strict=True):
        torch.testing.assert_close(pb, ps, atol=1e-6, rtol=1e-5)
        assert sb["_foam_step"] == ss["_foam_step"]
        for key in (
            "foam_input_covariance",
            "moment1_ema",
            "foam_row_second_moment",
            "foam_column_second_moment",
        ):
            torch.testing.assert_close(sb[key], ss[key], atol=1e-6, rtol=1e-5)
