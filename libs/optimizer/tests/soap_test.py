"""Tests for the matrix-only SOAP optimizer."""

from __future__ import annotations

import copy

import pytest
import torch

from lobotomy.optimizer import SOAP, SkipStepSOAP


def _matrix_parameter(dtype=torch.float64):
    return torch.nn.Parameter(
        torch.tensor(
            [[1.2, -0.7, 0.4], [0.3, 0.8, -1.1]],
            dtype=dtype,
        )
    )


def test_soap_first_gradient_only_initializes_the_preconditioner() -> None:
    parameter = _matrix_parameter()
    initial = parameter.detach().clone()
    gradient = torch.tensor(
        [[0.4, -0.2, 0.7], [-0.3, 0.9, 0.1]],
        dtype=parameter.dtype,
    )
    parameter.grad = gradient

    optimizer = SOAP(
        [parameter],
        lr=0.2,
        betas=(0.8, 0.9),
        shampoo_beta=0.0,
        weight_decay=0.0,
        precondition_frequency=10,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
    )
    optimizer.step()

    state = optimizer.state[parameter]
    torch.testing.assert_close(parameter, initial)
    assert state["_soap_step"] == 0
    torch.testing.assert_close(state["soap_left_covariance"], gradient @ gradient.T)
    torch.testing.assert_close(state["soap_right_covariance"], gradient.T @ gradient)
    assert state["soap_left_orthogonal"].shape == (2, 2)
    assert state["soap_right_orthogonal"].shape == (3, 3)
    torch.testing.assert_close(state["moment1_ema"], torch.zeros_like(parameter))
    torch.testing.assert_close(state["moment2_ema"], torch.zeros_like(parameter))


def test_soap_second_step_matches_adam_in_the_initial_eigenbasis() -> None:
    parameter = _matrix_parameter()
    initial = parameter.detach().clone()
    first_gradient = torch.tensor(
        [[0.4, -0.2, 0.7], [-0.3, 0.9, 0.1]],
        dtype=parameter.dtype,
    )
    second_gradient = torch.tensor(
        [[-0.6, 0.5, 0.2], [0.8, -0.1, 0.9]],
        dtype=parameter.dtype,
    )
    optimizer = SOAP(
        [parameter],
        lr=0.2,
        betas=(0.0, 0.0),
        shampoo_beta=0.0,
        eps=1e-12,
        weight_decay=0.0,
        precondition_frequency=100,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
    )

    parameter.grad = first_gradient
    optimizer.step()
    state = optimizer.state[parameter]
    left = state["soap_left_orthogonal"]
    right = state["soap_right_orthogonal"]

    parameter.grad = second_gradient
    optimizer.step()

    projected = left.T @ second_gradient @ right
    expected_direction = left @ (projected / (projected.abs() + 1e-12)) @ right.T
    torch.testing.assert_close(
        parameter,
        initial - 0.2 * expected_direction,
        rtol=1e-10,
        atol=1e-10,
    )
    torch.testing.assert_close(state["moment1_ema"], second_gradient)
    torch.testing.assert_close(state["moment2_ema"], projected.square())
    assert state["_soap_step"] == 1


def test_soap_refreshes_the_basis_at_the_requested_frequency() -> None:
    parameter = _matrix_parameter()
    first_gradient = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=parameter.dtype)
    second_gradient = torch.tensor([[0.0, 0.0, 0.1], [0.0, 0.0, 1.0]], dtype=parameter.dtype)
    optimizer = SOAP(
        [parameter],
        lr=0.01,
        betas=(0.0, 0.5),
        shampoo_beta=0.0,
        weight_decay=0.0,
        precondition_frequency=1,
        dtype=torch.float64,
        preconditioner_dtype=torch.float64,
    )

    parameter.grad = first_gradient
    optimizer.step()
    old_left = optimizer.state[parameter]["soap_left_orthogonal"].clone()
    old_right = optimizer.state[parameter]["soap_right_orthogonal"].clone()

    parameter.grad = second_gradient
    optimizer.step()
    state = optimizer.state[parameter]

    assert state["_soap_step"] == 1
    assert not torch.allclose(state["soap_left_orthogonal"], old_left)
    assert not torch.allclose(state["soap_right_orthogonal"], old_right)
    torch.testing.assert_close(
        state["soap_left_orthogonal"].T @ state["soap_left_orthogonal"],
        torch.eye(2, dtype=parameter.dtype),
        atol=1e-10,
        rtol=1e-10,
    )
    torch.testing.assert_close(
        state["soap_right_orthogonal"].T @ state["soap_right_orthogonal"],
        torch.eye(3, dtype=parameter.dtype),
        atol=1e-10,
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    ("weight_decay_mode", "expected_factor"),
    [("adamw", 1.0 - 0.2 * 0.5), ("adamc", 1.0 - 0.2**2 * 0.5)],
)
def test_soap_applies_decoupled_weight_decay(
    weight_decay_mode: str,
    expected_factor: float,
) -> None:
    parameter = _matrix_parameter()
    initial = parameter.detach().clone()
    optimizer = SOAP(
        [parameter],
        lr=0.2,
        betas=(0.0, 0.0),
        shampoo_beta=0.0,
        eps=1e-8,
        weight_decay=0.5,
        weight_decay_mode=weight_decay_mode,
        precondition_frequency=100,
    )

    parameter.grad = torch.ones_like(parameter)
    optimizer.step()  # Initialize SOAP; no update is applied.
    parameter.grad = torch.zeros_like(parameter)
    optimizer.step()

    torch.testing.assert_close(parameter, initial * expected_factor)


def test_soap_checkpoint_restores_state_and_continues_identically() -> None:
    parameter = _matrix_parameter(dtype=torch.bfloat16)
    optimizer = SOAP(
        [parameter],
        lr=0.02,
        betas=(0.8, 0.9),
        shampoo_beta=0.7,
        weight_decay=0.0,
        precondition_frequency=2,
        dtype=torch.float32,
        preconditioner_dtype=torch.float32,
    )
    for multiplier in (1.0, 0.7, -0.4):
        parameter.grad = torch.full_like(parameter, multiplier)
        optimizer.step()

    checkpoint = copy.deepcopy(optimizer.state_dict())
    restored_parameter = torch.nn.Parameter(parameter.detach().clone())
    restored = SOAP([restored_parameter], lr=1.0)
    restored.load_state_dict(checkpoint)

    original_state = optimizer.state[parameter]
    restored_state = restored.state[restored_parameter]
    assert restored_state["moment1_ema"].dtype == torch.float32
    assert restored_state["soap_left_covariance"].dtype == torch.float32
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


def test_skip_step_soap_preserves_state_on_rejected_steps() -> None:
    parameter = _matrix_parameter(dtype=torch.float32)
    optimizer = SkipStepSOAP(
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


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": -1.0},
        {"betas": (0.9, 1.0)},
        {"shampoo_beta": 1.0},
        {"precondition_frequency": 0},
    ],
)
def test_soap_validates_hyperparameters(kwargs) -> None:
    with pytest.raises(ValueError):
        SOAP([_matrix_parameter(dtype=torch.float32)], **kwargs)


def test_soap_rejects_non_matrix_parameters() -> None:
    with pytest.raises(ValueError, match="requires every parameter to be 2D"):
        SOAP([torch.nn.Parameter(torch.ones(4))])
