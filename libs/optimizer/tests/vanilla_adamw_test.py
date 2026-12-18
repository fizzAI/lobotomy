"""Tests for conventional AdamW without step skipping."""

from __future__ import annotations

import pytest
import torch

from lobotomy.optimizer import AdamW


def test_adamw_matches_torch_with_parameter_groups_and_missing_gradients() -> None:
    generator = torch.Generator().manual_seed(17)
    initial = [torch.randn(3, 4, dtype=torch.float64, generator=generator) for _ in range(2)]
    reference_params = [torch.nn.Parameter(value.clone()) for value in initial]
    actual_params = [torch.nn.Parameter(value.clone()) for value in initial]

    def groups(params):
        return [
            {"params": [params[0]], "lr": 0.003, "weight_decay": 0.02},
            {"params": [params[1]], "lr": 0.01, "betas": (0.7, 0.95)},
        ]

    reference = torch.optim.AdamW(groups(reference_params), betas=(0.9, 0.999), eps=1e-7)
    actual = AdamW(groups(actual_params), betas=(0.9, 0.999), eps=1e-7)

    for step in range(8):
        for index, (expected_param, actual_param) in enumerate(
            zip(reference_params, actual_params)
        ):
            grad = (
                None
                if index == 1 and step in (2, 5)
                else torch.randn(expected_param.shape, dtype=torch.float64, generator=generator)
            )
            expected_param.grad = None if grad is None else grad.clone()
            actual_param.grad = None if grad is None else grad.clone()
        reference.step()
        actual.step()

    for expected_param, actual_param in zip(reference_params, actual_params):
        torch.testing.assert_close(actual_param, expected_param, rtol=1e-12, atol=1e-12)
        expected_state = reference.state[expected_param]
        actual_state = actual.state[actual_param]
        assert actual_state["step"] == int(expected_state["step"].item())
        torch.testing.assert_close(actual_state["moment1_ema"], expected_state["exp_avg"])
        torch.testing.assert_close(actual_state["moment2_ema"], expected_state["exp_avg_sq"])


def test_adamw_closure_returns_loss_and_updates_parameter() -> None:
    parameter = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = AdamW([parameter], lr=0.1, weight_decay=0.0)

    def closure():
        optimizer.zero_grad()
        loss = parameter.square().sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)

    assert loss.item() == pytest.approx(4.0)
    assert parameter.item() < 2.0
    assert optimizer.state[parameter]["step"] == 1


def test_adamw_supports_per_group_decay_modes_and_state_dtype() -> None:
    initial = torch.tensor([2.0, -3.0], dtype=torch.float32)
    adamw_param = torch.nn.Parameter(initial.clone())
    adamc_param = torch.nn.Parameter(initial.clone())
    optimizer = AdamW(
        [
            {"params": [adamw_param], "weight_decay_mode": "adamw"},
            {"params": [adamc_param], "weight_decay_mode": "adamc"},
        ],
        lr=0.2,
        weight_decay=0.3,
        dtype=torch.float64,
    )
    adamw_param.grad = torch.zeros_like(adamw_param)
    adamc_param.grad = torch.zeros_like(adamc_param)

    optimizer.step()

    torch.testing.assert_close(adamw_param, initial * (1 - 0.2 * 0.3))
    torch.testing.assert_close(adamc_param, initial * (1 - 0.2**2 * 0.3))
    assert optimizer.state[adamw_param]["moment1_ema"].dtype == torch.float64
    assert optimizer.state[adamc_param]["moment2_ema"].dtype == torch.float64
