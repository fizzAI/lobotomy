"""Regression coverage for optimizer state and rejected-step behavior."""

import pytest
import torch

from lobotomy.optimizer import ScheduleFreeAdamW, ScheduleFreePlusAdamW, SkipStepAdamW, muon_step


def test_grad_norm_spike_skips_without_loss_history() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = SkipStepAdamW([parameter], rolling_interval_length=4, sigma_factor=1)
    for _ in range(3):
        optimizer.latest_grad_norm = torch.tensor(1.0)

    parameter.grad = torch.ones_like(parameter)
    optimizer.latest_grad_norm = torch.tensor(10.0)
    optimizer.step()

    assert optimizer.latest_loss is None
    assert optimizer.step_skipped.item() == 1.0
    torch.testing.assert_close(parameter, torch.tensor([1.0]))


def test_rejected_functional_muon_step_preserves_momentum() -> None:
    parameter = torch.randn(2, 3)
    original_parameter = parameter.clone()
    gradient = torch.randn_like(parameter)
    momentum = torch.randn_like(parameter)
    original_momentum = momentum.clone()

    muon_step(
        parameter,
        gradient,
        lr=0.02,
        weight_decay=0.1,
        mu=0.95,
        nesterov=True,
        ns_steps=2,
        epsilon=1e-8,
        ns_method="gram",
        momentum_buffer=momentum,
        step_factor=torch.tensor(0.0),
    )

    torch.testing.assert_close(parameter, original_parameter)
    torch.testing.assert_close(momentum, original_momentum)


@pytest.mark.parametrize("max_eta", [-1.0, float("inf"), float("nan")])
def test_schedule_free_plus_rejects_invalid_eta_cap(max_eta: float) -> None:
    parameter = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="max_eta must be finite and >= 0"):
        ScheduleFreePlusAdamW([parameter], max_eta=max_eta)


def test_schedule_free_plus_rejects_invalid_eta_cap_in_checkpoint() -> None:
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = ScheduleFreePlusAdamW([parameter])
    parameter.grad = torch.ones_like(parameter)
    optimizer.latest_loss = torch.tensor(1.0)
    optimizer.step()
    checkpoint = optimizer.state_dict()
    checkpoint["state"][0]["_sf_max_eta"] = -1.0
    checkpoint["state"][0]["_sf_max_eta_is_none"] = False

    restored = ScheduleFreePlusAdamW([torch.nn.Parameter(torch.ones(1))])
    with pytest.raises(ValueError, match="max_eta must be finite and >= 0"):
        restored.load_state_dict(checkpoint)


def test_fixed_schedule_free_empty_steps_do_not_consume_warmup() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = ScheduleFreeAdamW([parameter], lr=0.01, warmup_steps=10, sf_beta=0.0)
    for _ in range(10):
        optimizer.step()

    assert optimizer._step_count == 0
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert optimizer._step_count == 1
    assert optimizer._last_alpha == pytest.approx(0.001)


def test_plus_empty_step_keeps_gradient_scale_for_next_update() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = ScheduleFreePlusAdamW([parameter], sf_beta=0.0)
    optimizer.latest_loss = torch.tensor(1.0)
    optimizer.latest_gradient_scale = 0.5
    optimizer.step()

    assert optimizer._step_count == 0
    assert optimizer.latest_gradient_scale == 0.5

    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert optimizer._step_count == 1
    assert optimizer._last_gradient_scale == 0.5


def test_skip_stats_checkpoint_before_parameter_state_exists() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = SkipStepAdamW([parameter], rolling_interval_length=4)
    for _ in range(3):
        optimizer.latest_loss = torch.tensor(1.0)
        optimizer.latest_grad_norm = torch.tensor(2.0)
    checkpoint = optimizer.state_dict()

    assert checkpoint["state"] == {}
    restored_parameter = torch.nn.Parameter(torch.tensor([1.0]))
    restored = SkipStepAdamW([restored_parameter], rolling_interval_length=4)
    restored.load_state_dict(checkpoint)
    assert len(restored._loss_stats) == 3
    assert len(restored._grad_norm_stats) == 3

    restored_parameter.grad = torch.ones_like(restored_parameter)
    restored.step()
    assert "moment1_ema" in restored.state[restored_parameter]


def test_old_skip_stats_checkpoint_still_loads() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = SkipStepAdamW([parameter], rolling_interval_length=4)
    parameter.grad = torch.ones_like(parameter)
    optimizer.latest_loss = torch.tensor(1.0)
    optimizer.step()
    checkpoint = optimizer.state_dict()
    stats = checkpoint.pop("_skip_step_stats")
    checkpoint["state"][0]["_skip_step_loss_stats"] = stats["loss"]
    checkpoint["state"][0]["_skip_step_grad_norm_stats"] = stats["grad_norm"]

    restored_parameter = torch.nn.Parameter(torch.tensor([1.0]))
    restored = SkipStepAdamW([restored_parameter], rolling_interval_length=4)
    restored.load_state_dict(checkpoint)
    assert len(restored._loss_stats) == 1
