"""Regressions for loss freshness, spike history, checkpoints, and devices."""

import pytest
import torch

from lobotomy.optimizer import (
    NoOpOptimizer,
    ScheduleFreeAdamW,
    ScheduleFreePlusAdamW,
    SkipStepAdamW,
    SkipStepLion,
    SkipStepMuon,
)


def test_plus_requires_a_new_loss_for_each_update() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = ScheduleFreePlusAdamW([parameter], sf_beta=0.0, polyak_beta=0.0, weight_decay=0.0)
    parameter.grad = torch.ones_like(parameter)
    optimizer.latest_loss = 1.0
    optimizer.step()
    after_first_step = parameter.detach().clone()

    parameter.grad = torch.ones_like(parameter)
    optimizer.latest_gradient_scale = 0.25
    optimizer.step()
    assert optimizer._step_count == 1
    assert optimizer.latest_gradient_scale == 0.25
    torch.testing.assert_close(parameter, after_first_step)

    optimizer.latest_loss = 1.0
    optimizer.step()
    assert optimizer._step_count == 2
    assert optimizer.latest_gradient_scale == 1.0


def test_plus_nonfinite_loss_reports_a_skipped_step() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = ScheduleFreePlusAdamW([parameter])
    parameter.grad = torch.ones_like(parameter)
    optimizer.latest_loss = float("nan")
    optimizer.latest_gradient_scale = 0.25

    optimizer.step()

    assert optimizer._step_count == 0
    assert optimizer.step_skipped.item() == 1.0
    assert optimizer.latest_gradient_scale == 1.0
    torch.testing.assert_close(parameter, torch.tensor([1.0]))


def test_rejected_spikes_do_not_weaken_the_next_decision() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = SkipStepAdamW([parameter], rolling_interval_length=8, sigma_factor=3)
    for _ in range(8):
        parameter.grad = torch.ones_like(parameter)
        optimizer.latest_loss = 1.0
        optimizer.step()

    before_spikes = parameter.detach().clone()
    for _ in range(3):
        parameter.grad = torch.ones_like(parameter)
        optimizer.latest_loss = 1000.0
        optimizer.step()
        assert optimizer.step_skipped.item() == 1.0
        torch.testing.assert_close(parameter, before_spikes)
        assert optimizer._loss_stats.mean_std_prev()[0] == 1.0


def test_checkpoint_restores_skip_threshold_with_its_window() -> None:
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = SkipStepAdamW([parameter], rolling_interval_length=4, sigma_factor=1)
    for _ in range(4):
        optimizer.latest_loss = 1.0
        optimizer.step()

    restored_parameter = torch.nn.Parameter(torch.ones(1))
    restored = SkipStepAdamW([restored_parameter])
    restored.load_state_dict(optimizer.state_dict())

    assert restored.rolling_interval_length == 4
    assert restored.sigma_factor == 1
    restored_parameter.grad = torch.ones_like(restored_parameter)
    restored.latest_loss = 100.0
    restored.step()
    assert restored.step_skipped.item() == 1.0


def test_zero_learning_rate_and_epsilon_leave_parameters_unchanged() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = ScheduleFreeAdamW([parameter], lr=0.0, eps=0.0)
    parameter.grad = torch.ones_like(parameter)

    optimizer.step()

    assert optimizer._step_count == 1
    torch.testing.assert_close(parameter, torch.tensor([1.0]))


@pytest.mark.parametrize("length", [-1, 0])
def test_invalid_rolling_window_is_rejected_at_construction(length: int) -> None:
    with pytest.raises(ValueError, match="rolling_interval_length"):
        SkipStepAdamW([torch.nn.Parameter(torch.ones(1))], rolling_interval_length=length)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires CPU and MPS")
@pytest.mark.parametrize(
    "optimizer_type", [SkipStepAdamW, SkipStepLion, SkipStepMuon, NoOpOptimizer]
)
def test_skip_optimizers_accept_mixed_device_groups(optimizer_type) -> None:
    shape = (2, 3) if optimizer_type is SkipStepMuon else (2,)
    mps_parameter = torch.nn.Parameter(torch.ones(shape, device="mps"))
    cpu_parameter = torch.nn.Parameter(torch.ones(shape))
    optimizer = optimizer_type([mps_parameter, cpu_parameter])
    mps_parameter.grad = torch.ones_like(mps_parameter)
    cpu_parameter.grad = torch.ones_like(cpu_parameter)

    optimizer.step()

    assert optimizer.step_skipped.item() == 0.0
    assert torch.isfinite(mps_parameter).all()
    assert torch.isfinite(cpu_parameter).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires CPU and MPS")
def test_plus_reduces_mixed_device_statistics() -> None:
    cpu_parameter = torch.nn.Parameter(torch.ones(2))
    mps_parameter = torch.nn.Parameter(torch.ones(2, device="mps"))
    optimizer = ScheduleFreePlusAdamW([cpu_parameter, mps_parameter])
    cpu_parameter.grad = torch.ones_like(cpu_parameter)
    mps_parameter.grad = torch.ones_like(mps_parameter)
    optimizer.latest_loss = 1.0

    optimizer.step()

    assert optimizer._step_count == 1
    assert torch.isfinite(cpu_parameter).all()
    assert torch.isfinite(mps_parameter).all()
