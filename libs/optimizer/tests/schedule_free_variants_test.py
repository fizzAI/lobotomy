"""Behavioral boundary between Schedule-Free and ScheduleFree+."""

from __future__ import annotations

import pytest
import torch

from lobotomy.optimizer import (
    ScheduleFreeAdamW,
    ScheduleFreePlusAdamW,
    ScheduleFreePlusOptimizer,
)


def test_schedule_free_steps_without_a_reported_loss() -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    kwargs = {"lr": 0.01, "weight_decay": 0.0, "sf_beta": 0.0}
    optimizer = ScheduleFreeAdamW([parameter], **kwargs)
    parameter.grad = torch.ones_like(parameter)

    optimizer.step()

    assert optimizer._step_count == 1
    assert not torch.equal(parameter, torch.ones_like(parameter))
    assert not hasattr(optimizer, "polyak_beta")


def test_schedule_free_plus_requires_loss_and_inherits_fixed_variant() -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = ScheduleFreePlusAdamW([parameter], lr=1.0, weight_decay=0.0, sf_beta=0.0)
    parameter.grad = torch.ones_like(parameter)

    optimizer.step()

    assert optimizer._step_count == 0
    assert torch.equal(parameter, torch.ones_like(parameter))
    assert isinstance(optimizer, ScheduleFreeAdamW)
    assert isinstance(optimizer, ScheduleFreePlusOptimizer)

    optimizer.latest_loss = torch.tensor(1.0)
    optimizer.step()
    assert optimizer._step_count == 1


def test_fixed_schedule_free_checkpoint_restores_outer_loop_configuration() -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = ScheduleFreeAdamW(
        [parameter],
        lr=0.01,
        weight_decay=0.0,
        sf_beta=0.2,
        sf_beta_max=0.8,
        anneal_steps=10,
    )
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    restored_parameter = torch.nn.Parameter(torch.ones(2, 2))
    restored = ScheduleFreeAdamW([restored_parameter])
    restored.load_state_dict(optimizer.state_dict())

    assert restored._step_count == 1
    assert restored.sf_beta == pytest.approx(0.2)
    assert restored.sf_beta_max == pytest.approx(0.8)
    assert restored.anneal_steps == 10
