"""Tests for selectable AdamW and AdamC weight decay."""

from __future__ import annotations

import pytest
import torch

from lobotomy.optimizer import Lion, Muon, SkipStepAdamW, SkipStepMuon
from lobotomy.optimizer.algorithms.weight_decay import (
    apply_decay,
    decoupled_decay,
    separate_iterate_adamc_decay,
)
from lobotomy.optimizer.optimizers.adamw import adamw_step
from lobotomy.optimizer.optimizers.muon import muon_step


def test_decoupled_decay_uses_one_power_of_lr() -> None:
    initial = torch.tensor([2.0, -3.0], dtype=torch.float64)
    parameter = initial.clone()

    decoupled_decay(parameter, lr=0.123, weight_decay=0.456)

    torch.testing.assert_close(parameter, initial * (1 - 0.123 * 0.456))


def test_adamc_decay_updates_a_distinct_target_from_the_query() -> None:
    query = torch.tensor([2.0, 3.0])
    initial_target = torch.tensor([0.5, -0.25])
    target = initial_target.clone()

    separate_iterate_adamc_decay(query, target, alpha=0.5, weight_decay=0.1)

    torch.testing.assert_close(target, initial_target - 0.5**2 * 0.1 * query)
    torch.testing.assert_close(query, torch.tensor([2.0, 3.0]))


@pytest.mark.parametrize(
    ("mode", "expected_lr_power"),
    [("adamw", 1), ("adamc", 2)],
)
def test_apply_decay_selects_lr_power(mode, expected_lr_power: int) -> None:
    initial = torch.tensor([2.0, -3.0])
    parameter = initial.clone()
    lr = 0.2
    weight_decay = 0.3

    apply_decay(
        parameter,
        mode=mode,
        lr=lr,
        weight_decay=weight_decay,
    )

    expected = initial * (1 - lr**expected_lr_power * weight_decay)
    torch.testing.assert_close(parameter, expected)


@pytest.mark.parametrize("mode", ["adamw", "adamc"])
def test_apply_decay_honors_zero_step_factor(mode: str) -> None:
    parameter = torch.tensor([2.0, -3.0])
    initial = parameter.clone()

    apply_decay(
        parameter,
        mode=mode,
        lr=0.2,
        weight_decay=0.3,
        step_factor=torch.tensor(0.0),
    )

    torch.testing.assert_close(parameter, initial)


def test_apply_decay_validates_mode_even_when_decay_is_zero() -> None:
    with pytest.raises(ValueError, match="Unknown weight_decay_mode"):
        apply_decay(
            torch.ones(1),
            mode="typo",
            lr=0.1,
            weight_decay=0.0,
        )


def _run_adamw_step(mode: str) -> torch.Tensor:
    parameter = torch.tensor([2.0, -3.0])
    zeros = torch.zeros_like(parameter)
    adamw_step(
        parameter,
        zeros,
        lr=0.2,
        betas=(0.9, 0.99),
        eps=1e-8,
        weight_decay=0.3,
        moment1_ema=zeros.clone(),
        moment2_ema=zeros.clone(),
        step=0,
        step_factor=torch.tensor(1.0),
        weight_decay_mode=mode,
    )
    return parameter


def test_adamw_step_can_select_adamc_decay() -> None:
    initial = torch.tensor([2.0, -3.0])

    adamw_parameter = _run_adamw_step("adamw")
    adamc_parameter = _run_adamw_step("adamc")

    torch.testing.assert_close(adamw_parameter, initial * (1 - 0.2 * 0.3))
    torch.testing.assert_close(adamc_parameter, initial * (1 - 0.2**2 * 0.3))


def test_adamw_optimizer_supports_per_group_decay_modes() -> None:
    adamw_parameter = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    adamc_parameter = torch.nn.Parameter(adamw_parameter.detach().clone())
    optimizer = SkipStepAdamW(
        [
            {"params": [adamw_parameter], "weight_decay_mode": "adamw"},
            {"params": [adamc_parameter], "weight_decay_mode": "adamc"},
        ],
        lr=0.2,
        weight_decay=0.3,
    )
    adamw_parameter.grad = torch.zeros_like(adamw_parameter)
    adamc_parameter.grad = torch.zeros_like(adamc_parameter)

    optimizer.step()

    initial = torch.tensor([2.0, -3.0])
    torch.testing.assert_close(adamw_parameter, initial * (1 - 0.2 * 0.3))
    torch.testing.assert_close(adamc_parameter, initial * (1 - 0.2**2 * 0.3))
    assert [group["weight_decay_mode"] for group in optimizer.param_groups] == [
        "adamw",
        "adamc",
    ]


def test_lion_optimizer_can_select_adamc_decay() -> None:
    initial = torch.tensor([2.0, -3.0])
    parameter = torch.nn.Parameter(initial.clone())
    optimizer = Lion(
        [parameter],
        lr=0.2,
        weight_decay=0.3,
        weight_decay_mode="adamc",
    )
    parameter.grad = torch.zeros_like(parameter)

    optimizer.step()

    torch.testing.assert_close(parameter, initial * (1 - 0.2**2 * 0.3))


def _run_muon_step(mode: str, weight_decay: float) -> torch.Tensor:
    parameter = torch.tensor([[2.0, -3.0], [4.0, -5.0]])
    gradient = torch.tensor([[0.1, 0.2], [-0.3, 0.4]])
    muon_step(
        parameter,
        gradient,
        lr=0.2,
        weight_decay=weight_decay,
        weight_decay_mode=mode,
        mu=0.0,
        nesterov=False,
        ns_steps=1,
        epsilon=1e-8,
        ns_method="gram",
        momentum_buffer=torch.zeros_like(parameter),
        step_factor=torch.tensor(1.0),
        lr_adjust_ratio=2.0,
    )
    return parameter


def test_muon_adamc_uses_shape_adjusted_update_step_size() -> None:
    initial = torch.tensor([[2.0, -3.0], [4.0, -5.0]])
    without_decay = _run_muon_step("adamw", weight_decay=0.0)
    adamw_parameter = _run_muon_step("adamw", weight_decay=0.3)
    adamc_parameter = _run_muon_step("adamc", weight_decay=0.3)

    torch.testing.assert_close(
        adamw_parameter - without_decay,
        -initial * (0.2 * 0.3),
    )
    torch.testing.assert_close(
        adamc_parameter - without_decay,
        -initial * ((0.2 * 2.0) ** 2 * 0.3),
    )


def _run_muon_optimizer(optimizer_type, mode: str, weight_decay: float) -> torch.Tensor:
    parameter = torch.nn.Parameter(torch.tensor([[2.0, -3.0], [4.0, -5.0]]))
    optimizer = optimizer_type(
        [parameter],
        lr=0.2,
        adjust_lr=None,
        weight_decay=weight_decay,
        weight_decay_mode=mode,
        ns_steps=1,
    )
    parameter.grad = torch.tensor([[0.1, 0.2], [-0.3, 0.4]])
    optimizer.step()
    return parameter.detach()


@pytest.mark.parametrize("optimizer_type", [Muon, SkipStepMuon])
def test_muon_optimizers_apply_selected_decay_mode(optimizer_type) -> None:
    initial = torch.tensor([[2.0, -3.0], [4.0, -5.0]])
    without_decay = _run_muon_optimizer(optimizer_type, "adamw", 0.0)
    adamw_parameter = _run_muon_optimizer(optimizer_type, "adamw", 0.3)
    adamc_parameter = _run_muon_optimizer(optimizer_type, "adamc", 0.3)

    torch.testing.assert_close(
        adamw_parameter - without_decay,
        -initial * (0.2 * 0.3),
    )
    torch.testing.assert_close(
        adamc_parameter - without_decay,
        -initial * (0.2**2 * 0.3),
    )


def test_muon_preserves_decay_mode_when_routing_non_matrix_parameters() -> None:
    matrix = torch.nn.Parameter(torch.zeros(2, 2))
    vector = torch.nn.Parameter(torch.zeros(2))

    optimizer = Muon(
        [matrix, vector],
        weight_decay_mode="adamc",
    )

    assert {group["algorithm"] for group in optimizer.param_groups} == {
        "muon",
        "adamw",
    }
    assert {group["weight_decay_mode"] for group in optimizer.param_groups} == {"adamc"}


@pytest.mark.parametrize("optimizer_name", ["adamw", "lion", "muon"])
def test_optimizers_reject_unknown_decay_mode(optimizer_name: str) -> None:
    parameter = torch.nn.Parameter(torch.zeros(2, 2))

    with pytest.raises(ValueError, match="Unknown weight_decay_mode"):
        if optimizer_name == "adamw":
            SkipStepAdamW([parameter], weight_decay_mode="typo")
        elif optimizer_name == "lion":
            Lion([parameter], weight_decay_mode="typo")
        else:
            Muon([parameter], weight_decay_mode="typo")


def test_decay_mode_is_checkpoint_safe() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2, 2))
    optimizer = Muon([parameter], weight_decay_mode="adamc")

    state_dict = optimizer.state_dict()

    assert state_dict["param_groups"][0]["weight_decay_mode"] == "adamc"


def test_old_checkpoint_without_decay_mode_defaults_to_adamw() -> None:
    original_parameter = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    original = SkipStepAdamW(
        [original_parameter],
        lr=0.2,
        weight_decay=0.3,
    )
    old_state_dict = original.state_dict()
    old_state_dict["param_groups"][0].pop("weight_decay_mode")

    restored_parameter = torch.nn.Parameter(original_parameter.detach().clone())
    restored = SkipStepAdamW(
        [restored_parameter],
        lr=0.2,
        weight_decay=0.3,
        weight_decay_mode="adamc",
    )
    restored.load_state_dict(old_state_dict)
    restored_parameter.grad = torch.zeros_like(restored_parameter)

    restored.step()

    torch.testing.assert_close(
        restored_parameter,
        original_parameter.detach() * (1 - 0.2 * 0.3),
    )
    assert restored.param_groups[0]["weight_decay_mode"] == "adamw"
