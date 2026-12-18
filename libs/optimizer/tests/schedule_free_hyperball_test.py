"""Hyperball paper update, SF identities, and normalized SF+ sizing."""

import copy
import math

import pytest
import torch

from lobotomy.optimizer import ScheduleFreeAdamW, ScheduleFreePlusAdamW

OPTIMIZERS = (ScheduleFreeAdamW, ScheduleFreePlusAdamW)


def test_hyperball_matches_paper_update_and_preserves_sf_averages():
    initial = torch.tensor([[1.0, -2.0], [3.0, 0.5]])
    p = torch.nn.Parameter(initial.clone())
    optimizer = ScheduleFreeAdamW(
        [p],
        lr=0.1,
        betas=(0.0, 0.0),
        eps=0.0,
        weight_decay_mode="hyperball",
        sf_beta=0.8,
        sf_beta_max=0.8,
        weight_lr_power=0.0,
    )
    radius = initial.norm()
    expected_average = initial.clone()
    expected_base = initial.clone()
    all_bases = []
    for t in range(1, 21):
        g = torch.tensor([[1.0, -2.0], [-3.0, 4.0]]) * (-1 if t % 3 == 0 else 1)
        p.grad = g
        # For beta1=beta2=eps=0, Adam's update is sign(g).
        update = g.sign()
        trial = expected_base - 0.1 * radius * update / update.norm()
        expected_base = radius * trial / trial.norm()
        all_bases.append(expected_base.clone())
        expected_average = torch.stack(all_bases).mean(0)
        expected_query = 0.8 * expected_average + 0.2 * expected_base
        optimizer.step()
        state = optimizer.state[p]
        torch.testing.assert_close(state["z"], expected_base)
        torch.testing.assert_close(state["x"], expected_average)
        torch.testing.assert_close(p, expected_query)
        assert state["z"].norm().item() == pytest.approx(radius.item(), rel=2e-6)
    assert optimizer.state[p]["x"].norm() < radius
    optimizer.eval()
    torch.testing.assert_close(p, expected_average)
    optimizer.train()
    torch.testing.assert_close(p, expected_query)


def test_sf_plus_polyak_denominator_includes_per_matrix_normalization():
    matrix = torch.nn.Parameter(torch.tensor([[3.0, 4.0]]))
    vector = torch.nn.Parameter(torch.tensor([2.0]))
    optimizer = ScheduleFreePlusAdamW(
        [
            {"params": [matrix], "weight_decay_mode": "hyperball"},
            {"params": [vector], "weight_decay_mode": "none"},
        ],
        betas=(0.0, 0.0),
        eps=0.0,
        polyak_beta=0.0,
        sf_beta=0.0,
    )
    matrix.grad = torch.tensor([[1.0, 2.0]])
    vector.grad = torch.tensor([3.0])
    optimizer.latest_loss = 2.0
    scale = 5 / math.sqrt(2)
    expected_eta = 2 / (math.sqrt(math.pi / 2) * (scale * 3 + 3))
    optimizer.step()
    assert optimizer.polyak_eta == pytest.approx(expected_eta)
    trial = torch.tensor([[3.0, 4.0]]) - expected_eta * scale
    expected_matrix = trial * (5 / trial.norm())
    torch.testing.assert_close(matrix, expected_matrix)
    torch.testing.assert_close(vector, torch.tensor([2 - expected_eta]))


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_radius_fp32_state_and_checkpoint_resume(optimizer_type, dtype):
    torch.manual_seed(17)
    p = torch.nn.Parameter(torch.randn(3, 4).to(dtype))
    optimizer = optimizer_type([p], lr=0.02, weight_decay_mode="hyperball")
    for _ in range(4):
        p.grad = torch.randn_like(p)
        optimizer.latest_loss = 1.0
        optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    restored_p = torch.nn.Parameter(p.detach().clone())
    restored = optimizer_type([restored_p])
    restored.load_state_dict(saved)
    restored.train()
    torch.testing.assert_close(restored_p, p, rtol=0, atol=0)
    assert restored.param_groups[0]["weight_decay_mode"] == "hyperball"
    for _ in range(4):
        p.grad = torch.randn_like(p)
        restored_p.grad = p.grad.clone()
        optimizer.latest_loss = restored.latest_loss = 1.0
        optimizer.step()
        restored.step()
        torch.testing.assert_close(p, restored_p, rtol=0, atol=0)
        for key in ("x", "z", "moment1_ema", "moment2_ema"):
            assert restored.state[restored_p][key].dtype == torch.float32
            torch.testing.assert_close(
                optimizer.state[p][key], restored.state[restored_p][key], rtol=0, atol=0
            )
        state = restored.state[restored_p]
        assert state["z"].norm().item() == pytest.approx(state["hyperball_radius"], rel=2e-6)


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
def test_zero_gradient_and_zero_trial_are_safe(optimizer_type):
    p = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = optimizer_type(
        [p],
        lr=1.0,
        betas=(0.0, 0.0),
        sf_beta=0.0,
        weight_decay_mode="hyperball",
    )
    # A fully radial step of relative length 1 has an undefined projected point.
    p.grad = torch.ones_like(p)
    optimizer.latest_loss = math.sqrt(math.pi / 2) * 4
    optimizer.step()
    torch.testing.assert_close(p, torch.ones_like(p))
    before = p.detach().clone()
    p.grad = torch.zeros_like(p)
    optimizer.latest_loss = 1.0
    optimizer.step()
    torch.testing.assert_close(p, before)
    assert torch.isfinite(optimizer.state[p]["z"]).all()


def test_sf_plus_clipping_does_not_increase_normalized_update():
    initial = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    optimizers = []
    for scale in (1.0, 0.125):
        p = torch.nn.Parameter(initial.clone())
        o = ScheduleFreePlusAdamW(
            [p],
            lr=0.02,
            betas=(0.0, 0.0),
            eps=0.0,
            polyak_beta=0.0,
            weight_decay_mode="hyperball",
            sf_beta=0.0,
        )
        optimizers.append((p, o, scale))
    for _ in range(5):
        for p, o, scale in optimizers:
            p.grad = torch.tensor([[1.0, -2.0], [3.0, -4.0]]) * scale
            o.latest_loss = 1.0
            o.latest_gradient_scale = scale
            o.step()
        torch.testing.assert_close(optimizers[0][0], optimizers[1][0])
        assert optimizers[0][1].polyak_eta == pytest.approx(optimizers[1][1].polyak_eta)


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
def test_rejected_step_does_not_advance_hyperball_state(optimizer_type):
    p = torch.nn.Parameter(torch.ones(2, 2))
    o = optimizer_type([p], weight_decay_mode="hyperball")
    p.grad = torch.ones_like(p)
    o.latest_loss = 1.0
    o.step()
    before = copy.deepcopy(o.state[p])
    query = p.detach().clone()
    p.grad = torch.full_like(p, 100.0)
    o.latest_loss = 2.0
    o.latest_grad_norm = float("inf")
    o.step()
    assert o.step_skipped.item() == 1
    torch.testing.assert_close(p, query, rtol=0, atol=0)
    for key, value in before.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(o.state[p][key], value, rtol=0, atol=0)
        elif not key.startswith("_schedule_free") and not key.startswith("_sf_"):
            assert o.state[p][key] == value


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
@pytest.mark.parametrize("mode,decay", [("adamc", 0.1**2 * 2), ("adamw", 0.1 * 2), ("none", 0.0)])
def test_conventional_decay_modes(optimizer_type, mode, decay):
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    o = optimizer_type([p], lr=0.1, weight_decay=2.0, weight_decay_mode=mode, sf_beta=0.0)
    o._init_state(p, o.param_groups[0])
    if optimizer_type is ScheduleFreePlusAdamW:
        # Nonzero prior metric enables an eta=1 step with no current gradient.
        o._polyak_ema = 1.0
        o._polyak_ema_count = 1
        o.latest_loss = 0.9 / 0.19
    p.grad = torch.zeros_like(p)
    o.step()
    torch.testing.assert_close(p, torch.tensor([1.0, 2.0]) * (1 - decay))


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
def test_legacy_checkpoint_defaults_to_adamc(optimizer_type):
    p = torch.nn.Parameter(torch.ones(2))
    o = optimizer_type([p])
    p.grad = torch.ones_like(p)
    o.latest_loss = 1.0
    o.step()
    saved = copy.deepcopy(o.state_dict())
    saved["param_groups"][0].pop("weight_decay_mode")
    restored = optimizer_type([torch.nn.Parameter(torch.ones(2))], weight_decay_mode="none")
    restored.load_state_dict(saved)
    assert restored.param_groups[0]["weight_decay_mode"] == "adamc"


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
def test_invalid_hyperball_configuration_is_rejected(optimizer_type):
    with pytest.raises(ValueError, match="only 2D"):
        optimizer_type([torch.nn.Parameter(torch.ones(2))], weight_decay_mode="hyperball")
    with pytest.raises(ValueError, match="replaces weight decay"):
        optimizer_type(
            [torch.nn.Parameter(torch.ones(2, 2))],
            weight_decay_mode="hyperball",
            weight_decay=0.1,
        )
    with pytest.raises(ValueError, match="Unknown weight_decay_mode"):
        optimizer_type([torch.nn.Parameter(torch.ones(2, 2))], weight_decay_mode="bogus")
    p = torch.nn.Parameter(torch.zeros(2, 2))
    o = optimizer_type([p], weight_decay_mode="hyperball")
    p.grad = torch.ones_like(p)
    o.latest_loss = 1.0
    with pytest.raises(ValueError, match="nonzero initial matrix norm"):
        o.step()


def test_sf_plus_correction_avoids_cancellation_between_large_dot_products():
    p = torch.nn.Parameter(torch.full((2, 2), 1024.0))
    o = ScheduleFreePlusAdamW([p])
    o._init_state(p, o.param_groups[0])
    o.state[p]["z"][0, 0] += 2**-13
    p.grad = torch.full_like(p, 4096.0)
    correction = o._schedule_free_correction(o._collect_schedule_free_state())
    assert correction.item() == 0.5


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
@pytest.mark.parametrize("radius", [None, 0.0, float("nan")])
def test_invalid_checkpoint_radius_is_rejected(optimizer_type, radius):
    p = torch.nn.Parameter(torch.ones(2, 2))
    o = optimizer_type([p], weight_decay_mode="hyperball")
    p.grad = torch.ones_like(p)
    o.latest_loss = 1.0
    o.step()
    saved = copy.deepcopy(o.state_dict())
    state = saved["state"][saved["param_groups"][0]["params"][0]]
    if radius is None:
        state.pop("hyperball_radius")
    else:
        state["hyperball_radius"] = radius
    restored = optimizer_type([torch.nn.Parameter(torch.ones(2, 2))])
    with pytest.raises(ValueError, match="finite positive radius"):
        restored.load_state_dict(saved)


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
def test_each_matrix_keeps_its_own_radius(optimizer_type):
    p = torch.nn.Parameter(torch.ones(2, 2))
    q = torch.nn.Parameter(torch.ones(2, 2) * 7)
    o = optimizer_type([p, q], lr=0.1, betas=(0.0, 0.0), weight_decay_mode="hyperball")
    g = torch.tensor([[1.0, -1.0], [1.0, -1.0]])
    p.grad, q.grad = g.clone(), g.clone() * 3
    o.latest_loss = 1.0
    o.step()
    assert o.state[p]["hyperball_radius"] == 2.0
    assert o.state[q]["hyperball_radius"] == 14.0
    torch.testing.assert_close(o.state[q]["z"], 7 * o.state[p]["z"])


def test_hyperball_respects_sf_plus_eta_cap():
    p = torch.nn.Parameter(torch.ones(2, 2))
    o = ScheduleFreePlusAdamW(
        [p],
        lr=1.0,
        weight_decay_mode="hyperball",
        max_eta=0.01,
        sf_beta=0.0,
    )
    p.grad = torch.tensor([[1.0, -1.0], [1.0, -1.0]])
    o.latest_loss = 100.0
    o.step()
    assert o.polyak_eta == 0.01
    trial = torch.ones(2, 2) - 0.01 * p.grad
    torch.testing.assert_close(p, trial * (2 / trial.norm()))
