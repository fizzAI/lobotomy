"""Regression tests for optimizer audit findings."""

from __future__ import annotations

import io
import math

import pytest
import torch

from lobotomy.optimizer import (
    Muon,
    ScheduleFreePlusAdamW,
    SkipStepMuon,
)
from lobotomy.optimizer.algorithms.newton_schulz import (
    gram_newton_schulz,
    standard_newton_schulz,
    zeropower_via_newtonschulz5,
)
from lobotomy.optimizer.optimizers import muon as muon_module
from lobotomy.optimizer.optimizers.muon import MuonAdjustLRStrategy


def _step_schedule_free(optimizer, parameter, loss: float = 1.0) -> None:
    parameter.grad = torch.ones_like(parameter)
    optimizer.latest_loss = torch.tensor(loss)
    optimizer.step()


def test_schedule_free_checkpoint_restores_config_before_annealed_beta() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = ScheduleFreePlusAdamW(
        [parameter],
        sf_beta=0.2,
        sf_beta_max=0.8,
        anneal_steps=10,
        polyak_beta=0.3,
    )
    _step_schedule_free(optimizer, parameter)
    _step_schedule_free(optimizer, parameter)
    state_dict = optimizer.state_dict()

    restored_parameter = torch.nn.Parameter(torch.zeros(2))
    restored = ScheduleFreePlusAdamW(
        [restored_parameter],
        sf_beta=0.9,
        sf_beta_max=0.95,
        anneal_steps=0,
        polyak_beta=0.9,
    )
    restored.load_state_dict(state_dict)

    tau = optimizer._step_count / 10
    expected = 1.0 - math.exp((1.0 - tau) * math.log1p(-0.2) + tau * math.log1p(-0.8))
    assert restored.sf_beta == pytest.approx(0.2)
    assert restored.sf_beta_max == pytest.approx(0.8)
    assert restored.anneal_steps == 10
    assert restored.polyak_beta == pytest.approx(0.3)
    assert restored._beta_tilde == pytest.approx(expected)


def test_schedule_free_checkpoint_roundtrips_zero_max_eta() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = ScheduleFreePlusAdamW([parameter], max_eta=0.0)
    _step_schedule_free(optimizer, parameter)

    restored_parameter = torch.nn.Parameter(torch.zeros(2))
    restored = ScheduleFreePlusAdamW([restored_parameter], max_eta=None)
    restored.load_state_dict(optimizer.state_dict())

    assert restored.max_eta == 0.0


@pytest.mark.parametrize("optimizer_type", [Muon, SkipStepMuon])
def test_muon_state_dict_loads_with_weights_only(optimizer_type) -> None:
    parameter = torch.nn.Parameter(torch.zeros(2, 2))
    optimizer = optimizer_type(
        [
            {
                "params": [parameter],
                "adjust_lr": MuonAdjustLRStrategy.rms_norm,
            }
        ]
    )
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    buffer.seek(0)

    loaded = torch.load(buffer, weights_only=True)
    assert loaded["param_groups"][0]["adjust_lr"] == "rms_norm"


def test_schedule_free_adamw_uses_paper_recipe_defaults() -> None:
    optimizer = ScheduleFreePlusAdamW([torch.nn.Parameter(torch.zeros(1))])
    assert optimizer.sf_beta == pytest.approx(0.9)
    assert optimizer.polyak_beta == pytest.approx(0.9)


def test_schedule_free_adamw_matches_paper_algorithm_one() -> None:
    """Check every Algorithm 1 state sequence against a literal scalar loop."""
    torch.manual_seed(7)
    parameter = torch.nn.Parameter(torch.randn(3, 4))
    reference = parameter.detach().clone()
    target = torch.randn_like(reference)
    optimizer = ScheduleFreePlusAdamW(
        [parameter],
        lr=1.0,
        betas=(0.9, 0.95),
        weight_decay=5.0,
        sf_beta=0.8,
        sf_beta_max=0.965,
        anneal_steps=12,
        polyak_beta=0.9,
        warmup_steps=3,
        c_warmup_steps=6,
        r=1.0,
        weight_lr_power=2.0,
        rolling_interval_length=10_000,
    )

    x = reference.clone()
    z = reference.clone()
    moment1_ema = torch.zeros_like(reference)
    moment2_ema = torch.zeros_like(reference)
    polyak_ema = 0.0
    gamma_max = 1e-8
    weight_sum = 0.0

    for step in range(1, 21):
        loss = 0.5 * (parameter - target).square().sum()
        optimizer.latest_loss = loss
        loss.backward()

        gradient = reference - target
        reference_loss = 0.5 * gradient.square().sum().item()
        tau = min(step / 12, 1.0)
        sf_beta = 1.0 - math.exp((1.0 - tau) * math.log1p(-0.8) + tau * math.log1p(-0.965))
        correction = sf_beta * torch.dot(gradient.flatten(), (z - x).flatten()).item()
        l1 = gradient.abs().sum().item() * math.sqrt(math.pi / 2.0)
        polyak_ema = 0.9 * polyak_ema + 0.1 * l1
        corrected_ema = polyak_ema / (1.0 - 0.9**step)
        eta = max(0.0, reference_loss + correction) / corrected_ema
        alpha = min(step / 3, 1.0) * eta
        gamma_max = max(gamma_max, alpha)

        if step <= 6:
            averaging_weight = 1.0
        else:
            weight = step * gamma_max**2
            weight_sum += weight
            averaging_weight = weight / weight_sum

        z.add_(reference, alpha=-(alpha * alpha * 5.0))
        moment1_ema.lerp_(gradient, 0.1)
        moment2_ema.mul_(0.95).addcmul_(gradient, gradient, value=0.05)
        adam_denominator = (moment2_ema / (1.0 - 0.95**step)).sqrt().add_(1e-8)
        z.addcdiv_(
            moment1_ema,
            adam_denominator,
            value=-(alpha / (1.0 - 0.9**step)),
        )
        x.lerp_(z, averaging_weight)
        reference = x.lerp(z, 1.0 - sf_beta)

        optimizer.step()
        optimizer.zero_grad()
        state = optimizer.state[parameter]
        torch.testing.assert_close(parameter, reference, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(state["x"], x, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(state["z"], z, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(state["moment1_ema"], moment1_ema, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(state["moment2_ema"], moment2_ema, rtol=2e-6, atol=2e-6)
        assert optimizer.polyak_eta == pytest.approx(eta, rel=2e-6)


def test_schedule_free_adamw_rejects_distinct_group_learning_rates() -> None:
    parameters = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
    optimizer = ScheduleFreePlusAdamW(
        [
            {"params": [parameters[0]], "lr": 1.0},
            {"params": [parameters[1]], "lr": 0.5},
        ],
        lr=1.0,
    )
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.latest_loss = torch.tensor(1.0)

    with pytest.raises(ValueError, match="one shared lr"):
        optimizer.step()


def test_schedule_free_closure_supplies_latest_loss() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = ScheduleFreePlusAdamW([parameter], sf_beta=0.0, polyak_beta=0.0, weight_decay=0.0)

    def closure():
        optimizer.zero_grad()
        loss = parameter.square().sum()
        loss.backward()
        return loss

    returned_loss = optimizer.step(closure)

    assert returned_loss.item() == pytest.approx(1.0)
    assert optimizer._step_count == 1
    assert optimizer.latest_loss is not None


def test_batched_muon_routes_through_optional_kernel_entrypoint(monkeypatch) -> None:
    seen_shapes = []

    def fake_zeropower(value, **_kwargs):
        seen_shapes.append(tuple(value.shape))
        return value

    monkeypatch.setattr(muon_module, "zeropower_via_newtonschulz5", fake_zeropower)
    parameters = [torch.nn.Parameter(torch.zeros(2, 3)) for _ in range(2)]
    optimizer = Muon(parameters, adjust_lr=None, weight_decay=0.0)
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    assert seen_shapes == [(2, 2, 3)]


def test_muon_batching_separates_dtype() -> None:
    parameters = [
        torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.float32)),
        torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.float64)),
    ]
    optimizer = Muon(parameters, adjust_lr=None, weight_decay=0.0)
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    assert all(torch.isfinite(parameter).all() for parameter in parameters)


@pytest.mark.parametrize("function", [gram_newton_schulz, standard_newton_schulz])
def test_newton_schulz_preserves_input_dtype(function) -> None:
    value = torch.randn(4, 8, dtype=torch.float64)
    assert function(value).dtype == torch.float64


@pytest.mark.parametrize("function", [gram_newton_schulz, standard_newton_schulz])
def test_newton_schulz_does_not_mutate_fp32_input(function) -> None:
    value = torch.randn(4, 8, dtype=torch.float32)
    original = value.clone()
    function(value)
    torch.testing.assert_close(value, original)


def test_standard_newton_schulz_accepts_batches() -> None:
    value = torch.randn(3, 4, 8)
    result = zeropower_via_newtonschulz5(value, method="standard")
    assert result.shape == value.shape
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("optimizer_type", [Muon, SkipStepMuon])
def test_muon_rejects_more_steps_than_published_coefficients(optimizer_type) -> None:
    parameter = torch.nn.Parameter(torch.zeros(2, 2))
    with pytest.raises(ValueError, match="ns_steps must be between 1 and 5"):
        optimizer_type([parameter], ns_steps=6)
