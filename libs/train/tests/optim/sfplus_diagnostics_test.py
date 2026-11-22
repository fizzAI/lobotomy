import copy
import math

import pytest
import torch
from torch import nn

from lobotomy.train.optim import ScheduleFreePlusAdamWConfig
from lobotomy.train.optim.sfplus_diagnostics import (
    SFPlusDiagnostics,
    _movement,
    prediction_metrics,
)


@pytest.mark.parametrize("mode", ["adamc", "hyperball"])
@pytest.mark.parametrize("clip_scale", [1.0, 0.125])
def test_diagnostics_observe_the_real_step_without_changing_it(mode, clip_scale):
    torch.manual_seed(5)
    model = nn.Linear(3, 2, bias=False)
    reference = copy.deepcopy(model)
    config = ScheduleFreePlusAdamWConfig(
        lr=0.02,
        betas=(0.8, 0.9),
        weight_decay_mode=mode,
        polyak_beta=0.5,
        sigma_factor=99999999,
    )
    optim, control = config.build(model), config.build(reference)
    diagnostics = SFPlusDiagnostics(model, optim)
    optim.train()
    control.train()
    for step in range(3):
        gradient = torch.arange(1.0, 7.0).reshape(2, 3) * (step + 1) * clip_scale
        for m, o in [(model, optim), (reference, control)]:
            m.weight.grad = gradient.clone()
            o.latest_gradient_scale = clip_scale
            o.latest_loss = torch.tensor(2.0)
        ready = diagnostics.before_step()
        assert ready == (step > 0)
        before = model.weight.detach().clone()
        optim.step()
        control.step()
        torch.testing.assert_close(model.weight, reference.weight, rtol=0, atol=0)
        for key, value in optim.state[model.weight].items():
            other = control.state[reference.weight][key]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, other, rtol=0, atol=0)
            else:
                assert value == other
        if not ready:
            continue
        metrics = diagnostics.after_step()
        # Compare the preview with the actual moments committed by the optimizer.
        state = optim.state[model.weight]
        vhat = state["moment2_ema"] / (1 - 0.9 ** state["_p_step"])
        denom = vhat.sqrt() + config.eps
        direction = state["moment1_ema"] / (1 - 0.8 ** state["_p_step"]) / denom
        scale = (
            float(state["hyperball_radius"]) / float(direction.norm())
            if mode == "hyperball"
            else 1.0
        )
        expected = float((gradient.square() / denom).sum()) * scale / clip_scale
        assert metrics["denominator/quadratic"] == pytest.approx(expected, rel=1e-5)
        assert metrics["denominator/quadratic_raw_gradient"] == pytest.approx(expected / clip_scale)
        expected_proxy = math.sqrt(math.pi / 2) * float(gradient.abs().sum()) * scale / clip_scale
        assert metrics["denominator/proxy"] == pytest.approx(expected_proxy, rel=1e-5)
        assert metrics["movement/y/relative_norm"] == pytest.approx(
            float((model.weight.detach() - before).norm() / before.norm()), rel=1e-5
        )
        assert metrics["step_accepted"] == 1
        assert metrics["loss"] == 2
        assert not diagnostics.snapshots


def test_movement_resolves_tiny_angles_and_zero_steps():
    a = torch.tensor([1.0, 0.0], dtype=torch.float64)
    b = torch.tensor([1.0, 1e-7], dtype=torch.float64)
    delta = b - a
    metrics = _movement(float(a @ a), float(delta @ delta), float(a @ delta))
    assert metrics["angle_deg"] == pytest.approx(math.degrees(math.atan(1e-7)))
    assert _movement(1.0, 0.0, 0.0)["angle_deg"] == 0
    assert _movement(0.0, 1.0, 0.0)["angle_defined"] == 0


def test_prediction_metrics_distinguish_function_change_from_logit_offset():
    logits = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 2.0, 0.0]]])
    metrics = prediction_metrics(logits, logits + 10)
    assert float(metrics["prediction/kl_before_after"]) == pytest.approx(0, abs=1e-6)
    assert float(metrics["prediction/top1_changed"]) == 0
    assert float(metrics["prediction/logit_change_rms"]) == 10


def test_diagnostics_record_zero_movement_on_a_rejected_step(monkeypatch):
    model = nn.Linear(3, 2, bias=False)
    optim = ScheduleFreePlusAdamWConfig(lr=0.01).build(model)
    diagnostics = SFPlusDiagnostics(model, optim)
    optim.train()
    model.weight.grad = torch.ones_like(model.weight)
    optim.latest_loss = torch.tensor(2.0)
    assert not diagnostics.before_step()
    assert not optim.state
    optim.step()
    optim.latest_loss = torch.tensor(2.0)
    assert diagnostics.before_step()

    def reject():
        optim._skip_decision = True
        return 0

    monkeypatch.setattr(optim, "get_step_factor", reject)
    optim.step()
    metrics = diagnostics.after_step()
    assert metrics["step_accepted"] == 0
    for state in ["x", "y", "z"]:
        assert metrics[f"movement/{state}/absolute_norm"] == 0
        assert metrics[f"movement/{state}/angle_deg"] == 0


def _run_sharded_diagnostics():
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    mesh = init_device_mesh("cpu", (2,))
    for mode in ["adamc", "hyperball"]:
        torch.manual_seed(12)
        full = nn.Linear(3, 2, bias=False)
        sharded = copy.deepcopy(full)
        sharded.weight = nn.Parameter(
            distribute_tensor(full.weight.detach().clone(), mesh, [Shard(0)])
        )
        cfg = ScheduleFreePlusAdamWConfig(lr=0.02, weight_decay_mode=mode, sigma_factor=99999999)
        optim, reference = cfg.build(sharded), cfg.build(full)
        observed, expected = SFPlusDiagnostics(sharded, optim), SFPlusDiagnostics(full, reference)
        optim.train()
        reference.train()
        for step in range(2):
            g = torch.arange(1.0, 7.0).reshape(2, 3) / 8
            sharded.weight.grad = distribute_tensor(g, mesh, [Shard(0)])
            full.weight.grad = g.clone()
            for o in [optim, reference]:
                o.latest_gradient_scale = 0.125
                o.latest_loss = torch.tensor(2.0)
            a, b = observed.before_step(), expected.before_step()
            assert a == b == bool(step)
            optim.step()
            reference.step()
            if a:
                actual, target = observed.after_step(), expected.after_step()
                for key in actual:
                    assert actual[key] == pytest.approx(target[key], rel=2e-4, abs=1e-6), key


@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_dtensor_diagnostics_match_unsharded_global_statistics():
    from lobotomy.modeling.testing import run_distributed_test

    run_distributed_test(
        _run_sharded_diagnostics, world_size=2, backend="gloo", start_method="spawn"
    )
