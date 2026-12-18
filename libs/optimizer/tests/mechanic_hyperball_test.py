"""Projected Mechanic: radius constraints, scale sensitivity, and resumes."""

import copy
import math

import pytest
import torch

from lobotomy.optimizer import (
    AdamW,
    MechanicAdamW,
    MechanicMuon,
    MechanicOptimizer,
    Muon,
    SkipStepAdamW,
)
from lobotomy.optimizer.algorithms.hyperball import (
    hyperball_projection_jvp,
    project_hyperball_query,
)


@pytest.mark.parametrize("optimizer_type,base_type", [(MechanicAdamW, AdamW), (MechanicMuon, Muon)])
@pytest.mark.parametrize("store_delta", [True, False])
def test_projected_mechanic_matches_autograd_scale_reference(
    optimizer_type, base_type, store_delta
):
    torch.manual_seed(32)
    params = [torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float64)) for _ in range(2)]
    params.append(torch.nn.Parameter(torch.randn(3, dtype=torch.float64)))
    expected = [torch.nn.Parameter(p.detach().clone()) for p in params]
    kwargs = dict(lr=0.8, weight_decay=0.7, weight_decay_mode="hyperball")
    if optimizer_type is MechanicMuon:
        kwargs.update(ns_method="standard", adjust_lr=None, nesterov=True)
    betas, s_init, eps, decay = (0.9, 0.99), 0.03, 1e-8, 0.01
    actual = optimizer_type(
        params,
        store_delta=store_delta,
        mechanic_betas=betas,
        s_init=s_init,
        s_decay=decay,
        **kwargs,
    )
    base = base_type(expected, **kwargs)
    references = [p.detach().clone() for p in params]
    radii = [p.detach().norm() for p in params[:2]]
    deltas = [torch.zeros_like(p) for p in params]
    query_norms = [p.detach().norm() for p in params[:2]]
    scales, maximum, variance, reward = ([0.0] * len(betas) for _ in range(4))
    for step in range(12):
        before = [p.detach().clone() for p in expected]
        gradients = [torch.randn_like(p) for p in params]
        old_scale = sum(scales)
        if not store_delta:
            unprojected = [
                x * norm / radius for x, norm, radius in zip(before[:2], query_norms, radii)
            ]
            unprojected.append(before[2])
            deltas = [(x - ref) / (old_scale + eps) for x, ref in zip(unprojected, references)]
        else:
            unprojected = [ref + old_scale * d for ref, d in zip(references, deltas)]

        # Differentiate the independently expressed projected loss w.r.t. scale,
        # rather than repeating the implementation's analytic Jacobian.
        scale = torch.tensor(old_scale, dtype=torch.float64, requires_grad=True)
        objective = scale * 0
        raw_norm = torch.cat([g.flatten() for g in gradients]).norm()
        query_norm = torch.cat([x.flatten() for x in before]).norm()
        regularizer = decay * old_scale * raw_norm / (query_norm + eps)
        for i, (d, v, g) in enumerate(zip(deltas, unprojected, gradients)):
            trial = v + (scale - old_scale) * d
            query = radii[i] * trial / trial.norm() if i < 2 else trial
            objective = objective + (query * g).sum()
            if i == 2:
                objective = objective + regularizer * (query * before[i]).sum()
        h = float(torch.autograd.grad(objective, scale)[0])
        for p, q, g in zip(params, expected, gradients):
            p.grad = g.clone()
            q.grad = g.clone()
        base.step()
        deltas = [d + (q.detach() - x) for d, q, x in zip(deltas, expected, before)]
        for i, beta in enumerate(betas):
            maximum[i] = max(beta * maximum[i], abs(h) + eps)
            variance[i] = beta**2 * variance[i] + h**2
            reward[i] = max(0, beta * reward[i] - scales[i] * h)
            scales[i] = (maximum[i] * s_init / len(betas) + reward[i]) / (
                math.sqrt(variance[i]) + eps
            )
        with torch.no_grad():
            for i, (p, reference, d) in enumerate(zip(expected, references, deltas)):
                trial = reference + sum(scales) * d
                if i < 2:
                    query_norms[i] = trial.norm()
                    trial = trial * radii[i] / query_norms[i]
                p.copy_(trial)
        actual.step()
        assert actual.scale == pytest.approx(sum(scales), rel=1e-10)
        for i, (p, q) in enumerate(zip(params, expected)):
            torch.testing.assert_close(p, q, rtol=1e-10, atol=1e-10)
            if i < 2:
                torch.testing.assert_close(p.norm(), radii[i], rtol=1e-12, atol=1e-12)
        assert "hyperball_query_norm" not in actual.state[params[2]]


@pytest.mark.parametrize("optimizer_type", [MechanicAdamW, MechanicMuon])
@pytest.mark.parametrize("store_delta", [True, False])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
def test_fixed_radii_checkpoint_resume_and_inactive_parameters(optimizer_type, store_delta, dtype):
    torch.manual_seed(42)
    params = [torch.nn.Parameter(torch.randn(3, 4).to(dtype)) for _ in range(3)]
    params.append(torch.nn.Parameter(torch.randn(3).to(dtype)))
    kwargs = (
        {"ns_method": "standard"} if optimizer_type is MechanicMuon else {"dtype": torch.float32}
    )
    optimizer = optimizer_type(
        params, store_delta=store_delta, weight_decay_mode="hyperball", s_init=0.0234, **kwargs
    )
    radii = [
        p.detach().to(torch.float64 if dtype == torch.float64 else torch.float32).norm()
        for p in params[:3]
    ]
    for step in range(8):
        for i, p in enumerate(params):
            p.grad = None if (i == 1 and step in (0, 3, 4)) else torch.randn_like(p)
        previous = params[1].detach().clone()
        optimizer.step()
        if params[1].grad is None:
            torch.testing.assert_close(params[1], previous, rtol=0, atol=0)
        for p, radius in zip(params[:3], radii):
            tolerance = (
                0.004 if dtype == torch.bfloat16 else 0.001 if dtype == torch.float16 else 1e-6
            )
            torch.testing.assert_close(
                p.detach().float().norm(), radius.float(), rtol=tolerance, atol=tolerance
            )
    saved = copy.deepcopy(optimizer.state_dict())
    untouched = copy.deepcopy(saved)
    refs = [torch.nn.Parameter(p.detach().clone()) for p in params]
    # Restoring should select the saved Hyperball groups and store_delta mode.
    restored = optimizer_type(refs, store_delta=not store_delta, **kwargs)
    restored.load_state_dict(saved)
    for p, q in zip(params[:3], refs[:3]):
        assert (
            restored.base_optimizer.state[q]["hyperball_radius"]
            == optimizer.base_optimizer.state[p]["hyperball_radius"]
        )
        for key in ("hyperball_query_norm", "hyperball_applied_scale"):
            assert restored.state[q][key].dtype == (
                torch.float64 if dtype == torch.float64 else torch.float32
            )
            torch.testing.assert_close(
                restored.state[q][key], optimizer.state[p][key], rtol=0, atol=0
            )
    for _ in range(4):
        for p, q in zip(params, refs):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        optimizer.step()
        restored.step()
        assert optimizer.scale == restored.scale
        for p, q in zip(params, refs):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
    torch.testing.assert_close(
        saved["_mechanic"]["tuner"]["s"], untouched["_mechanic"]["tuner"]["s"], rtol=0, atol=0
    )
    for saved_state, original in zip(saved["state"].values(), untouched["state"].values()):
        for key in saved_state:
            torch.testing.assert_close(saved_state[key], original[key], rtol=0, atol=0)


def test_projection_sensitivity_matches_autograd_and_finite_difference():
    torch.manual_seed(1)
    trial = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    direction = torch.randn_like(trial)
    radius = 1.3
    _, expected = torch.autograd.functional.jvp(lambda v: radius * v / v.norm(), trial, direction)
    actual = hyperball_projection_jvp(trial.detach(), direction, radius)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    epsilon = 1e-6
    high = radius * (trial + epsilon * direction) / (trial + epsilon * direction).norm()
    low = radius * (trial - epsilon * direction) / (trial - epsilon * direction).norm()
    torch.testing.assert_close(actual, (high - low) / (2 * epsilon), rtol=1e-8, atol=1e-9)
    # Scaling in the radial direction cannot change a point on the sphere.
    torch.testing.assert_close(
        hyperball_projection_jvp(trial.detach(), trial.detach(), radius),
        torch.zeros_like(trial),
        rtol=0,
        atol=1e-15,
    )


@pytest.mark.parametrize("optimizer_type", [MechanicAdamW, MechanicMuon])
@pytest.mark.parametrize("case", ["zero_radius", "zero_gradient", "zero_lr"])
def test_degenerate_first_step_is_finite_noop(optimizer_type, case):
    p = torch.nn.Parameter(torch.zeros(2, 3) if case == "zero_radius" else torch.ones(2, 3))
    kwargs = {"ns_method": "standard"} if optimizer_type is MechanicMuon else {}
    optimizer = optimizer_type(
        [p], weight_decay_mode="hyperball", lr=0 if case == "zero_lr" else 1, **kwargs
    )
    p.grad = torch.zeros_like(p) if case == "zero_gradient" else torch.ones_like(p)
    previous = p.detach().clone()
    optimizer.step()
    torch.testing.assert_close(p, previous, rtol=0, atol=0)
    assert math.isfinite(optimizer.scale)
    optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    optimizer.step()
    assert torch.isfinite(p).all()


def test_zero_trial_keeps_query_and_has_zero_sensitivity():
    fallback = torch.ones(2, 3, dtype=torch.float64)
    trial = torch.zeros_like(fallback)
    query, norm = project_hyperball_query(trial, fallback.norm(), fallback=fallback)
    torch.testing.assert_close(query, fallback, rtol=0, atol=0)
    assert norm == 0
    torch.testing.assert_close(hyperball_projection_jvp(trial, fallback, fallback.norm()), trial)


@pytest.mark.parametrize("store_delta", [True, False])
def test_cancelled_mechanic_query_can_resume_from_zero_unprojected_norm(store_delta):
    p = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float64))
    optimizer = MechanicAdamW(
        [p],
        lr=2,
        s_init=0.5,
        mechanic_betas=(0.9,),
        weight_decay_mode="hyperball",
        store_delta=store_delta,
    )
    p.grad = torch.ones_like(p)
    # BASE flips p to -p, so reference + 0.5 * (-2*p) is exactly zero.
    optimizer.step()
    torch.testing.assert_close(p, torch.ones_like(p), rtol=0, atol=0)
    assert optimizer.state[p]["hyperball_query_norm"] == 0
    optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    optimizer.step()
    torch.testing.assert_close(p, -torch.ones_like(p), rtol=0, atol=0)
    assert math.isfinite(optimizer.scale)


def test_generic_wrapper_honors_existing_base_radius_and_skip_state():
    p = torch.nn.Parameter(torch.randn(3, 4))
    base = SkipStepAdamW([p], weight_decay_mode="hyperball", rolling_interval_length=2)
    p.grad = torch.randn_like(p)
    base.step()
    radius = base.state[p]["hyperball_radius"]
    optimizer = MechanicOptimizer(base, s_init=0.03, store_delta=False)
    optimizer.step()
    torch.testing.assert_close(p.norm(), torch.tensor(radius))
    before = p.detach().clone()
    saved = copy.deepcopy(optimizer.state_dict())
    base.latest_loss = float("nan")
    optimizer.step()
    assert optimizer.step_count == saved["_mechanic"]["step"]
    torch.testing.assert_close(p, before, rtol=0, atol=0)
    for key, value in optimizer.state[p].items():
        torch.testing.assert_close(value, saved["state"][0][key], rtol=0, atol=0)


def test_hyperball_group_can_be_added_and_ignores_weight_decay():
    p = torch.nn.Parameter(torch.randn(3))
    q = torch.nn.Parameter(torch.randn(3, 4))
    reference = torch.nn.Parameter(q.detach().clone())
    actual = MechanicAdamW([p], s_init=0.01)
    actual.add_param_group({"params": [q], "weight_decay_mode": "hyperball", "weight_decay": 5})
    expected = MechanicAdamW(
        [reference], s_init=0.01, weight_decay_mode="hyperball", weight_decay=0
    )
    for _ in range(5):
        q.grad = torch.randn_like(q)
        reference.grad = q.grad.clone()
        actual.step()
        expected.step()
        torch.testing.assert_close(q, reference, rtol=0, atol=0)
    assert p not in actual.state


@pytest.mark.parametrize(
    "bad_key,bad_value",
    [
        ("hyperball_radius", -1),
        ("hyperball_radius", float("nan")),
        ("hyperball_query_norm", -1),
        ("hyperball_applied_scale", float("inf")),
    ],
)
def test_invalid_hyperball_checkpoint_is_rejected(bad_key, bad_value):
    p = torch.nn.Parameter(torch.randn(3, 4))
    optimizer = MechanicAdamW([p], weight_decay_mode="hyperball")
    p.grad = torch.ones_like(p)
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    if bad_key == "hyperball_radius":
        saved["_mechanic_base_optimizer"]["state"][0][bad_key] = bad_value
    else:
        saved["state"][0][bad_key] = torch.tensor(bad_value)
    with pytest.raises(ValueError, match="Hyperball checkpoint"):
        optimizer.load_state_dict(saved)
