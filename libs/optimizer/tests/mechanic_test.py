"""Mechanic's cumulative-update semantics and PyTorch optimizer integration."""

import copy
import io
import math

import pytest
import torch

from lobotomy.optimizer import (
    AdamW,
    MechanicAdamW,
    MechanicMuon,
    MechanicOptimizer,
    Muon,
    ScheduleFreeAdamW,
    SkipStepAdamW,
)


def _base(kind, params):
    groups = [{"params": [params[0]], "lr": 0.7}, {"params": [params[1]], "lr": 0.2}]
    if kind == "sgd":
        return torch.optim.SGD(groups, momentum=0.8, weight_decay=0.04)
    if kind == "torch_adamw":
        return torch.optim.AdamW(groups, betas=(0.6, 0.8), weight_decay=0.04)
    if kind == "adamw":
        return AdamW(groups, betas=(0.6, 0.8), weight_decay=0.04, weight_decay_mode="adamc")
    return Muon(groups, mu=0.8, nesterov=True, ns_method="standard", weight_decay=0.04)


@pytest.mark.parametrize("kind", ["sgd", "torch_adamw", "adamw", "muon"])
@pytest.mark.parametrize("store_delta", [True, False])
def test_matches_independent_algorithm_one_reference(kind, store_delta):
    generator = torch.Generator().manual_seed(13)
    params = [
        torch.nn.Parameter(torch.randn(3, 4, generator=generator, dtype=torch.float64)),
        torch.nn.Parameter(torch.randn(3, generator=generator, dtype=torch.float64)),
    ]
    expected = [torch.nn.Parameter(p.detach().clone()) for p in params]
    base = _base(kind, expected)
    betas = (0.9, 0.99, 0.999)
    s_init, eps, decay = 0.02, 1e-8, 0.03
    optimizer = MechanicOptimizer(
        _base(kind, params),
        s_init=s_init,
        s_decay=decay,
        mechanic_betas=betas,
        mechanic_eps=eps,
        store_delta=store_delta,
    )
    reference = [p.detach().clone() for p in expected]
    delta = [torch.zeros_like(p) for p in expected]
    scales, maximum, variance, reward = ([0.0] * len(betas) for _ in range(4))

    for step in range(20):
        gradients = [torch.randn(p.shape, generator=generator, dtype=p.dtype) for p in params]
        before = [p.detach().clone() for p in expected]
        old_scale = sum(scales)
        if not store_delta:
            delta = [(p - x0) / (old_scale + eps) for p, x0 in zip(before, reference)]
        g = torch.cat([v.flatten() for v in gradients])
        x = torch.cat([v.flatten() for v in before])
        d = torch.cat([v.flatten() for v in delta])
        h = float(torch.dot(d, g + decay * old_scale * g.norm() / (x.norm() + eps) * x))
        for p, e, grad in zip(params, expected, gradients):
            p.grad = grad.clone()
            e.grad = grad.clone()
        base.step()
        delta = [d + p.detach() - old for d, p, old in zip(delta, expected, before)]
        for i, beta in enumerate(betas):
            maximum[i] = max(beta * maximum[i], abs(h) + eps)
            variance[i] = beta**2 * variance[i] + h**2
            reward[i] = max(0.0, beta * reward[i] - scales[i] * h)
            scales[i] = (s_init / len(betas) * maximum[i] + reward[i]) / (
                math.sqrt(variance[i]) + eps
            )
        with torch.no_grad():
            for p, x0, d in zip(expected, reference, delta):
                p.copy_(x0 + sum(scales) * d)
        optimizer.step()
        assert optimizer.step_count == step + 1
        assert optimizer.scale == pytest.approx(sum(scales), rel=1e-10)
        for p, e in zip(params, expected):
            torch.testing.assert_close(p, e, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("optimizer_type,base_type", [(MechanicAdamW, AdamW), (MechanicMuon, Muon)])
def test_named_variants_match_generic_wrapper(optimizer_type, base_type):
    params = [torch.nn.Parameter(torch.ones(2, 3)), torch.nn.Parameter(torch.ones(2))]
    expected = [torch.nn.Parameter(p.detach().clone()) for p in params]
    kwargs = dict(lr=0.8, weight_decay=0.02, weight_decay_mode="adamc")
    if base_type is Muon:
        kwargs.update(ns_method="standard", nesterov=True, adjust_lr=None)
    options = dict(s_init=0.05, s_decay=0.03, mechanic_betas=(0.9, 0.99))
    optimizer = optimizer_type(params, **kwargs, **options)
    generic = MechanicOptimizer(base_type(expected, **kwargs), **options)
    for step in range(8):
        for p, e in zip(params, expected):
            p.grad = torch.full_like(p, 0.2 + step / 10)
            e.grad = p.grad.clone()
        optimizer.step()
        generic.step()
        assert optimizer.scale == generic.scale
        for p, e in zip(params, expected):
            torch.testing.assert_close(p, e, rtol=0, atol=0)
    if base_type is Muon:
        assert [g["algorithm"] for g in optimizer.param_groups] == ["muon", "adamw"]


def test_first_update_bootstraps_and_uses_weights_at_first_step():
    p = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    optimizer = MechanicOptimizer(torch.optim.SGD([p], lr=0.5), s_init=0.1)
    with torch.no_grad():
        p.fill_(3)
    p.grad = torch.ones_like(p)
    optimizer.step()
    assert optimizer.scale == pytest.approx(0.1)
    torch.testing.assert_close(p, torch.full_like(p, 2.95))
    torch.testing.assert_close(optimizer.state[p]["reference"], torch.full_like(p, 3))


def test_closure_runs_once_with_gradients_enabled_and_zero_grad():
    p = torch.nn.Parameter(torch.ones(2))
    optimizer = MechanicAdamW([p], s_init=0.01)
    calls = []

    def closure():
        assert torch.is_grad_enabled()
        calls.append(1)
        optimizer.zero_grad()
        loss = p.square().sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)
    assert calls == [1]
    assert loss.item() == 2
    assert optimizer.step_count == 1
    optimizer.zero_grad(set_to_none=False)
    assert torch.count_nonzero(p.grad) == 0
    optimizer.zero_grad()
    assert p.grad is None


def test_absent_gradients_do_not_advance_or_change_inactive_parameters():
    p = torch.nn.Parameter(torch.ones(2))
    q = torch.nn.Parameter(torch.ones(2))
    optimizer = MechanicAdamW([p, q], s_init=0.01)
    assert optimizer.scale == 0
    optimizer.step()
    assert optimizer.step_count == 0
    assert not optimizer.state
    p.grad = torch.ones_like(p)
    optimizer.step()
    assert q not in optimizer.state
    q.grad = torch.ones_like(q)
    optimizer.step()
    q_before = q.detach().clone()
    q.grad = None
    optimizer.step()
    torch.testing.assert_close(q, q_before, rtol=0, atol=0)
    saved = copy.deepcopy(optimizer.state_dict())
    optimizer.zero_grad()
    optimizer.step()
    assert optimizer.step_count == saved["_mechanic"]["step"]
    torch.testing.assert_close(optimizer.scale_factors, saved["_mechanic"]["tuner"]["s"])


def test_base_rejected_steps_do_not_touch_mechanic_state():
    p = torch.nn.Parameter(torch.ones(2))
    base = SkipStepAdamW([p], lr=1, rolling_interval_length=2)
    optimizer = MechanicOptimizer(base)
    p.grad = torch.ones_like(p)
    base.latest_loss = float("nan")
    optimizer.step()
    assert not optimizer.state
    assert optimizer.step_count == 0
    base.latest_loss = 1.0
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    previous = p.detach().clone()
    base.latest_grad_norm = float("inf")
    optimizer.step()
    assert optimizer.step_count == 1
    torch.testing.assert_close(p, previous)
    torch.testing.assert_close(optimizer.scale_factors, saved["_mechanic"]["tuner"]["s"])
    torch.testing.assert_close(optimizer.state[p]["delta"], saved["state"][0]["delta"])


@pytest.mark.parametrize("optimizer_type", [MechanicAdamW, MechanicMuon])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
@pytest.mark.parametrize("store_delta", [True, False])
def test_checkpoint_resume_preserves_both_optimizers_and_precision(
    optimizer_type, dtype, store_delta
):
    p = torch.nn.Parameter(torch.ones(2, 3, dtype=dtype))
    kwargs = (
        {"ns_method": "standard"} if optimizer_type is MechanicMuon else {"dtype": torch.float32}
    )
    optimizer = optimizer_type(
        [p],
        s_init=0.013,
        s_decay=0.021,
        mechanic_betas=(0.9, 0.999),
        store_delta=store_delta,
        **kwargs,
    )
    for _ in range(5):
        p.grad = torch.full_like(p, 0.125)
        optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    # Round-trip through an actual serialized optimizer checkpoint.
    buffer = io.BytesIO()
    torch.save(saved, buffer)
    buffer.seek(0)
    q = torch.nn.Parameter(p.detach().clone())
    restored = optimizer_type([q], store_delta=not store_delta, **kwargs)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    assert restored.param_groups is restored.base_optimizer.param_groups
    assert restored.s_init == optimizer.s_init
    assert restored.s_decay == optimizer.s_decay
    assert restored.mechanic_betas == optimizer.mechanic_betas
    assert restored.store_delta == store_delta
    assert restored.scale == optimizer.scale
    state_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    for key in ("reference", "delta") if store_delta else ("reference",):
        assert restored.state[q][key].dtype == state_dtype
        torch.testing.assert_close(restored.state[q][key], optimizer.state[p][key], rtol=0, atol=0)
    for step in range(5):
        p.grad = torch.full_like(p, 0.25 + step / 8)
        q.grad = p.grad.clone()
        optimizer.step()
        restored.step()
        torch.testing.assert_close(q, p, rtol=0, atol=0)
        assert restored.scale == optimizer.scale
    # Neither load nor later steps may mutate the checkpoint supplied by callers.
    torch.testing.assert_close(
        saved["_mechanic"]["tuner"]["s"],
        torch.load(io.BytesIO(buffer.getvalue()), weights_only=True)["_mechanic"]["tuner"]["s"],
    )


def test_scheduler_and_added_groups_share_base_learning_rates_after_load():
    p = torch.nn.Parameter(torch.ones(2))
    optimizer = MechanicAdamW([p], lr=1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    p.grad = torch.ones_like(p)
    optimizer.step()
    scheduler.step()
    assert optimizer.base_optimizer.param_groups[0]["lr"] == 0.5
    q = torch.nn.Parameter(torch.ones(3))
    optimizer.add_param_group({"params": [q], "lr": 0.2})
    q.grad = torch.ones_like(q)
    optimizer.step()
    assert q in optimizer.state
    optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    scheduler.step()
    assert [g["lr"] for g in optimizer.base_optimizer.param_groups] == [0.25, 0.1]


@pytest.mark.parametrize("store_delta", [True, False])
def test_fp32_checkpoint_loaded_into_bf16_model_preserves_original_values(store_delta):
    p = torch.nn.Parameter(torch.tensor([1.003, 0.0001234]))
    source = MechanicAdamW([p], dtype=torch.float32, store_delta=store_delta)
    p.grad = torch.tensor([0.01234, 0.02123])
    source.step()
    saved = copy.deepcopy(source.state_dict())
    untouched = copy.deepcopy(saved)
    q = torch.nn.Parameter(p.detach().to(torch.bfloat16))
    restored = MechanicAdamW([q], dtype=torch.float32)
    restored.load_state_dict(saved)
    for key in ("reference", "delta") if store_delta else ("reference",):
        assert restored.state[q][key].dtype == torch.float32
        torch.testing.assert_close(restored.state[q][key], saved["state"][0][key], rtol=0, atol=0)
    for key in ("moment1_ema", "moment2_ema"):
        actual = restored.base_optimizer.state[q][key]
        expected = saved["_mechanic_base_optimizer"]["state"][0][key]
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    q.grad = torch.ones_like(q)
    restored.step()
    for key in saved["state"][0]:
        torch.testing.assert_close(
            saved["state"][0][key], untouched["state"][0][key], rtol=0, atol=0
        )
    for key in saved["_mechanic"]["tuner"]:
        torch.testing.assert_close(
            saved["_mechanic"]["tuner"][key], untouched["_mechanic"]["tuner"][key], rtol=0, atol=0
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_tiny_default_scale_can_grow_and_converge(dtype):
    p = torch.nn.Parameter(torch.ones(2, dtype=dtype))
    optimizer = MechanicAdamW([p], weight_decay=0, dtype=torch.float32)
    for _ in range(300):
        p.grad = p.detach().clone()
        optimizer.step()
    assert optimizer.scale > 1e-4
    assert p.abs().max() < 0.01
    assert optimizer.state[p]["reference"].dtype == torch.float32
    assert optimizer.state[p]["delta"].dtype == torch.float32


@pytest.mark.parametrize(
    "options,match",
    [
        ({"s_init": 0}, "s_init"),
        ({"s_init": float("inf")}, "s_init"),
        ({"s_decay": -1}, "s_decay"),
        ({"s_decay": float("nan")}, "s_decay"),
        ({"mechanic_betas": ()}, "mechanic_betas"),
        ({"mechanic_betas": (0.9, 1)}, "mechanic_betas"),
        ({"mechanic_betas": (float("nan"),)}, "mechanic_betas"),
        ({"mechanic_eps": 0}, "mechanic_eps"),
        ({"store_delta": 1}, "store_delta"),
    ],
)
def test_invalid_tuner_configuration(options, match):
    with pytest.raises((ValueError, TypeError), match=match):
        MechanicAdamW([torch.nn.Parameter(torch.ones(2))], **options)


def test_rejects_incompatible_bases_and_sparse_gradients():
    p = torch.nn.Parameter(torch.ones(2))
    for base in (ScheduleFreeAdamW([p]), torch.optim.LBFGS([p]), MechanicAdamW([p])):
        with pytest.raises(ValueError, match="first-order"):
            MechanicOptimizer(base)
    with pytest.raises(ValueError, match="differentiable"):
        MechanicOptimizer(torch.optim.SGD([p], lr=1, differentiable=True))
    optimizer = MechanicAdamW([p])
    p.grad = torch.ones_like(p).to_sparse()
    with pytest.raises(ValueError, match="dense"):
        optimizer.step()
    assert not optimizer.state
    assert not optimizer.base_optimizer.state


def test_unstarted_checkpoint_and_invalid_added_group():
    p = torch.nn.Parameter(torch.ones(2))
    optimizer = MechanicAdamW([p])
    optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    assert optimizer.scale == 0
    assert optimizer.step_count == 0
    with pytest.raises(ValueError, match="differentiable"):
        optimizer.add_param_group(
            {"params": [torch.nn.Parameter(torch.ones(2, 2))], "differentiable": True}
        )
    assert len(optimizer.param_groups) == 1
    with pytest.raises(ValueError, match="checkpoint"):
        optimizer.load_state_dict(optimizer.base_optimizer.state_dict())
