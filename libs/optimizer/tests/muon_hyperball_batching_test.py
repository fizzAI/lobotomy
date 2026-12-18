"""Batched Hyperball must preserve the original per-parameter Muon updates."""

import copy

import pytest
import torch

from lobotomy.optimizer import Muon
from lobotomy.optimizer.algorithms.weight_decay import (
    hyperball_radius,
    hyperball_update,
    hyperball_update_foreach,
)
from lobotomy.optimizer.optimizers.adamw import adamw_step
from lobotomy.optimizer.optimizers.muon import muon_step


@pytest.mark.parametrize("exact_direction", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("method", ["gram", "standard"])
@pytest.mark.parametrize("nesterov", [False, True])
def test_batched_muon_matches_original_hyperball_loop(
    dtype, method, nesterov, exact_direction, monkeypatch
):
    if exact_direction:
        # Isolate routing/projection parity from FP16 mm-versus-bmm rounding
        # inside the Newton-Schulz backend. Exercise the real backend as well.
        import lobotomy.optimizer.optimizers.muon as module

        monkeypatch.setattr(
            module,
            "zeropower_via_newtonschulz5",
            lambda source, **kwargs: source.clone(),
        )
    torch.manual_seed(42)
    # Repeated shapes exercise batched NS; include tall matrices and Adam groups.
    shapes = [(3, 4), (3, 4), (4, 3), (4, 3), (5,), (3, 4), (3, 4)]
    params = [torch.nn.Parameter(torch.randn(shape).to(dtype)) for shape in shapes]
    refs = [torch.nn.Parameter(p.detach().clone()) for p in params]

    def make_optimizer(ps):
        return Muon(
            [{"params": ps[:5]}, {"params": ps[5:], "algorithm": "adamw", "lr": 0.07}],
            lr=0.02,
            weight_decay_mode="hyperball",
            weight_decay=0.7,
            ns_method=method,
            nesterov=nesterov,
        )

    actual, reference = make_optimizer(params), make_optimizer(refs)
    for step, lr in enumerate([0.02, 0.0, 0.01, 0.005]):
        actual.param_groups[0]["lr"] = reference.param_groups[0]["lr"] = lr
        for i, (p, q) in enumerate(zip(params, refs)):
            grad = torch.randn_like(p)
            p.grad = None if (step == 1 and i in (1, 6)) else grad
            q.grad = None if p.grad is None else grad.clone()
        # Retain the old single-parameter path as an independent reference.
        for group in reference.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not reference.state[p]:
                    reference._init_state(p, group)
                state = reference.state[p]
                options = dict(
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    weight_decay_mode="hyperball",
                    step_factor=1.0,
                    hyperball_radius=hyperball_radius(p, state, "hyperball"),
                )
                with torch.no_grad():
                    if group["algorithm"] == "muon":
                        muon_step(
                            p,
                            p.grad,
                            mu=group["mu"],
                            nesterov=nesterov,
                            ns_steps=group["ns_steps"],
                            epsilon=group["epsilon"],
                            ns_method=method,
                            momentum_buffer=state["momentum_buffer"],
                            **options,
                        )
                    else:
                        adamw_step(
                            p,
                            p.grad,
                            betas=group["betas"],
                            eps=group["epsilon"],
                            moment1_ema=state["moment1_ema"],
                            moment2_ema=state["moment2_ema"],
                            step=state.get("_step", 0),
                            **options,
                        )
                        state["_step"] = state.get("_step", 0) + 1
        actual.step()
        for p, q in zip(params, refs):
            if exact_direction:
                torch.testing.assert_close(p, q)
            else:
                # The NS backend runs in FP16 even with FP64 parameters;
                # batched matmuls may select different accumulation kernels.
                torch.testing.assert_close(p, q, rtol=0.02, atol=0.002)
            assert actual.state[p].keys() == reference.state[q].keys()
            for key, value in actual.state[p].items():
                torch.testing.assert_close(
                    value, reference.state[q][key], msg=f"state {key} step={step}"
                )
        # Resume with populated per-parameter radii and uneven Adam step counts.
        if step == 1:
            restored = make_optimizer(params)
            restored.load_state_dict(copy.deepcopy(actual.state_dict()))
            actual = restored


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("lr", [0.0, 0.2, 1.0])
def test_batched_projection_preserves_individual_radii_and_degenerate_cases(dtype, lr):
    torch.manual_seed(12)
    params = [torch.randn(3, 4).to(dtype) for _ in range(5)]
    params[1].zero_()
    params[2].fill_(1)
    updates = [torch.randn_like(p) for p in params]
    updates[0].zero_()
    updates[2].fill_(1)  # Trial is zero when lr == 1.
    refs = [p.clone() for p in params]
    radii = [
        p.to(torch.float64 if dtype == torch.float64 else torch.float32).norm().item()
        for p in params
    ]
    radii[-1] *= 0.5  # Saved radius need not equal the current norm.
    for p, u, r in zip(refs, updates, radii):
        hyperball_update(p, u, lr=lr, radius=r)
    hyperball_update_foreach(params, updates, lr=lr, radii=radii)
    for p, q in zip(params, refs):
        torch.testing.assert_close(p, q)
        assert torch.isfinite(p).all()


def test_hyperball_uses_batched_orthogonalization(monkeypatch):
    import lobotomy.optimizer.optimizers.muon as module

    original = module.zeropower_via_newtonschulz5
    shapes = []

    def tracked(source, **kwargs):
        shapes.append(tuple(source.shape))
        return original(source, **kwargs)

    monkeypatch.setattr(module, "zeropower_via_newtonschulz5", tracked)
    params = [torch.nn.Parameter(torch.randn(3, 4)) for _ in range(13)]
    optimizer = Muon(params, weight_decay_mode="hyperball")
    for p in params:
        p.grad = torch.randn_like(p)
    optimizer.step()
    assert shapes == [(13, 3, 4)]
