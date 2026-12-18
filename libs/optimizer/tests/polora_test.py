"""Checks for the paired PoLoRA update and its optimizer API."""

from __future__ import annotations

import copy

import pytest
import torch

from lobotomy.optimizer import PoLoRA


def _pair(dtype=torch.float32):
    a = torch.nn.Parameter(torch.tensor([[0.8, -0.3, 0.4]], dtype=dtype))
    b = torch.nn.Parameter(torch.tensor([[0.2], [-0.6]], dtype=dtype))
    return a, b


def _set_grads(a, b, multiplier=1.0):
    a.grad = multiplier * torch.tensor([[0.3, -0.5, 0.7]], dtype=a.dtype)
    b.grad = multiplier * torch.tensor([[-0.4], [0.9]], dtype=b.dtype)


def test_polora_rank_one_matches_algorithm_one_directions_and_curvature():
    a, b = _pair()
    old_a, old_b = a.detach().clone(), b.detach().clone()
    _set_grads(a, b)
    ga, gb = a.grad.clone(), b.grad.clone()
    lr, delta, eps = 0.02, 1e-4, 1e-12
    opt = PoLoRA([(a, b)], lr=lr, betas=(0.0, 0.0))
    opt.step()

    # A rank-one sign is the normalized row/column. Independent scalar
    # formulas make the coupling and curvature EMA easy to check.
    ca = ((1 + delta) * old_a.square()).sum()
    cb = ((1 + delta) * old_b.square()).sum()
    ca_damped = ca + max(delta * ca.item(), eps)
    cb_damped = cb + max(delta * cb.item(), eps)
    qa = (1 + delta) ** -0.5
    pa = qa
    da = cb_damped.rsqrt() * ga * qa
    da = da / da.norm()
    da = cb_damped.rsqrt() * da * qa
    db = pa * gb * ca_damped.rsqrt()
    db = db / db.norm()
    db = pa * db * ca_damped.rsqrt()
    rho = lr / (old_a.norm() + old_b.norm())
    torch.testing.assert_close(a, old_a - rho * da / da.norm(), rtol=3e-3, atol=3e-5)
    torch.testing.assert_close(b, old_b - rho * db / db.norm(), rtol=3e-3, atol=3e-5)
    torch.testing.assert_close(
        opt.state[a]["q"], ga.flatten().square() / cb_damped, rtol=3e-3, atol=3e-5
    )
    torch.testing.assert_close(
        opt.state[b]["p"], gb.flatten().square() / ca_damped, rtol=3e-3, atol=3e-5
    )


def test_polora_rank_two_matches_exact_matrix_formula():
    a = torch.nn.Parameter(
        torch.tensor(
            [
                [1.0, 0.2, 0.0, 0.1],
                [0.1, 0.9, 0.3, 0.0],
            ]
        )
    )
    b = torch.nn.Parameter(
        torch.tensor(
            [
                [1.0, 0.1],
                [0.2, 1.0],
                [0.3, 0.2],
            ]
        )
    )
    ga = torch.tensor(
        [
            [0.4, -0.1, 0.2, 0.3],
            [-0.2, 0.5, -0.1, 0.2],
        ]
    )
    gb = torch.tensor(
        [
            [0.2, -0.3],
            [-0.5, 0.1],
            [0.4, 0.2],
        ]
    )
    a.grad, b.grad = ga.clone(), gb.clone()
    old_a, old_b = a.detach().clone(), b.detach().clone()
    lr, delta = 0.01, 1e-4
    opt = PoLoRA([(a, b)], lr=lr, betas=(0.0, 0.0))
    opt.step()

    def exact_inverse_sqrt(c):
        values, vectors = torch.linalg.eigh(c)
        c = c + delta * values[-1] * torch.eye(2)
        values, vectors = torch.linalg.eigh(c)
        return (vectors * values.rsqrt()) @ vectors.T

    def sign(x):
        u, _, vh = torch.linalg.svd(x, full_matrices=False)
        return u @ vh

    p_inv_sqrt = (1 + delta) ** -0.5
    q_inv_sqrt = p_inv_sqrt
    cb = (1 + delta) * old_b.T @ old_b
    ca = (1 + delta) * old_a @ old_a.T
    cb_isqrt = exact_inverse_sqrt(cb)
    ca_isqrt = exact_inverse_sqrt(ca)
    da = cb_isqrt @ sign(cb_isqrt @ ga * q_inv_sqrt) * q_inv_sqrt
    db = p_inv_sqrt * sign(p_inv_sqrt * gb @ ca_isqrt) @ ca_isqrt
    rho = lr / (torch.linalg.matrix_norm(old_a, ord=2) + torch.linalg.matrix_norm(old_b, ord=2))
    expected_a = old_a - rho * da / torch.linalg.matrix_norm(da, ord=2)
    expected_b = old_b - rho * db / torch.linalg.matrix_norm(db, ord=2)
    torch.testing.assert_close(a, expected_a, rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(b, expected_b, rtol=2e-3, atol=2e-4)
    expected_q = (ga * (cb_isqrt @ cb_isqrt @ ga)).sum(dim=0) / 2
    expected_p = (gb * (gb @ ca_isqrt @ ca_isqrt)).sum(dim=1) / 2
    torch.testing.assert_close(opt.state[a]["q"], expected_q, rtol=5e-3, atol=5e-5)
    torch.testing.assert_close(opt.state[b]["p"], expected_p, rtol=5e-3, atol=5e-5)


@pytest.mark.parametrize("scale", [2.0, -2.0])
def test_polora_scale_invariance_descaled_gradients_and_magnitude(scale):
    initial_a, initial_b = _pair()
    base_a = torch.nn.Parameter(initial_a.detach().clone())
    base_b = torch.nn.Parameter(initial_b.detach().clone())
    scaled_a = torch.nn.Parameter(initial_a.detach().clone())
    scaled_b = torch.nn.Parameter(initial_b.detach().clone())
    baseline = PoLoRA([(base_a, base_b)], lr=0.02)
    scaled = PoLoRA([(scaled_a, scaled_b)], lr=0.02, scale=scale)

    base_ga = torch.tensor([[0.3, -0.5, 0.7]])
    base_gb = torch.tensor([[-0.4], [0.9]])
    base_a.grad, base_b.grad = base_ga.clone(), base_gb.clone()
    scaled_a.grad = scale * base_ga
    scaled_b.grad = scale * base_gb
    baseline.step()
    scaled.step()

    torch.testing.assert_close(
        scaled_a - initial_a,
        (base_a - initial_a) / abs(scale),
        rtol=2e-5,
        atol=2e-6,
    )
    torch.testing.assert_close(
        scaled_b - initial_b,
        (base_b - initial_b) / abs(scale),
        rtol=2e-5,
        atol=2e-6,
    )
    for parameter, reference in (
        (scaled_a, base_a),
        (scaled_b, base_b),
    ):
        for key, value in baseline.state[reference].items():
            torch.testing.assert_close(scaled.state[parameter][key], value)


def test_polora_scale_can_be_overridden_per_group():
    a1, b1 = _pair()
    a2, b2 = _pair()
    optimizer = PoLoRA(
        [
            {"pairs": [(a1, b1)], "scale": 2.0},
            {"pairs": [(a2, b2)], "scale": 3.0},
        ],
        lr=0.01,
    )
    assert optimizer.param_groups[0]["scale"] == 2.0
    assert optimizer.param_groups[1]["scale"] == 3.0


def test_polora_batched_scale_invariance():
    torch.manual_seed(7)
    initial = [(torch.randn(2, 5), torch.randn(4, 2)) for _ in range(3)]
    baseline_pairs = [
        (torch.nn.Parameter(a.clone()), torch.nn.Parameter(b.clone())) for a, b in initial
    ]
    scaled_pairs = [
        (torch.nn.Parameter(a.clone()), torch.nn.Parameter(b.clone())) for a, b in initial
    ]
    baseline = PoLoRA(baseline_pairs, lr=0.01)
    scaled = PoLoRA(scaled_pairs, lr=0.01, scale=2.0)
    gradients = [(torch.randn_like(a), torch.randn_like(b)) for a, b in baseline_pairs]
    for (a, b), (ga, gb) in zip(baseline_pairs, gradients):
        a.grad, b.grad = ga.clone(), gb.clone()
    for (a, b), (ga, gb) in zip(scaled_pairs, gradients):
        a.grad, b.grad = 2 * ga, 2 * gb

    baseline.step()
    scaled.step()

    for index, ((base_a, base_b), (scaled_a, scaled_b)) in enumerate(
        zip(baseline_pairs, scaled_pairs)
    ):
        initial_a, initial_b = initial[index]
        torch.testing.assert_close(
            scaled_a - initial_a,
            (base_a - initial_a) / 2,
            rtol=2e-5,
            atol=2e-6,
        )
        torch.testing.assert_close(
            scaled_b - initial_b,
            (base_b - initial_b) / 2,
            rtol=2e-5,
            atol=2e-6,
        )
        for parameter, reference in (
            (scaled_a, base_a),
            (scaled_b, base_b),
        ):
            for key, value in baseline.state[reference].items():
                torch.testing.assert_close(scaled.state[parameter][key], value)


@pytest.mark.parametrize("scale", [0.0, float("inf"), float("nan")])
def test_polora_scale_must_be_finite_and_nonzero(scale):
    a, b = _pair()
    with pytest.raises(ValueError, match="scale must be finite and nonzero"):
        PoLoRA([(a, b)], scale=scale)


def test_polora_zero_b_initialization_and_momentum_lookahead():
    a, b = _pair()
    with torch.no_grad():
        b.zero_()
    old_a = a.detach().clone()
    opt = PoLoRA([(a, b)], lr=0.01, betas=(0.9, 0.99))
    a.grad = torch.zeros_like(a)
    b.grad = torch.tensor([[0.5], [-0.2]])
    opt.step()
    torch.testing.assert_close(a, old_a)
    assert b.norm() > 0
    torch.testing.assert_close(opt.state[b]["momentum"], 0.1 * b.grad)
    torch.testing.assert_close(
        opt.state[a]["q"], torch.full((a.shape[1],), 0.99e-12), rtol=1e-6, atol=0
    )
    assert opt.state[a]["q"].isfinite().all()
    assert opt.state[b]["p"].isfinite().all()

    _set_grads(a, b)
    previous = opt.state[a]["momentum"].clone()
    opt.step()
    torch.testing.assert_close(opt.state[a]["momentum"], 0.9 * previous + 0.1 * a.grad)
    assert not torch.equal(a, old_a)


def test_polora_groups_and_missing_gradients():
    a1, b1 = _pair()
    a2, b2 = _pair()
    opt = PoLoRA(
        [
            {"pairs": [(a1, b1)], "lr": 0.01},
            {"pairs": [(a2, b2)], "lr": 0.02},
        ],
        betas=(0.0, 0.0),
    )
    _set_grads(a1, b1)
    _set_grads(a2, b2)
    old_a1, old_a2 = a1.detach().clone(), a2.detach().clone()
    opt.step()
    torch.testing.assert_close(a2 - old_a2, 2 * (a1 - old_a1), rtol=1e-4, atol=1e-6)

    opt.zero_grad(set_to_none=True)
    _set_grads(a1, b1)
    a2.grad = torch.ones_like(a2)
    before = a1.detach().clone()
    with pytest.raises(ValueError, match="Both gradients"):
        opt.step()
    torch.testing.assert_close(a1, before)


def test_polora_batches_compatible_pairs_without_changing_state_layout():
    torch.manual_seed(4)
    initial = [(torch.randn(2, 7), torch.randn(5, 2)) for _ in range(3)]
    batched = [(torch.nn.Parameter(a.clone()), torch.nn.Parameter(b.clone())) for a, b in initial]
    scalar = [(torch.nn.Parameter(a.clone()), torch.nn.Parameter(b.clone())) for a, b in initial]
    batched_optimizer = PoLoRA(batched, lr=0.01)
    scalar_optimizers = [PoLoRA([pair], lr=0.01) for pair in scalar]

    for step in range(2):
        torch.manual_seed(10 + step)
        gradients = [(torch.randn_like(a), torch.randn_like(b)) for a, b in initial]
        for (a, b), (ga, gb) in zip(batched, gradients):
            a.grad, b.grad = ga.clone(), gb.clone()
        for (a, b), (ga, gb) in zip(scalar, gradients):
            a.grad, b.grad = ga.clone(), gb.clone()

        batched_optimizer.step()
        for optimizer in scalar_optimizers:
            optimizer.step()

        for (a, b), (reference_a, reference_b), optimizer in zip(
            batched, scalar, scalar_optimizers
        ):
            torch.testing.assert_close(a, reference_a, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(b, reference_b, rtol=2e-5, atol=2e-6)
            for parameter, reference_parameter in (
                (a, reference_a),
                (b, reference_b),
            ):
                for key, value in optimizer.state[reference_parameter].items():
                    torch.testing.assert_close(
                        batched_optimizer.state[parameter][key],
                        value,
                        rtol=2e-5,
                        atol=2e-6,
                    )


def test_polora_checkpoint_restores_pair_state():
    a, b = _pair()
    opt = PoLoRA([(a, b)], lr=0.01)
    _set_grads(a, b)
    opt.step()
    checkpoint = copy.deepcopy(opt.state_dict())
    new_a = torch.nn.Parameter(a.detach().clone())
    new_b = torch.nn.Parameter(b.detach().clone())
    restored = PoLoRA([(new_a, new_b)], lr=1.0)
    restored.load_state_dict(checkpoint)
    assert restored.param_groups[0]["lr"] == 0.01
    for original, new in ((a, new_a), (b, new_b)):
        for key, value in opt.state[original].items():
            torch.testing.assert_close(restored.state[new][key], value)

    _set_grads(a, b, 0.6)
    _set_grads(new_a, new_b, 0.6)
    opt.step()
    restored.step()
    torch.testing.assert_close(new_a, a)
    torch.testing.assert_close(new_b, b)


def test_polora_low_precision_checkpoint_keeps_fp32_state():
    a, b = _pair(dtype=torch.bfloat16)
    opt = PoLoRA([(a, b)], lr=0.01)
    _set_grads(a, b)
    opt.step()
    new_a = torch.nn.Parameter(a.detach().clone())
    new_b = torch.nn.Parameter(b.detach().clone())
    restored = PoLoRA([(new_a, new_b)])
    restored.load_state_dict(opt.state_dict())
    for original, factor in ((a, new_a), (b, new_b)):
        for key, value in restored.state[factor].items():
            assert value.dtype == torch.float32
            torch.testing.assert_close(value, opt.state[original][key], rtol=0, atol=0)
    _set_grads(new_a, new_b)
    restored.step()
    assert torch.isfinite(new_a).all() and torch.isfinite(new_b).all()


@pytest.mark.parametrize("bad_pair", ["shape", "duplicate", "frozen"])
def test_polora_rejects_invalid_pairs(bad_pair):
    a, b = _pair()
    if bad_pair == "shape":
        b = torch.nn.Parameter(torch.ones(2, 2))
    elif bad_pair == "duplicate":
        b = a
    else:
        b.requires_grad_(False)
    with pytest.raises((ValueError, TypeError)):
        PoLoRA([(a, b)])


def test_polora_accepts_closure_and_does_not_clear_gradients():
    a, b = _pair()
    opt = PoLoRA([(a, b)], lr=0.01)

    def closure():
        opt.zero_grad()
        loss = (b @ a).square().sum()
        loss.backward()
        return loss

    loss = opt.step(closure)
    assert loss.ndim == 0
    assert a.grad is not None and b.grad is not None


def test_polora_trains_a_zero_b_lora_layer():
    torch.manual_seed(12)
    a = torch.nn.Parameter(torch.randn(2, 4) * 0.3)
    b = torch.nn.Parameter(torch.zeros(3, 2))
    x = torch.randn(24, 4)
    target_a = torch.randn(2, 4) * 0.3
    target_b = torch.randn(3, 2) * 0.3
    target = x @ (target_b @ target_a).T
    opt = PoLoRA([(a, b)], lr=0.03)

    initial = (x @ (b @ a).T - target).square().mean().item()
    for _ in range(20):
        opt.zero_grad()
        loss = (x @ (b @ a).T - target).square().mean()
        loss.backward()
        opt.step()
    final = (x @ (b @ a).T - target).square().mean().item()
    assert final < initial * 0.7
