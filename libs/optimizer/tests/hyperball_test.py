"""Reference-equation and lifecycle checks for Hyperball."""

import copy

import pytest
import torch

from lobotomy.optimizer import SOAP, AdamW, Lion, Mousse, Muon, SkipStepAdamW, SkipStepMuon
from lobotomy.optimizer.algorithms.weight_decay import hyperball_update
from lobotomy.optimizer.optimizers.adamw import adamw_step, adamw_step_foreach


@pytest.mark.parametrize(
    "optimizer_type", [AdamW, Lion, Muon, SkipStepAdamW, SkipStepMuon, SOAP, Mousse]
)
def test_hyperball_matches_normalized_base_direction(optimizer_type):
    torch.manual_seed(42)
    initial = torch.randn(3, 4, dtype=torch.float64)
    p = torch.nn.Parameter(initial.clone())
    base = torch.nn.Parameter(initial.clone())
    opt = optimizer_type([p], lr=0.13, weight_decay_mode="hyperball", weight_decay=0.7)
    ref = optimizer_type([base], lr=1.0, weight_decay_mode="none", weight_decay=0.0)
    radius = initial.norm()
    for _ in range(4):
        gradient = torch.randn_like(p)
        p.grad = gradient.clone()
        base.data.copy_(p.detach())
        before = base.detach().clone()
        base.grad = gradient.clone()
        ref.step()
        direction = before - base.detach()
        if direction.norm() > 0:
            trial = p.detach() - 0.13 * radius * direction / direction.norm()
            expected = radius * trial / trial.norm()
        else:
            expected = p.detach().clone()
        opt.step()
        torch.testing.assert_close(p, expected)
        torch.testing.assert_close(p.norm(), radius)
    assert "hyperball_radius" in opt.state[p]


@pytest.mark.parametrize("optimizer_type", [AdamW, Muon, Lion])
def test_checkpoint_retains_radius(optimizer_type):
    p = torch.nn.Parameter(torch.randn(3, 4))
    opt = optimizer_type([p], weight_decay_mode="hyperball")
    p.grad = torch.randn_like(p)
    opt.step()
    saved = copy.deepcopy(opt.state_dict())
    q = torch.nn.Parameter(p.detach().clone())
    restored = optimizer_type([q])
    restored.load_state_dict(saved)
    gradient = torch.randn_like(p)
    p.grad = gradient.clone()
    q.grad = gradient.clone()
    opt.step()
    restored.step()
    torch.testing.assert_close(p, q)
    torch.testing.assert_close(
        opt.state[p]["hyperball_radius"], restored.state[q]["hyperball_radius"]
    )


@pytest.mark.parametrize("case", ["zero_update", "zero_weight", "cancel", "skip", "zero_lr"])
def test_degenerate_update_is_finite_noop(case):
    p = torch.ones(2, 2)
    update = torch.ones_like(p)
    lr, factor = 0.2, 1.0
    if case == "zero_update":
        update.zero_()
    if case == "zero_weight":
        p.zero_()
    if case == "cancel":
        lr = 1.0
    if case == "skip":
        factor = torch.tensor(0.0)
    if case == "zero_lr":
        lr = 0.0
    before = p.clone()
    hyperball_update(p, update, lr=lr, radius=p.norm(), step_factor=factor)
    assert torch.isfinite(p).all()
    torch.testing.assert_close(p, before)


def test_functional_foreach_parity_and_vector_fallback():
    params = [torch.randn(3, 4), torch.randn(5)]
    singles = [p.clone() for p in params]
    grads = [torch.randn_like(p) for p in params]
    first = [torch.zeros_like(p) for p in params]
    second = [torch.zeros_like(p) for p in params]
    options = dict(
        lr=0.2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, step=0, weight_decay_mode="hyperball"
    )
    for p, g in zip(singles, grads):
        adamw_step(
            p,
            g,
            moment1_ema=torch.zeros_like(p),
            moment2_ema=torch.zeros_like(p),
            step_factor=1.0,
            **options,
        )
    adamw_step_foreach(params, grads, moment1_ema=first, moment2_ema=second, **options)
    for p, q in zip(params, singles):
        torch.testing.assert_close(p, q)


@pytest.mark.parametrize("optimizer_type", [SkipStepAdamW, SkipStepMuon])
def test_rejected_step_preserves_state(optimizer_type):
    p = torch.nn.Parameter(torch.randn(3, 4))
    opt = optimizer_type([p], weight_decay_mode="hyperball")
    p.grad = torch.randn_like(p)
    opt.step()
    before = p.detach().clone()
    state = copy.deepcopy(opt.state[p])
    opt.get_step_factor = lambda: torch.tensor(0.0)
    opt._skip_decision = True
    opt.step()
    torch.testing.assert_close(p, before)
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(opt.state[p][key], value)
        else:
            assert opt.state[p][key] == value


def test_mousse_hyperball_preserves_radius_and_ignores_decay():
    p = torch.nn.Parameter(torch.randn(3, 4))
    q = torch.nn.Parameter(p.detach().clone())
    radius = p.detach().norm()
    first = Mousse([p], weight_decay_mode="hyperball", weight_decay=0.0)
    second = Mousse([q], weight_decay_mode="hyperball", weight_decay=1.0)
    for _ in range(3):
        gradient = torch.randn_like(p)
        p.grad = gradient.clone()
        q.grad = gradient.clone()
        first.step()
        second.step()
        torch.testing.assert_close(p, q)
        torch.testing.assert_close(p.norm(), radius)


def test_low_precision_checkpoint_does_not_round_saved_radius():
    p = torch.nn.Parameter(torch.randn(3, 4).to(torch.bfloat16))
    opt = AdamW([p], weight_decay_mode="hyperball")
    p.grad = torch.randn_like(p)
    opt.step()
    radius = opt.state[p]["hyperball_radius"]
    q = torch.nn.Parameter(p.detach().clone())
    restored = AdamW([q])
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert restored.state[q]["hyperball_radius"] == radius


def test_muon_hyperball_bypasses_shape_adjustment():
    p = torch.nn.Parameter(torch.randn(3, 4))
    q = torch.nn.Parameter(p.detach().clone())
    first = Muon([p], weight_decay_mode="hyperball", adjust_lr=None)
    second = Muon([q], weight_decay_mode="hyperball", adjust_lr="rms_norm")
    p.grad = torch.randn_like(p)
    q.grad = p.grad.clone()
    first.step()
    second.step()
    torch.testing.assert_close(p, q)
