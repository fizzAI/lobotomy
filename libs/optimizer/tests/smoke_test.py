"""Smoke tests for the optimizers."""

import torch
from torch import nn

from lobotomy.optimizer import (
    Lion,
    Muon,
    NoOpOptimizer,
    SkipStepAdamW,
    SkipStepMuon,
)


def test_skip_step_adamw():
    model = nn.Linear(4, 2)
    optim = SkipStepAdamW(model.parameters(), lr=1e-3)
    x = torch.randn(8, 4)
    y = model(x).sum()
    optim.latest_loss = y
    y.backward()
    optim.latest_grad_norm = torch.tensor(1.0)
    optim.step()
    optim.zero_grad()
    assert optim.step_skipped.item() == 0.0


def test_muon():
    model = nn.Linear(8, 4, bias=True)
    groups = [
        {"params": [model.weight], "algorithm": "muon"},
        {"params": [model.bias], "algorithm": "adamw"},
    ]
    optim = Muon(groups, lr=0.02, weight_decay=0.1)
    x = torch.randn(4, 8)
    model(x).sum().backward()
    optim.step()
    optim.zero_grad()


def test_skip_step_muon():
    model = nn.Linear(8, 4, bias=True)
    groups = [
        {"params": [model.weight], "algorithm": "muon"},
        {"params": [model.bias], "algorithm": "adamw"},
    ]
    optim = SkipStepMuon(groups, lr=0.02, weight_decay=0.1)
    x = torch.randn(4, 8)
    y = model(x).sum()
    optim.latest_loss = y
    y.backward()
    optim.latest_grad_norm = torch.tensor(1.0)
    optim.step()
    optim.zero_grad()
    assert optim.step_skipped.item() == 0.0


def test_lion():
    model = nn.Linear(4, 2)
    optim = Lion(model.parameters(), lr=1e-4)
    x = torch.randn(8, 4)
    model(x).sum().backward()
    optim.step()
    optim.zero_grad()


def test_noop():
    model = nn.Linear(4, 2)
    optim = NoOpOptimizer(model.parameters())
    x = torch.randn(8, 4)
    loss = model(x).sum()
    optim.latest_loss = loss
    loss.backward()
    optim.latest_grad_norm = torch.tensor(1.0)
    optim.step()
    optim.zero_grad()
