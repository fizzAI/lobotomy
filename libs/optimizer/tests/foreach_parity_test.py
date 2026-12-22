"""Parity tests for the multi-tensor (``torch._foreach_*``) update paths.

Two equivalence guarantees are pinned here:

1. Every ``*_foreach`` update function reproduces its single-tensor
   counterpart bit-for-bit.
2. The batched optimizer loops produce exactly what the same loops produce
   when every batch is forced down to a single parameter, including when
   per-parameter step counts diverge because some gradients are missing on
   some steps (which splits a group across several batches).

Together these mean the optimizer loops match the single-tensor update
formulas bit-for-bit.
"""

from __future__ import annotations

import pytest
import torch

from lobotomy.optimizer.algorithms.adam import init_adam_state
from lobotomy.optimizer.optimizers import adamw as adamw_module
from lobotomy.optimizer.optimizers import lion as lion_module
from lobotomy.optimizer.optimizers import muon as muon_module
from lobotomy.optimizer.optimizers.adamw import AdamW, adamw_step, adamw_step_foreach
from lobotomy.optimizer.optimizers.lion import Lion, lion_step, lion_step_foreach
from lobotomy.optimizer.optimizers.muon import Muon

_SHAPES = [(3, 4), (5,), (2, 2, 3)]
# Distinct matrix shapes keep Muon orthogonalization unbatched so runs with
# different update-batch orders stay comparable; the vector routes to AdamW.
_MUON_SHAPES = [(3, 4), (5, 2), (6, 6), (2, 7), (5,)]
_LR = 0.1
_BETAS = (0.9, 0.95)
_EPS = 1e-8
_WEIGHT_DECAY = 0.05


def _adam_states(params, *, dtype=None):
    states = []
    for p in params:
        state: dict = {}
        init_adam_state(state, p, dtype=dtype, step_key="step")
        states.append(state)
    return states


def _assert_same_tensor(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def _assert_same_state(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for key, expected_value in expected.items():
        if isinstance(expected_value, torch.Tensor):
            _assert_same_tensor(actual[key], expected_value)
        else:
            assert actual[key] == expected_value


def _force_singleton_batches(monkeypatch, *modules) -> None:
    """Make ``batch_by`` hand every entry its own batch."""
    for module in modules:
        monkeypatch.setattr(
            module,
            "batch_by",
            lambda items, key: ([item] for item in list(items)),
        )


def _grad_missing(index: int, step: int) -> bool:
    """Deterministic staggered pattern: some parameters skip some steps."""
    return (step + index) % 4 == 1


# ---------------------------------------------------------------------------
# (1) Foreach functions vs their single-tensor counterparts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weight_decay_mode", ["adamw", "adamc"])
@pytest.mark.parametrize("state_dtype", [None, torch.float32])
def test_adamw_step_foreach_matches_single_tensor(weight_decay_mode: str, state_dtype) -> None:
    torch.manual_seed(0)
    params = [torch.randn(shape, dtype=torch.float64) for shape in _SHAPES]
    grads = [torch.randn(shape, dtype=torch.float64) for shape in _SHAPES]
    single_params = [p.clone() for p in params]
    batch_params = [p.clone() for p in params]
    single_states = _adam_states(single_params, dtype=state_dtype)
    batch_states = _adam_states(batch_params, dtype=state_dtype)

    for _ in range(3):
        for p, grad, state in zip(single_params, grads, single_states):
            adamw_step(
                p,
                grad,
                lr=_LR,
                betas=_BETAS,
                eps=_EPS,
                weight_decay=_WEIGHT_DECAY,
                moment1_ema=state["moment1_ema"],
                moment2_ema=state["moment2_ema"],
                step=state["step"],
                step_factor=1.0,
                weight_decay_mode=weight_decay_mode,
            )
            state["step"] += 1
        adamw_step_foreach(
            batch_params,
            grads,
            lr=_LR,
            betas=_BETAS,
            eps=_EPS,
            weight_decay=_WEIGHT_DECAY,
            moment1_ema=[state["moment1_ema"] for state in batch_states],
            moment2_ema=[state["moment2_ema"] for state in batch_states],
            step=batch_states[0]["step"],
            weight_decay_mode=weight_decay_mode,
        )
        for state in batch_states:
            state["step"] += 1

    for actual, expected in zip(batch_params, single_params):
        _assert_same_tensor(actual, expected)
    for actual, expected in zip(batch_states, single_states):
        _assert_same_state(actual, expected)


@pytest.mark.parametrize("weight_decay_mode", ["adamw", "adamc"])
def test_lion_step_foreach_matches_single_tensor(weight_decay_mode: str) -> None:
    torch.manual_seed(1)
    params = [torch.randn(shape, dtype=torch.float64) for shape in _SHAPES]
    grads = [torch.randn(shape, dtype=torch.float64) for shape in _SHAPES]
    single_params = [p.clone() for p in params]
    batch_params = [p.clone() for p in params]
    single_moments = [torch.zeros_like(p) for p in single_params]
    batch_moments = [torch.zeros_like(p) for p in batch_params]

    for _ in range(3):
        for p, grad, moment in zip(single_params, grads, single_moments):
            lion_step(
                p,
                grad,
                lr=_LR,
                weight_decay=_WEIGHT_DECAY,
                moment1_ema=moment,
                betas=(0.9, 0.99),
                step_factor=1.0,
                weight_decay_mode=weight_decay_mode,
            )
        lion_step_foreach(
            batch_params,
            grads,
            lr=_LR,
            weight_decay=_WEIGHT_DECAY,
            moment1_ema=batch_moments,
            betas=(0.9, 0.99),
            weight_decay_mode=weight_decay_mode,
        )

    for actual, expected in zip(batch_params, single_params):
        _assert_same_tensor(actual, expected)
    for actual, expected in zip(batch_moments, single_moments):
        _assert_same_tensor(actual, expected)


# ---------------------------------------------------------------------------
# (2) Batched optimizer loops vs one-parameter-at-a-time batches
# ---------------------------------------------------------------------------


def _run_adamw_loop(singleton: bool, monkeypatch):
    if singleton:
        _force_singleton_batches(monkeypatch, adamw_module)
    torch.manual_seed(5)
    params = [torch.nn.Parameter(torch.randn(shape, dtype=torch.float64)) for shape in _SHAPES]
    optimizer = AdamW(
        [{"params": params, "lr": _LR, "weight_decay": _WEIGHT_DECAY}],
        betas=_BETAS,
        eps=_EPS,
    )
    for step in range(6):
        for index, p in enumerate(params):
            p.grad = (
                None if _grad_missing(index, step) else torch.randn(p.shape, dtype=torch.float64)
            )
        optimizer.step()
    return params, [dict(optimizer.state[p]) for p in params]


def test_adamw_optimizer_batches_match_singleton_batches(monkeypatch) -> None:
    batched_params, batched_state = _run_adamw_loop(False, monkeypatch)
    singleton_params, singleton_state = _run_adamw_loop(True, monkeypatch)
    for actual, expected in zip(batched_params, singleton_params):
        _assert_same_tensor(actual, expected)
    for actual, expected in zip(batched_state, singleton_state):
        _assert_same_state(actual, expected)


def _run_lion_loop(singleton: bool, monkeypatch):
    if singleton:
        _force_singleton_batches(monkeypatch, lion_module)
    torch.manual_seed(6)
    params = [torch.nn.Parameter(torch.randn(shape, dtype=torch.float64)) for shape in _SHAPES]
    optimizer = Lion(
        [{"params": params, "lr": _LR, "weight_decay": _WEIGHT_DECAY}],
        betas=(0.9, 0.99),
    )
    for step in range(6):
        for index, p in enumerate(params):
            p.grad = (
                None if _grad_missing(index, step) else torch.randn(p.shape, dtype=torch.float64)
            )
        optimizer.step()
    return params, [dict(optimizer.state[p]) for p in params]


def test_lion_optimizer_batches_match_singleton_batches(monkeypatch) -> None:
    batched_params, batched_state = _run_lion_loop(False, monkeypatch)
    singleton_params, singleton_state = _run_lion_loop(True, monkeypatch)
    for actual, expected in zip(batched_params, singleton_params):
        _assert_same_tensor(actual, expected)
    for actual, expected in zip(batched_state, singleton_state):
        _assert_same_state(actual, expected)


def _run_muon_loop(singleton: bool, monkeypatch, weight_decay_mode: str):
    if singleton:
        _force_singleton_batches(monkeypatch, muon_module)
    torch.manual_seed(7)
    params = [torch.nn.Parameter(torch.randn(shape, dtype=torch.float64)) for shape in _MUON_SHAPES]
    optimizer = Muon(
        [
            {
                "params": params,
                "weight_decay": _WEIGHT_DECAY,
                "weight_decay_mode": weight_decay_mode,
            }
        ],
        lr=0.02,
    )
    for step in range(6):
        for index, p in enumerate(params):
            p.grad = (
                None if _grad_missing(index, step) else torch.randn(p.shape, dtype=torch.float64)
            )
        optimizer.step()
    return params, [dict(optimizer.state[p]) for p in params]


@pytest.mark.parametrize("weight_decay_mode", ["adamw", "adamc"])
def test_muon_optimizer_batches_match_singleton_batches(
    monkeypatch, weight_decay_mode: str
) -> None:
    batched_params, batched_state = _run_muon_loop(False, monkeypatch, weight_decay_mode)
    singleton_params, singleton_state = _run_muon_loop(True, monkeypatch, weight_decay_mode)
    for actual, expected in zip(batched_params, singleton_params):
        _assert_same_tensor(actual, expected)
    for actual, expected in zip(batched_state, singleton_state):
        _assert_same_state(actual, expected)
