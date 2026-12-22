"""Regression tests for optimizer audit findings."""

from __future__ import annotations

import io

import pytest
import torch

from lobotomy.optimizer import (
    Muon,
    SkipStepMuon,
)
from lobotomy.optimizer.algorithms.newton_schulz import (
    gram_newton_schulz,
    standard_newton_schulz,
    zeropower_via_newtonschulz5,
)
from lobotomy.optimizer.optimizers import muon as muon_module
from lobotomy.optimizer.optimizers.muon import MuonAdjustLRStrategy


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
