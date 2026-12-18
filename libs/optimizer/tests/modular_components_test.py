"""Contract tests for shared optimizer components."""

from __future__ import annotations

import pytest
import torch

from lobotomy.optimizer.algorithms.adam import adam_direction, update_adam_moments
from lobotomy.optimizer.algorithms.muon import normalize_muon_param_groups
from lobotomy.optimizer.algorithms.orthogonalization import (
    OrthogonalizationRequest,
    normalize_orthogonalization_method,
    orthogonalize_grouped,
)
from lobotomy.optimizer.runtime.state import first_parameter_state


def test_adam_core_uses_one_based_bias_correction() -> None:
    grad = torch.tensor([2.0, -4.0])
    moment1_ema = torch.zeros_like(grad)
    moment2_ema = torch.zeros_like(grad)

    update_adam_moments(grad, moment1_ema, moment2_ema, (0.5, 0.75))
    direction, denominator = adam_direction(
        moment1_ema,
        moment2_ema,
        betas=(0.5, 0.75),
        step=1,
        eps=0.0,
    )

    torch.testing.assert_close(moment1_ema, grad * 0.5)
    torch.testing.assert_close(moment2_ema, grad.square() * 0.25)
    torch.testing.assert_close(denominator, grad.abs())
    torch.testing.assert_close(direction, grad.sign())


def test_adam_core_rejected_step_preserves_moments() -> None:
    moment1_ema = torch.tensor([1.0, 2.0])
    moment2_ema = torch.tensor([3.0, 4.0])
    expected_moment1_ema = moment1_ema.clone()
    expected_moment2_ema = moment2_ema.clone()

    update_adam_moments(
        torch.tensor([10.0, 20.0]),
        moment1_ema,
        moment2_ema,
        (0.9, 0.99),
        step_factor=torch.tensor(0.0),
    )

    torch.testing.assert_close(moment1_ema, expected_moment1_ema)
    torch.testing.assert_close(moment2_ema, expected_moment2_ema)


def test_grouped_orthogonalization_batches_compatible_requests() -> None:
    calls: list[tuple[str, tuple[int, ...]]] = []

    def single_fn(value, _batch_fn, **_kwargs):
        calls.append(("single", tuple(value.shape)))
        return value + 2

    def batched_fn(value, **_kwargs):
        calls.append(("batch", tuple(value.shape)))
        return value + 1

    references = [torch.zeros(2, 3) for _ in range(3)]
    requests = [
        OrthogonalizationRequest(torch.full((2, 3), 1.0), references[0], 2, 1e-7),
        OrthogonalizationRequest(torch.full((2, 3), 2.0), references[1], 2, 1e-7, 0.5),
        OrthogonalizationRequest(torch.full((2, 3), 3.0), references[2], 2, 1e-6),
    ]

    results = orthogonalize_grouped(
        requests,
        method="gram",
        single_fn=single_fn,
        batched_fn=batched_fn,
    )

    assert calls == [("batch", (2, 2, 3)), ("single", (2, 3))]
    torch.testing.assert_close(results[0], torch.full((2, 3), 2.0))
    torch.testing.assert_close(results[1], torch.full((2, 3), 1.5))
    torch.testing.assert_close(results[2], torch.full((2, 3), 5.0))


def test_orthogonalization_method_is_validated_at_policy_boundary() -> None:
    assert normalize_orthogonalization_method("standard") == "standard"
    with pytest.raises(ValueError, match="Unknown orthogonalization method"):
        normalize_orthogonalization_method("svd")


def test_muon_group_policy_routes_non_matrices_and_normalizes_metadata() -> None:
    matrix = torch.nn.Parameter(torch.zeros(2, 3))
    vector = torch.nn.Parameter(torch.zeros(3))
    groups = [
        {
            "params": [matrix, vector],
            "algorithm": "muon",
            "adjust_lr": "rms_norm",
            "ns_steps": 5,
        }
    ]

    normalize_muon_param_groups(groups)

    assert [group["algorithm"] for group in groups] == ["muon", "adamw"]
    assert groups[0]["params"] == [matrix]
    assert groups[1]["params"] == [vector]
    assert all(group["adjust_lr"] == "rms_norm" for group in groups)
    assert all(group["weight_decay_mode"] == "adamw" for group in groups)


def test_optimizer_global_state_helper_finds_required_component() -> None:
    first = torch.nn.Parameter(torch.zeros(1))
    second = torch.nn.Parameter(torch.zeros(1))
    first_state: dict[str, object] = {}
    second_state: dict[str, object] = {"component": 3}
    state = {first: first_state, second: second_state}
    groups = [{"params": [first, second]}]

    assert first_parameter_state(groups, state) is first_state
    assert first_parameter_state(groups, state, required_key="component") is second_state
