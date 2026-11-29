"""The preference objectives, checked as arithmetic rather than as training runs."""

import math

import pytest
import torch

from lobotomy.preference.objectives import (
    METRIC_NAMES,
    OBJECTIVE_LABELS,
    REFERENCE_FREE,
    Logprobs,
    ObjectiveName,
    ObjectiveSettings,
    build_objective,
    mean_logprob,
    odds_ratio_loss,
)

DPO = math.log(2)


def logprobs(
    chosen,
    rejected,
    *,
    chosen_lengths=None,
    rejected_lengths=None,
    reference_chosen=None,
    reference_rejected=None,
):
    """Log probabilities as tensors, with lengths defaulting to one token per pair."""
    return Logprobs(
        chosen=torch.tensor(chosen, dtype=torch.float),
        rejected=torch.tensor(rejected, dtype=torch.float),
        chosen_lengths=torch.tensor(
            chosen_lengths if chosen_lengths is not None else [1] * len(chosen), dtype=torch.long
        ),
        rejected_lengths=torch.tensor(
            rejected_lengths if rejected_lengths is not None else [1] * len(rejected),
            dtype=torch.long,
        ),
        reference_chosen=None
        if reference_chosen is None
        else torch.tensor(reference_chosen, dtype=torch.float),
        reference_rejected=None
        if reference_rejected is None
        else torch.tensor(reference_rejected, dtype=torch.float),
    )


def objective(name, **settings):
    return build_objective(ObjectiveName(name), ObjectiveSettings(**settings))


def test_dpo_is_the_logistic_loss_on_the_reference_relative_margin():
    built = objective("dpo", beta=0.1)
    unchanged = logprobs([-1.0], [-1.0], reference_chosen=[-1.0], reference_rejected=[-1.0])
    loss, metrics = built.loss(unchanged)
    assert float(loss) == pytest.approx(DPO)
    assert float(metrics["reference margin"]) == pytest.approx(0.0)

    improved = logprobs([-1.0], [-3.0], reference_chosen=[-2.0], reference_rejected=[-2.0])
    better, _ = built.loss(improved)
    assert float(better) < float(loss)

    worsened = logprobs([-3.0], [-1.0], reference_chosen=[-2.0], reference_rejected=[-2.0])
    worse, _ = built.loss(worsened)
    assert float(worse) > float(loss)


def test_dpo_requires_reference_log_probabilities():
    with pytest.raises(ValueError, match="reference log probabilities"):
        objective("dpo").loss(logprobs([-1.0], [-2.0]))


def test_ipo_is_zero_at_its_target_margin_and_quadratic_away_from_it():
    built = objective("ipo", beta=0.5)
    # A reference-relative margin of 1 / (2 * beta) == 1 is zero loss.
    at_target = logprobs([-1.0], [-2.0], reference_chosen=[0.0], reference_rejected=[0.0])
    loss, _ = built.loss(at_target)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)

    away = logprobs([-1.0], [-4.0], reference_chosen=[0.0], reference_rejected=[0.0])
    loss, _ = built.loss(away)
    assert float(loss) == pytest.approx(4.0)


def test_simpo_ignores_completion_length_because_it_averages():
    built = objective("simpo", beta=1.0, margin=0.0)
    # Same per-token means, four times the length.
    short = logprobs([-2.0], [-3.0], chosen_lengths=[1], rejected_lengths=[1])
    long = logprobs([-8.0], [-12.0], chosen_lengths=[4], rejected_lengths=[4])
    short_loss, short_metrics = built.loss(short)
    long_loss, long_metrics = built.loss(long)
    assert float(short_loss) == pytest.approx(float(long_loss))
    assert float(short_metrics["normalized margin"]) == pytest.approx(1.0)
    assert float(long_metrics["normalized margin"]) == pytest.approx(1.0)
    # The reported summed margin still shows the length difference.
    assert float(short_metrics["margin"]) == pytest.approx(1.0)
    assert float(long_metrics["margin"]) == pytest.approx(4.0)


def test_simpo_reaches_zero_loss_at_its_target_margin():
    built = objective("simpo", beta=2.0, margin=1.0)
    at_margin = logprobs([0.0], [-0.5])  # normalized margin is 0.5, so beta * margin == 1.0
    loss, _ = built.loss(at_margin)
    assert float(loss) == pytest.approx(DPO)
    beyond = logprobs([0.0], [-100.0])
    loss, _ = built.loss(beyond)
    assert float(loss) < 1e-6


def test_orpo_is_a_supervised_term_plus_a_weighted_odds_ratio_term():
    settings = ObjectiveSettings(sft_weight=0.25)
    built = objective("orpo", sft_weight=settings.sft_weight)
    batch = logprobs([-2.0], [-6.0], chosen_lengths=[2], rejected_lengths=[2])
    loss, metrics = built.loss(batch)
    chosen = mean_logprob(batch.chosen, batch.chosen_lengths)
    rejected = mean_logprob(batch.rejected, batch.rejected_lengths)
    odds = odds_ratio_loss(chosen, rejected)
    assert float(metrics["sft loss"]) == pytest.approx(1.0)
    assert float(metrics["odds loss"]) == pytest.approx(float(odds))
    assert float(loss) == pytest.approx(1.0 + 0.25 * float(odds))


def test_orpo_odds_term_stays_finite_at_probability_one():
    certain = odds_ratio_loss(torch.tensor([0.0]), torch.tensor([0.0]))
    assert torch.isfinite(certain)
    assert float(certain) == pytest.approx(DPO)


@pytest.mark.parametrize("name", list(ObjectiveName))
def test_every_objective_returns_a_scalar_with_a_gradient(name):
    built = objective(name)
    batch = logprobs(
        [-2.0, -4.0],
        [-3.0, -1.0],
        chosen_lengths=[2, 4],
        rejected_lengths=[4, 2],
        reference_chosen=[-2.5, -2.5],
        reference_rejected=[-2.5, -2.5],
    )
    batch.chosen.requires_grad_(True)
    loss, metrics = built.loss(batch)
    assert loss.shape == ()
    loss.backward()
    assert batch.chosen.grad is not None
    assert torch.isfinite(batch.chosen.grad).all()
    assert set(metrics) <= set(METRIC_NAMES)
    assert all(torch.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("name", list(ObjectiveName))
def test_objectives_report_whether_they_need_a_reference(name):
    built = objective(name)
    assert built.needs_reference == (name not in REFERENCE_FREE)
    assert built.label == OBJECTIVE_LABELS[name]


@pytest.mark.parametrize("name", list(REFERENCE_FREE))
def test_reference_free_objectives_accept_absent_reference_log_probabilities(name):
    built = objective(name)
    loss, _ = built.loss(logprobs([-2.0], [-3.0]))
    assert torch.isfinite(loss)


def test_preference_accuracy_counts_rows_that_favor_the_chosen_completion():
    built = objective("simpo")
    batch = logprobs([-1.0, -5.0, -2.0], [-2.0, -1.0, -2.0])
    _, metrics = built.loss(batch)
    assert float(metrics["accuracy"]) == pytest.approx(1 / 3)
    assert float(metrics["margin"]) == pytest.approx((1.0 - 4.0 + 0.0) / 3)
