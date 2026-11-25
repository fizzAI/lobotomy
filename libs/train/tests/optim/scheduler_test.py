import itertools
import math
from unittest.mock import Mock

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.train.optim import (
    AIR,
    WSD,
    ConstantWithWarmup,
    CosWithWarmup,
    FractionationScheduler,
    LinearWithWarmup,
    PowerLR,
)
from lobotomy.train.optim.scheduler import (
    Scheduler,
    SchedulerUnits,
)


@pytest.mark.parametrize("tensor_lr", [False, True])
def test_air_schedule(tensor_lr):
    scheduler = AIR(warmup=20, alpha_f=0.1)
    peak = torch.tensor(10.0) if tensor_lr else 10.0
    assert scheduler.get_lr(peak, 0, 100) == pytest.approx(0)
    assert scheduler.get_lr(peak, 10, 100) == pytest.approx(5)
    assert scheduler.get_lr(peak, 20, 100) == pytest.approx(10)
    assert scheduler.get_lr(peak, 30, 100) == pytest.approx(
        1 + 9 * (1 / math.sqrt(2) - 1 / 3) / (2 / 3)
    )
    assert scheduler.get_lr(peak, 100, 100) == pytest.approx(1)
    assert scheduler.get_lr(peak, 120, 100) == pytest.approx(1)
    values = [float(scheduler.get_lr(peak, step, 100)) for step in range(20, 101)]
    assert all(a > b for a, b in itertools.pairwise(values))


def test_air_configuration_and_horizon():
    scheduler = AIR(warmup_fraction=0.2, time_scale_fraction=0.25, t_max=100)
    assert scheduler.get_lr(1.0, 60, 200) == pytest.approx(
        0.1 + 0.9 * (1 / math.sqrt(3) - 1 / math.sqrt(5)) / (1 - 1 / math.sqrt(5))
    )
    for kwargs in ({"time_scale_fraction": 0}, {"alpha_f": 1.1}, {"warmup": -1}):
        with pytest.raises(OLMoConfigurationError):
            AIR(**({"warmup": 0} | kwargs))
    with pytest.raises(OLMoConfigurationError, match="positive decay duration"):
        AIR(warmup=100).get_lr(1.0, 0, 100)


def test_constant_with_warmup():
    initial_lr = 10.0
    warmup_min_lr = 4.0
    warmup_steps = 3_000
    max_steps = 10_000
    scheduler = ConstantWithWarmup(warmup=warmup_steps, warmup_min_lr=warmup_min_lr)
    assert scheduler.get_lr(initial_lr, 0, max_steps) == 4.0
    assert scheduler.get_lr(initial_lr, 1_000, max_steps) == 6.0
    assert scheduler.get_lr(initial_lr, 3_000, max_steps) == 10.0
    assert scheduler.get_lr(initial_lr, 5_000, max_steps) == 10.0
    assert scheduler.get_lr(initial_lr, 10_000, max_steps) == 10.0


@pytest.mark.parametrize("fractional", [False, True])
@pytest.mark.parametrize("tensor_lr", [False, True])
@pytest.mark.parametrize(
    ("warmup", "decay", "expected"),
    [
        (2, 3, [4, 7, 10, 10, 10, 2 + 16 / 3, 2 + 8 / 3, 2]),
        (0, 3, [10, 10, 10, 10, 10, 2 + 16 / 3, 2 + 8 / 3, 2]),
        (2, 0, [4, 7, 10, 10, 10, 10, 10, 10]),
        (0, 0, [10] * 8),
        (9, 0, [4, 4 + 6 / 9, 4 + 12 / 9, 4 + 30 / 9, 4 + 42 / 9, 4 + 48 / 9, 10, 10]),
    ],
)
def test_wsd_zero_duration_phases(fractional, tensor_lr, warmup, decay, expected):
    """Omitted phases stay finite at step zero and the final step for float and tensor LRs."""
    scheduler = WSD(
        warmup=None if fractional else warmup,
        warmup_fraction=warmup / 10 if fractional else None,
        decay=None if fractional else decay,
        decay_fraction=decay / 10 if fractional else None,
        warmup_min_lr=4.0,
        decay_min_lr=2.0,
    )
    initial_lr = torch.tensor(10.0) if tensor_lr else 10.0
    for step, value in zip([0, 1, 2, 5, 7, 8, 9, 10], expected, strict=False):
        actual = scheduler.get_lr(initial_lr, step, 10)
        assert isinstance(actual, torch.Tensor) == tensor_lr
        assert actual == pytest.approx(value)
    assert initial_lr == 10.0


@pytest.mark.parametrize(("warmup_fraction", "decay_fraction"), [(0, 0), (0.04, 0.04)])
def test_wsd_fractions_rounding_to_zero(warmup_fraction, decay_fraction):
    """Zero and positive fractions that round to zero both produce a stable schedule."""
    scheduler = WSD(warmup_fraction=warmup_fraction, decay_fraction=decay_fraction)
    assert [scheduler.get_lr(0.02, step, 10) for step in range(11)] == [0.02] * 11


@pytest.mark.parametrize("fractional", [False, True])
def test_constant_zero_warmup(fractional):
    """Constant-with-warmup skips a zero or rounded-zero warmup even at step zero."""
    scheduler = ConstantWithWarmup(
        warmup=None if fractional else 0,
        warmup_fraction=0.04 if fractional else None,
    )
    assert [scheduler.get_lr(0.02, step, 10) for step in range(11)] == [0.02] * 11


@pytest.mark.parametrize(
    ("interval", "warmup", "stable", "expected"),
    [
        (8, 2, 2, [2, 6, 10, 10, 10, 8, 6, 4, 2]),
        (6, 2, 0, [2, 6, 10, 8, 6, 4, 2]),
        (6, 0, 2, [10, 10, 10, 8, 6, 4, 2]),
        (4, 0, 0, [10, 8, 6, 4, 2]),
        (1, 0, 0, [10, 2]),
    ],
)
def test_fractionation_phases_repeat(interval, warmup, stable, expected):
    scheduler = FractionationScheduler(interval=interval, warmup=warmup, stable=stable, alpha_f=0.2)
    assert [scheduler.get_lr(10.0, step, 100) for step in range(interval + 1)] == pytest.approx(
        expected
    )
    # Include both sides of every cycle boundary and repeat warmup after each decay.
    for cycle in range(1, 4):
        assert scheduler.get_lr(10.0, cycle * interval, 100) == 2.0
        assert [
            scheduler.get_lr(10.0, cycle * interval + step, 100) for step in range(1, interval + 1)
        ] == pytest.approx(expected[1:])


def test_fractionation_wsd_parity():
    scheduler = FractionationScheduler(interval=8, warmup=2, stable=2, alpha_f=0.2)
    wsd = WSD(warmup=2, decay=4, decay_fraction=None, warmup_min_lr=2.0, decay_min_lr=2.0)
    for step in range(9):
        assert scheduler.get_lr(10.0, step, 100) == pytest.approx(wsd.get_lr(10.0, step, 8))


@pytest.mark.parametrize("alpha_f", [0.0, 0.2, 1.0])
@pytest.mark.parametrize("tensor_lr", [False, True])
def test_fractionation_lr_floor_and_tensor_support(alpha_f, tensor_lr):
    initial_lr = torch.tensor(10.0) if tensor_lr else 10.0
    scheduler = FractionationScheduler(interval=8, warmup=2, stable=2, alpha_f=alpha_f)
    for step in [0, 8, 16, 24]:
        lr = scheduler.get_lr(initial_lr, step, 100)
        assert isinstance(lr, torch.Tensor) == tensor_lr
        assert lr == pytest.approx(10.0 * alpha_f)
    for step in [2, 4, 10, 12, 18, 20]:
        assert scheduler.get_lr(initial_lr, step, 100) == pytest.approx(10.0)
    assert initial_lr == 10.0


def test_fractionation_absolute_timing():
    scheduler = FractionationScheduler(interval=8, warmup=2, stable=2, alpha_f=0.2)
    # A partial final cycle is left intact; extending training does not shift any cycles.
    for t_max in [3, 8, 11, 100]:
        assert scheduler.get_lr(10.0, 11, t_max) == 10.0
        assert scheduler.get_lr(10.0, 16, t_max) == 2.0
    # Out-of-order calls (as when resuming) don't depend on scheduler state.
    for step, expected in [(17, 6.0), (7, 4.0), (10, 10.0), (0, 2.0)]:
        assert scheduler.get_lr(10.0, step, 100) == expected


@pytest.mark.parametrize("units", [SchedulerUnits.steps, SchedulerUnits.tokens])
@pytest.mark.parametrize("tensor_lr", [False, True])
def test_fractionation_set_lr(units, tensor_lr):
    scheduler = FractionationScheduler(interval=8, warmup=2, stable=2, alpha_f=0.2, units=units)
    trainer = Mock(max_steps=100, max_tokens=800, global_step=0, global_train_tokens_seen=0)
    original_lr = torch.tensor(10.0) if tensor_lr else 10.0
    group = {"lr": original_lr}
    if tensor_lr:
        group["initial_lr"] = torch.tensor(10.0)
    for current, expected in [(1, 6.0), (2, 10.0), (8, 2.0), (9, 6.0)]:
        trainer.global_step = current if units == SchedulerUnits.steps else 0
        trainer.global_train_tokens_seen = current if units == SchedulerUnits.tokens else 0
        assert scheduler.set_lr(group, trainer) == pytest.approx(expected)
        assert group["lr"] == pytest.approx(expected)
        assert group["initial_lr"] == 10.0
        if tensor_lr:
            assert group["lr"] is original_lr


def test_fractionation_config_round_trip():
    scheduler = FractionationScheduler(interval=8, warmup=2, stable=2, alpha_f=0.2)
    data = scheduler.as_dict(include_registered_name=True)
    assert data["type"] == "fractionation"
    restored = Scheduler.from_dict(data)
    assert isinstance(restored, FractionationScheduler)
    assert restored == scheduler
    assert restored.merge(["stable=0"]).get_lr(10.0, 5, 100) == pytest.approx(6.0)
    assert FractionationScheduler().get_lr(10.0, 1_000, 100) == 0.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"interval": 0}, "'interval' must be > 0"),
        ({"interval": -1}, "'interval' must be > 0"),
        ({"interval": 1.5}, "'interval' must be an integer"),
        ({"interval": True}, "'interval' must be an integer"),
        ({"warmup": -1}, "must be >= 0"),
        ({"warmup": 0.5}, "'warmup' must be an integer"),
        ({"stable": -1}, "must be >= 0"),
        ({"stable": 0.5}, "'stable' must be an integer"),
        ({"warmup": 1_000}, "to leave time for decay"),
        ({"stable": 900}, "to leave time for decay"),
        ({"stable": 1_000}, "to leave time for decay"),
        ({"alpha_f": -0.1}, "'alpha_f' must be between 0 and 1"),
        ({"alpha_f": 1.1}, "'alpha_f' must be between 0 and 1"),
        ({"alpha_f": float("nan")}, "'alpha_f' must be between 0 and 1"),
    ],
)
def test_fractionation_invalid_config(kwargs, match):
    with pytest.raises(OLMoConfigurationError, match=match):
        FractionationScheduler(**kwargs)


def test_linear_with_warmup():
    initial_lr = 10.0
    warmup_min_lr = 4.0
    warmup_steps = 3_000
    max_steps = 10_000
    alpha_f = 0.2
    scheduler = LinearWithWarmup(warmup=warmup_steps, alpha_f=alpha_f, warmup_min_lr=warmup_min_lr)
    assert scheduler.get_lr(initial_lr, 0, max_steps) == 4.0
    assert scheduler.get_lr(initial_lr, 1_000, max_steps) == 6.0
    assert scheduler.get_lr(initial_lr, 3_000, max_steps) == 10.0
    assert scheduler.get_lr(initial_lr, 5_000, max_steps) == 10.0 - 8.0 * (2_000 / 7_000)
    assert scheduler.get_lr(initial_lr, 10_000, max_steps) == 2.0


def test_cos_with_warmup_scheduler():
    initial_lr = 10.0
    warmup_min_lr = 4.0
    warmup_steps = 3_000
    max_steps = 10_000
    alpha_f = 0.2
    scheduler = CosWithWarmup(warmup=warmup_steps, alpha_f=alpha_f, warmup_min_lr=warmup_min_lr)
    assert scheduler.get_lr(initial_lr, 0, max_steps) == 4.0
    assert scheduler.get_lr(initial_lr, 1_000, max_steps) == 6.0
    assert scheduler.get_lr(initial_lr, 3_000, max_steps) == 10.0
    assert (
        scheduler.get_lr(initial_lr, 5_000, max_steps)
        == 2.0 + 8.0 * (1 + math.cos(math.pi * 2_000 / 7_000)) / 2
    )
    assert scheduler.get_lr(initial_lr, 10_000, max_steps) == 2.0


def test_power_lr():
    initial_lr = 10.0
    warmup_steps = 1_000
    decay_steps = 2_000
    t_max = 10_000
    b = -0.5
    scheduler = PowerLR(warmup=warmup_steps, decay=decay_steps, decay_fraction=None, b=b)

    # Phase 1: linear warmup from 0 to initial_lr over warmup_steps.
    assert scheduler.get_lr(initial_lr, 0, t_max) == pytest.approx(0.0)
    assert scheduler.get_lr(initial_lr, 500, t_max) == pytest.approx(5.0)
    assert scheduler.get_lr(initial_lr, warmup_steps, t_max) == pytest.approx(initial_lr)

    # Phase 2: power-law decay lr = initial_lr * (current / warmup) ** b.
    for current in (2_000, 4_000, 6_000):
        expected = initial_lr * (current / warmup_steps) ** b
        assert scheduler.get_lr(initial_lr, current, t_max) == pytest.approx(expected)

    # Phase 3: linear decay tail from power-phase value at t_max - decay -> decay_min_lr=0.
    decay_start = t_max - decay_steps  # 8_000
    lr_at_tail_start = initial_lr * (decay_start / warmup_steps) ** b
    assert scheduler.get_lr(initial_lr, decay_start, t_max) == pytest.approx(lr_at_tail_start)
    # Midpoint of decay tail: halfway down linearly.
    assert scheduler.get_lr(initial_lr, decay_start + decay_steps // 2, t_max) == pytest.approx(
        lr_at_tail_start * 0.5
    )
    assert scheduler.get_lr(initial_lr, t_max, t_max) == pytest.approx(0.0)


def test_power_lr_errors():
    # b must be negative.
    with pytest.raises(OLMoConfigurationError, match="'b' must be negative"):
        PowerLR(warmup=100, decay=100, decay_fraction=None, b=0.5)

    # Need exactly one of warmup / warmup_fraction.
    with pytest.raises(OLMoConfigurationError, match=r"warmup_fraction.*or.*warmup"):
        PowerLR(decay=100, decay_fraction=None)

    # warmup_fraction out of range.
    with pytest.raises(OLMoConfigurationError, match="warmup_fraction"):
        PowerLR(warmup_fraction=1.5, decay=100, decay_fraction=None)

    # Specifying both 'decay' and 'decay_fraction' is rejected (PowerLR enforces exclusivity).
    with pytest.raises(OLMoConfigurationError, match=r"decay_fraction.*or.*decay"):
        PowerLR(warmup=100, decay=100, decay_fraction=0.1)
