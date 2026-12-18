"""Compare optimizer variants and fixed Schedule-Free updates to references."""

import pytest
import torch

from lobotomy.optimizer import Lion, Muon, ScheduleFreeAdamW, SkipStepLion, SkipStepMuon


@pytest.mark.parametrize(
    "regular_type,skip_type,shape,kwargs",
    [
        (Lion, SkipStepLion, (4,), {"lr": 1e-4}),
        (
            Muon,
            SkipStepMuon,
            (2, 3),
            {"lr": 0.02, "adjust_lr": None, "weight_decay": 0.1},
        ),
    ],
)
def test_skip_variant_matches_regular_when_no_spikes(
    regular_type, skip_type, shape, kwargs
) -> None:
    torch.manual_seed(42)
    initial = torch.randn(shape)
    regular_parameter = torch.nn.Parameter(initial.clone())
    skip_parameter = torch.nn.Parameter(initial.clone())
    regular = regular_type([regular_parameter], **kwargs)
    skip = skip_type([skip_parameter], **kwargs)

    for _ in range(5):
        gradient = torch.randn_like(initial)
        regular_parameter.grad = gradient.clone()
        skip_parameter.grad = gradient.clone()
        skip.latest_loss = 1.0
        skip.latest_grad_norm = 1.0
        regular.step()
        skip.step()
        assert skip.step_skipped.item() == 0.0
        torch.testing.assert_close(skip_parameter, regular_parameter)


def test_fixed_schedule_free_matches_three_iterate_reference() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    optimizer = ScheduleFreeAdamW(
        [parameter],
        lr=0.1,
        betas=(0.0, 0.0),
        eps=1e-8,
        weight_decay=0.0,
        sf_beta=0.5,
        sf_beta_max=0.5,
        weight_lr_power=0.0,
    )
    base = parameter.detach().clone()
    average = base.clone()

    for step, gradient in enumerate(
        (
            torch.tensor([1.0, -2.0]),
            torch.tensor([-3.0, 4.0]),
            torch.tensor([0.5, -0.25]),
        ),
        start=1,
    ):
        parameter.grad = gradient.clone()
        base.addcdiv_(gradient, gradient.abs().add(1e-8), value=-0.1)
        average.lerp_(base, 1 / step)
        query = average.lerp(base, 0.5)

        optimizer.step()

        torch.testing.assert_close(optimizer.state[parameter]["z"], base)
        torch.testing.assert_close(optimizer.state[parameter]["x"], average)
        torch.testing.assert_close(parameter, query)
