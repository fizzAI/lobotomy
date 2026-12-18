import pytest
import torch

from lobotomy.optimizer import ScheduleFreePlusAdamW


def _step_quadratic(
    optimizer,
    parameter: torch.nn.Parameter,
    target: torch.Tensor,
    *,
    gradient_scale: float = 1.0,
) -> None:
    loss = 0.5 * (parameter - target).square().sum()
    optimizer.latest_loss = loss
    loss.backward()
    parameter.grad.mul_(gradient_scale)
    optimizer.latest_gradient_scale = gradient_scale
    optimizer.step()
    optimizer.zero_grad()


def test_polyak_update_is_invariant_to_uniform_gradient_scaling():
    torch.manual_seed(3)
    initial = torch.randn(4, 4)
    target = torch.randn_like(initial)
    outputs = []
    etas = []

    for gradient_scale in (1.0, 0.01):
        parameter = torch.nn.Parameter(initial.clone())
        optimizer = ScheduleFreePlusAdamW(
            [parameter],
            betas=(0.0, 0.0),
            eps=0.0,
            lr=1.0,
            weight_decay=0.0,
            sf_beta=0.0,
            polyak_beta=0.9,
        )

        for _ in range(3):
            _step_quadratic(
                optimizer,
                parameter,
                target,
                gradient_scale=gradient_scale,
            )
        outputs.append(parameter.detach().clone())
        etas.append(optimizer.polyak_eta)

    torch.testing.assert_close(outputs[0], outputs[1])
    assert etas[0] == pytest.approx(etas[1])


def test_gradient_scale_is_consumed_by_one_step():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = ScheduleFreePlusAdamW([parameter], betas=(0.0, 0.0), eps=0.0, weight_decay=0.0)
    parameter.grad = torch.ones_like(parameter)
    optimizer.latest_loss = torch.tensor(1.0)
    optimizer.latest_gradient_scale = 0.25

    optimizer.step()

    assert optimizer.latest_gradient_scale == 1.0
    assert optimizer.polyak_metrics()["polyak gradient scale"] == 0.25


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan")])
def test_gradient_scale_must_be_finite_and_positive(scale):
    optimizer = ScheduleFreePlusAdamW([torch.nn.Parameter(torch.ones(1))])
    with pytest.raises(ValueError, match="finite and positive"):
        optimizer.latest_gradient_scale = scale
