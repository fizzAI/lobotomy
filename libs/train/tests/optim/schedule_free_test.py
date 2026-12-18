import copy
import math

import pytest
import torch
from torch import nn

from lobotomy.modeling.distributed.checkpoint import (
    load_model_and_optim_state,
    save_model_and_optim_state,
)
from lobotomy.modeling.testing import DEVICES
from lobotomy.optimizer import ScheduleFreeAdamW
from lobotomy.train.optim import ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _step(model: nn.Module, optim, device: torch.device):
    optim.zero_grad(set_to_none=True)
    loss = model(torch.randn(4, 16, device=device)).sum()
    loss.backward()
    optim.latest_loss = loss.detach()
    optim.step()


def test_schedule_free_adamw_config_to_optim():
    config = ScheduleFreeAdamWConfig()
    model = MyModel()
    optim = config.build(model)

    assert isinstance(optim, ScheduleFreeAdamW)
    assert isinstance(optim, config.optimizer())
    assert len(optim.param_groups) == 1
    for group in optim.param_groups:
        assert "initial_lr" in group

    assert config.merge(["lr=1.5", "sf_beta=0.8"]).sf_beta == 0.8
    assert config.merge(["lr=1.5"]).lr == 1.5


@pytest.mark.parametrize("config_class", [ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig])
@pytest.mark.parametrize("device", DEVICES)
def test_schedule_free_adamw_step(device: torch.device, config_class):
    torch.manual_seed(0)
    model = MyModel().train().to(device)
    optim = config_class().build(model)

    optim.train()
    _step(model, optim, device)

    # Per-parameter state should be initialized.
    for p in model.parameters():
        state = optim.state[p]
        for key in ("z", "x", "moment1_ema", "moment2_ema"):
            assert key in state
        assert state["z"].shape == p.shape
        assert state["x"].shape == p.shape
        # The model parameter should now hold the query point y = beta*x + (1-beta)*z.
        beta = optim.sf_beta
        expected = beta * state["x"] + (1 - beta) * state["z"]
        assert torch.allclose(p, expected, atol=1e-6, rtol=1e-6)

    assert optim._step_count == 1


@pytest.mark.parametrize("config_class", [ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig])
@pytest.mark.parametrize("device", DEVICES)
def test_schedule_free_adamw_train_eval_swap(device: torch.device, config_class):
    torch.manual_seed(0)
    model = MyModel().train().to(device)
    optim = config_class().build(model)

    optim.train()
    _step(model, optim, device)

    for p in model.parameters():
        state = optim.state[p]
        # In train mode p == y.
        beta = optim.sf_beta
        assert torch.allclose(p, beta * state["x"] + (1 - beta) * state["z"], atol=1e-6, rtol=1e-6)

    optim.eval()
    for p in model.parameters():
        assert torch.allclose(p, optim.state[p]["x"], atol=1e-6, rtol=1e-6)

    optim.train()
    for p in model.parameters():
        beta = optim.sf_beta
        assert torch.allclose(
            p, beta * optim.state[p]["x"] + (1 - beta) * optim.state[p]["z"], atol=1e-6, rtol=1e-6
        )


@pytest.mark.parametrize("config_class", [ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig])
@pytest.mark.parametrize("device", DEVICES)
def test_schedule_free_adamw_state_dict_roundtrip(device: torch.device, config_class):
    torch.manual_seed(0)
    model1 = MyModel().train().to(device)
    optim1 = config_class().build(model1)

    optim1.train()
    for _ in range(5):
        _step(model1, optim1, device)

    sd = optim1.state_dict()

    model2 = copy.deepcopy(model1).to(device)
    optim2 = config_class().build(model2)
    optim2.load_state_dict(sd)

    assert optim2._step_count == optim1._step_count
    assert optim2._gamma_max == pytest.approx(optim1._gamma_max)
    assert optim2._weight_sum == pytest.approx(optim1._weight_sum)

    for p1, p2 in zip(model1.parameters(), model2.parameters(), strict=False):
        s1, s2 = optim1.state[p1], optim2.state[p2]
        for key in ("z", "x", "moment1_ema", "moment2_ema"):
            assert torch.allclose(s1[key], s2[key], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("config_class", [ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig])
@pytest.mark.parametrize("device", DEVICES)
def test_schedule_free_adamw_checkpoint_roundtrip(device: torch.device, tmp_path, config_class):
    """Ensure the global state survives the distributed-checkpoint flattening path."""
    torch.manual_seed(0)
    model1 = MyModel().train().to(device)
    optim1 = config_class(weight_decay=0.0, c_warmup_steps=0, r=0.0).build(model1)

    optim1.train()
    for _ in range(5):
        _step(model1, optim1, device)

    optim1.eval()
    save_model_and_optim_state(tmp_path, model1, optim1, flatten_optimizer_state=True)

    model2 = MyModel().train().to(device)
    optim2 = config_class(weight_decay=0.0, c_warmup_steps=0, r=0.0).build(model2)
    load_model_and_optim_state(tmp_path, model2, optim2, flatten_optimizer_state=True)

    assert optim2._step_count == optim1._step_count
    assert optim2._gamma_max == pytest.approx(optim1._gamma_max)
    assert optim2._weight_sum == pytest.approx(optim1._weight_sum)

    for p1, p2 in zip(model1.parameters(), model2.parameters(), strict=False):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("config_class", [ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig])
@pytest.mark.parametrize("device", DEVICES)
def test_schedule_free_adamw_anneal_across_total_steps(device: torch.device, config_class):
    torch.manual_seed(0)
    model = MyModel().train().to(device)
    optim = config_class(anneal_steps=-1, weight_decay=0.0, c_warmup_steps=0, r=0.0).build(model)

    # Without the total step count the optimizer should fail loudly.
    optim.train()
    loss = model(torch.randn(4, 16, device=device)).sum()
    loss.backward()
    optim.latest_loss = loss.detach()
    with pytest.raises(ValueError, match="requires the total number of training steps"):
        optim.step()
    optim.zero_grad(set_to_none=True)

    total_steps = 10
    optim.set_total_steps(total_steps)

    betas = []
    for _ in range(total_steps):
        optim.train()
        loss = model(torch.randn(4, 16, device=device)).sum()
        loss.backward()
        optim.latest_loss = loss.detach()
        optim.step()
        optim.zero_grad(set_to_none=True)
        betas.append(optim._beta_tilde)

    sf_beta = optim.sf_beta
    sf_beta_max = optim.sf_beta_max
    expected = [
        1.0
        - math.exp(
            (1 - min(t / total_steps, 1.0)) * math.log1p(-sf_beta)
            + min(t / total_steps, 1.0) * math.log1p(-sf_beta_max)
        )
        for t in range(1, total_steps + 1)
    ]
    assert betas == pytest.approx(expected)
    assert betas[-1] == pytest.approx(sf_beta_max)


@pytest.mark.parametrize("config_class", [ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig])
@pytest.mark.parametrize("device", DEVICES)
def test_schedule_free_adamw_anneal_total_steps_checkpoint_roundtrip(
    device: torch.device, tmp_path, config_class
):
    """Ensure the total step count survives the distributed-checkpoint flattening path."""
    torch.manual_seed(0)
    model1 = MyModel().train().to(device)
    optim1 = config_class(weight_decay=0.0, c_warmup_steps=0, r=0.0, anneal_steps=-1).build(model1)
    optim1.set_total_steps(100)

    optim1.train()
    for _ in range(5):
        _step(model1, optim1, device)

    optim1.eval()
    save_model_and_optim_state(tmp_path, model1, optim1, flatten_optimizer_state=True)

    model2 = MyModel().train().to(device)
    optim2 = config_class(weight_decay=0.0, c_warmup_steps=0, r=0.0, anneal_steps=-1).build(model2)
    load_model_and_optim_state(tmp_path, model2, optim2, flatten_optimizer_state=True)

    assert optim2._total_steps == 100
    assert optim2._beta_tilde == pytest.approx(optim1._beta_tilde)
    assert optim2._step_count == optim1._step_count


@pytest.mark.parametrize("config_class", [ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig])
@pytest.mark.parametrize("device", DEVICES)
def test_schedule_free_adamw_converges(device: torch.device, config_class):
    torch.manual_seed(0)

    class Quadratic(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(100, device=device))

        def forward(self):
            return ((self.w - 3.0) ** 2).sum()

    model = Quadratic()
    optim = config_class(lr=1.0, weight_decay=0.0, warmup_steps=0, c_warmup_steps=0, r=0.0).build(
        model
    )

    losses = []
    for _ in range(500):
        optim.train()
        loss = model()
        loss.backward()
        optim.latest_loss = loss.detach()
        optim.step()
        optim.zero_grad()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.01
