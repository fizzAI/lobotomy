"""Regressions for low-precision models with FP32 Schedule-Free state."""

import copy

import pytest
import torch

from lobotomy.optimizer import ScheduleFreeAdamW, ScheduleFreePlusAdamW

OPTIMIZERS = (ScheduleFreeAdamW, ScheduleFreePlusAdamW)
STATE_KEYS = ("x", "z", "moment1_ema", "moment2_ema")


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_low_precision_model_matches_fp32_state_updates(optimizer_type, dtype):
    initial = [torch.tensor([1.0, -0.5]), torch.tensor([0.25, 0.75])]
    params = [torch.nn.Parameter(value.to(dtype)) for value in initial]
    reference_params = [torch.nn.Parameter(value.clone()) for value in initial]
    kwargs = dict(lr=0.0025, betas=(0.9, 0.999), weight_decay=5, warmup_steps=3)
    if optimizer_type is ScheduleFreePlusAdamW:
        kwargs["max_eta"] = 1.0
    optimizer = optimizer_type(params, **kwargs)
    reference = optimizer_type(reference_params, **kwargs)
    optimizer.train()
    reference.train()

    for step in range(20):
        for p, reference_p in zip(params, reference_params):
            # Decay is evaluated at the model's rounded query point in both runs.
            with torch.no_grad():
                reference_p.copy_(p.float())
            gradient = torch.tensor([0.125, -0.25]) * (-1 if step % 3 == 0 else 1)
            p.grad = gradient.to(dtype)
            reference_p.grad = p.grad.float()
        optimizer.latest_loss = 1.0
        reference.latest_loss = 1.0
        optimizer.step()
        reference.step()
        for p, reference_p in zip(params, reference_params):
            assert p.dtype == dtype
            torch.testing.assert_close(p, reference_p.to(dtype), rtol=0, atol=0)
            for key in STATE_KEYS:
                assert optimizer.state[p][key].dtype == torch.float32
                torch.testing.assert_close(
                    optimizer.state[p][key],
                    reference.state[reference_p][key],
                    rtol=0,
                    atol=0,
                )


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_query_swap_blends_before_casting(optimizer_type, dtype):
    p = torch.nn.Parameter(torch.ones(2, dtype=dtype))
    optimizer = optimizer_type([p])
    optimizer._init_state(p, optimizer.param_groups[0])
    state = optimizer.state[p]
    state["x"].copy_(torch.tensor([1.003, -1.003]))
    state["z"].copy_(torch.tensor([0.9, -0.9]))
    x, z = state["x"].clone(), state["z"].clone()
    expected = x.lerp(z, 1 - optimizer.sf_beta).to(dtype)
    optimizer.train()
    torch.testing.assert_close(p, expected, rtol=0, atol=0)
    optimizer.eval()
    torch.testing.assert_close(p, x.to(dtype), rtol=0, atol=0)
    optimizer.train()
    torch.testing.assert_close(p, expected, rtol=0, atol=0)
    torch.testing.assert_close(state["x"], x, rtol=0, atol=0)
    torch.testing.assert_close(state["z"], z, rtol=0, atol=0)


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
@pytest.mark.parametrize("checkpoint_dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_preserves_or_promotes_state_without_roundtrip(optimizer_type, checkpoint_dtype):
    p = torch.nn.Parameter(torch.ones(2))
    optimizer = optimizer_type([p])
    p.grad = torch.ones_like(p)
    optimizer.latest_loss = 1.0
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    saved_state = saved["state"][saved["param_groups"][0]["params"][0]]
    for i, key in enumerate(STATE_KEYS):
        saved_state[key] = torch.tensor([1.003 + i, 0.0001234]).to(checkpoint_dtype)
    restored_p = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    restored = optimizer_type([restored_p])
    restored.load_state_dict(saved)
    for key in STATE_KEYS:
        torch.testing.assert_close(
            restored.state[restored_p][key], saved_state[key].float(), rtol=0, atol=0
        )
        assert restored.state[restored_p][key].dtype == torch.float32
    restored.train()
    restored_p.grad = torch.ones_like(restored_p)
    restored.latest_loss = 1.0
    restored.step()
    # Loading/stepping must not mutate the caller's checkpoint tensors.
    for i, key in enumerate(STATE_KEYS):
        expected = torch.tensor([1.003 + i, 0.0001234]).to(checkpoint_dtype)
        torch.testing.assert_close(saved_state[key], expected, rtol=0, atol=0)


def test_bf16_model_converges_on_long_tail_quadratic():
    p = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
    optimizer = ScheduleFreeAdamW(
        [p],
        lr=0.0025,
        betas=(0.9, 0.999),
        weight_decay=5,
        warmup_steps=750,
        c_warmup_steps=1500,
        r=1,
        anneal_steps=-1,
    )
    optimizer.set_total_steps(10000)
    optimizer.train()
    for _ in range(5000):
        p.grad = p.detach().clone()
        optimizer.step()
    assert abs(p.item()) < 0.001
    assert abs(optimizer.state[p]["x"].item()) < 0.001
    assert abs(optimizer.state[p]["z"].item()) < 0.001


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
def test_bf16_second_moment_decays_and_small_decay_is_retained(optimizer_type):
    p = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
    optimizer = optimizer_type([p], lr=0.0025, betas=(0.9, 0.999), weight_decay=5)
    optimizer._init_state(p, optimizer.param_groups[0])
    state = optimizer.state[p]
    state["moment2_ema"].fill_(1)
    if optimizer_type is ScheduleFreePlusAdamW:
        # A prior nonzero denominator allows a Polyak step on zero gradients.
        optimizer._polyak_ema = 1.0
        optimizer._polyak_ema_count = 1
    p.grad = torch.zeros_like(p)
    optimizer.latest_loss = 1.0
    optimizer.step()
    torch.testing.assert_close(state["moment2_ema"], torch.tensor([0.999]))
    assert state["z"].item() < 1.0


@pytest.mark.parametrize("optimizer_type", OPTIMIZERS)
def test_non_fp32_state_dtype_is_rejected(optimizer_type):
    with pytest.raises(ValueError, match="must use torch.float32"):
        optimizer_type([torch.nn.Parameter(torch.ones(1))], dtype=torch.bfloat16)
