from copy import deepcopy

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import (
    DynamicSigmoidResidualGate,
    DynamicSigmoidResidualGateConfig,
    InfiLoopResidualGate,
    InfiLoopResidualGateConfig,
    LoopConfig,
    LoopResidualGateConfig,
    SigmoidResidualGate,
    SigmoidResidualGateConfig,
    TransformerConfig,
    TransformerType,
)


def test_infiloop_gate_matches_unbounded_attention():
    gate = InfiLoopResidualGate(d_model=6, beta_init=0.5, eps=1e-6, clamp=8.0)
    torch.nn.init.normal_(gate.score_weight, std=0.5)
    torch.nn.init.uniform_(gate.beta_logit, -2.0, 2.0)
    states = [torch.randn(2, 3, 6) for _ in range(4)]
    out = gate.start(states[0])
    outputs = [out]
    for state in states[1:]:
        out = gate.step(out, state)
        outputs.append(out)

    beta = gate.beta_logit.double().sigmoid()
    weight = gate.score_weight.double()
    scores = []
    for state in states:
        value = state.double()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + gate.eps)
        scores.append((value @ weight).clamp(-gate.clamp, gate.clamp).exp().unsqueeze(-1))

    for t, output in enumerate(outputs):
        numerator = torch.zeros_like(states[0], dtype=torch.double)
        denominator = torch.zeros(2, 3, 1, dtype=torch.double)
        for i in range(t + 1):
            decay = beta ** (t - i)
            numerator = numerator + decay * scores[i] * states[i].double()
            denominator = denominator + decay * scores[i]
        torch.testing.assert_close(output.double(), numerator / denominator, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_infiloop_gate_preserves_fp32_aggregation_under_autocast(state_dtype):
    generator = torch.Generator().manual_seed(19)
    gate = InfiLoopResidualGate(d_model=16)
    torch.nn.init.normal_(gate.score_weight, std=0.5, generator=generator)
    reference = deepcopy(gate)
    states = [torch.randn(2, 3, 16, generator=generator).to(state_dtype) for _ in range(16)]

    expected = reference.start(states[0])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = gate.start(states[0])
        for state in states[1:]:
            actual = gate.step(actual, state)
            assert gate._numerator.dtype == torch.float32
            assert gate._denominator.dtype == torch.float32
            with torch.autocast("cpu", enabled=False):
                expected = reference.step(expected, state)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    actual.float().square().sum().backward()
    expected.float().square().sum().backward()
    for parameter, expected_parameter in zip(
        gate.parameters(), reference.parameters(), strict=False
    ):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)


def test_infiloop_gate_step_requires_start():
    gate = InfiLoopResidualGate(d_model=4)
    x = torch.randn(1, 2, 4)
    with pytest.raises(RuntimeError):
        gate.step(x, x)
    gate.start(x)
    gate.step(x, x)
    gate.reset()
    with pytest.raises(RuntimeError):
        gate.step(x, x)


def test_sigmoid_gate_gates_updates():
    gate = SigmoidResidualGate(d_model=6, init_value=0.75)
    torch.testing.assert_close(gate.weight.sigmoid(), torch.full((6,), 0.75))
    h_prev, h_body = torch.randn(2, 3, 6), torch.randn(2, 3, 6)
    out = gate.step(h_prev, h_body)
    g = gate.weight.double().sigmoid()
    expected = h_prev.double() + g * (h_body.double() - h_prev.double())
    torch.testing.assert_close(out.double(), expected, atol=1e-6, rtol=1e-5)
    out.sum().backward()
    assert gate.weight.grad is not None
    assert gate.weight.grad.abs().sum() > 0


def test_dynamic_sigmoid_starts_constant_and_learns_both_projections():
    generator = torch.Generator().manual_seed(17)
    gate = DynamicSigmoidResidualGate(d_model=8, rank=3, init_value=0.3)
    previous, proposal = [torch.randn(2, 4, 8, generator=generator) for _ in range(2)]
    expected = previous + 0.3 * (proposal - previous)
    torch.testing.assert_close(gate.step(previous, proposal), expected)
    assert gate.down_weight.count_nonzero() > 0

    optimizer = torch.optim.AdamW(gate.parameters(), lr=0.01, weight_decay=0)
    for step in range(2):
        optimizer.zero_grad()
        gate.step(previous, proposal).square().sum().backward()
        assert gate.up_weight.grad.count_nonzero() > 0
        assert bool(gate.down_weight.grad.count_nonzero()) == (step > 0)
        optimizer.step()


def test_dynamic_sigmoid_conditions_each_channel_on_both_states():
    gate = DynamicSigmoidResidualGate(d_model=4, rank=2)
    with torch.no_grad():
        gate.down_weight.zero_()
        gate.down_weight[0, 0] = 1
        gate.down_weight[1, 5] = 1
        gate.up_weight[0, 0] = 2
        gate.up_weight[1, 1] = 2

    previous = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]])
    proposal = -previous
    acceptance = (gate.step(previous, proposal) - previous) / (proposal - previous)
    assert acceptance[0, 0, 0] < acceptance[0, 1, 0]
    assert acceptance[0, 0, 1] > acceptance[0, 1, 1]
    torch.testing.assert_close(acceptance[..., 2:], torch.full_like(acceptance[..., 2:], 0.5))


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_dynamic_sigmoid_autocast_matches_fp32_values_and_gradients(state_dtype):
    generator = torch.Generator().manual_seed(23)
    gate = DynamicSigmoidResidualGate(d_model=8, rank=3)
    torch.nn.init.normal_(gate.up_weight, generator=generator)
    reference = deepcopy(gate)
    previous, proposal = [
        torch.randn(2, 4, 8, generator=generator).to(state_dtype) for _ in range(2)
    ]
    expected = reference.step(previous, proposal)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = gate.step(previous, proposal)
    assert actual.dtype == state_dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.float().square().sum().backward()
    expected.float().square().sum().backward()
    for parameter, expected_parameter in zip(
        gate.parameters(), reference.parameters(), strict=False
    ):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)


@pytest.mark.parametrize(
    "kwargs",
    [{"rank": value} for value in (0, -1, True, 1.5)]
    + [{"init_value": value} for value in (0, 1, float("nan"))]
    + [{"eps": value} for value in (0, -1, float("inf"), float("nan"))],
)
def test_dynamic_sigmoid_rejects_invalid_config(kwargs):
    with pytest.raises(OLMoConfigurationError):
        DynamicSigmoidResidualGateConfig(**kwargs)


def test_invalid_residual_gate_configs():
    with pytest.raises(OLMoConfigurationError):
        SigmoidResidualGateConfig(init_value=0.0)
    with pytest.raises(OLMoConfigurationError):
        SigmoidResidualGateConfig(init_value=1.0)
    with pytest.raises(OLMoConfigurationError):
        InfiLoopResidualGateConfig(beta_init=0.0)
    with pytest.raises(OLMoConfigurationError):
        InfiLoopResidualGateConfig(beta_init=1.0)
    with pytest.raises(OLMoConfigurationError):
        InfiLoopResidualGateConfig(eps=0.0)
    with pytest.raises(OLMoConfigurationError):
        InfiLoopResidualGateConfig(clamp=0.0)


def test_residual_gate_config_round_trip():
    loop = LoopConfig(loop_counts=[2], residual_gate=InfiLoopResidualGateConfig())
    restored = LoopConfig.from_dict(loop.as_config_dict())
    assert restored == loop
    assert isinstance(restored.residual_gate, InfiLoopResidualGateConfig)

    restored = LoopConfig.from_dict({"loop_counts": [2], "residual_gate": {"type": "sigmoid"}})
    assert restored.residual_gate == SigmoidResidualGateConfig()

    dynamic = LoopConfig(
        loop_counts=[2],
        residual_gate=DynamicSigmoidResidualGateConfig(rank=5, init_value=0.25, eps=1e-5),
    )
    assert LoopConfig.from_dict(dynamic.as_config_dict()) == dynamic

    with pytest.raises(KeyError, match="not registered name"):
        LoopConfig.from_dict({"loop_counts": [2], "residual_gate": {"type": "bogus"}})


@pytest.mark.parametrize(
    "residual_gate",
    [SigmoidResidualGateConfig(), InfiLoopResidualGateConfig(), DynamicSigmoidResidualGateConfig()],
    ids=["sigmoid", "infiloop", "dynamic_sigmoid"],
)
def test_residual_gate_param_counts(residual_gate):
    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        name=TransformerType.looped,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        loop=LoopConfig(loop_counts=[2], residual_gate=residual_gate),
    )
    model = config.build()
    model.init_weights(max_seq_len=4)
    assert config.num_params == config.num_active_params == model.num_params
    assert model.num_params == sum(p.numel() for p in model.parameters())


def test_registered_names():
    assert LoopResidualGateConfig.get_registered_names() == [
        "infiloop",
        "sigmoid",
        "dynamic_sigmoid",
    ]
    assert LoopResidualGateConfig.get_registered_class("infiloop") is InfiLoopResidualGateConfig
    assert LoopResidualGateConfig.get_registered_class("sigmoid") is SigmoidResidualGateConfig
    assert (
        LoopResidualGateConfig.get_registered_class("dynamic_sigmoid")
        is DynamicSigmoidResidualGateConfig
    )
