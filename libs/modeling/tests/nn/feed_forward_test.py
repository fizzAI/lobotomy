
import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.feed_forward import (
    ActivationFunction,
    FeedForward,
    FeedForwardConfig,
    FeedForwardType,
    UngatedFeedForward,
)
from lobotomy.modeling.utils import record_flops
from lobotomy.runtime.random import seed_all


@pytest.mark.parametrize("ungated", [False, True])
def test_feed_forward_num_flops_per_token(ungated: bool):
    seed_all(0)

    d_model = 128
    hidden_size = 4 * d_model
    seq_len = 32
    batch_size = 1

    ff_type = UngatedFeedForward if ungated else FeedForward
    ff = ff_type(d_model=d_model, hidden_size=hidden_size, init_device="cpu")

    x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)

    actual_flops = record_flops(ff, x, with_backward=True)
    actual_flops_per_token = actual_flops // seq_len

    estimated_flops_per_token = ff.num_flops_per_token(seq_len)

    tolerance = 0.02
    relative_error = (
        abs(estimated_flops_per_token - actual_flops_per_token) / actual_flops_per_token
    )
    assert relative_error < tolerance, (
        f"Estimated FLOPs ({estimated_flops_per_token}) differs too much from actual ({actual_flops_per_token}), "
        f"{relative_error=:.2%}, {tolerance=:.2%}"
    )


@pytest.mark.parametrize(
    "activation",
    [ActivationFunction.silu, ActivationFunction.gelu_tanh, ActivationFunction.relu2],
)
def test_feed_forward_activations(activation: ActivationFunction):
    seed_all(0)
    d_model = 128
    hidden_size = 4 * d_model
    batch_size = 2
    seq_len = 32

    ff = FeedForward(
        d_model=d_model, hidden_size=hidden_size, init_device="cpu", activation=activation
    )

    x = torch.randn(batch_size, seq_len, d_model)
    y = ff(x)

    assert y.shape == (batch_size, seq_len, d_model)
    assert not torch.isnan(y).any()
    assert not torch.isinf(y).any()

    y.sum().backward()
    assert ff.w1.weight.grad is not None


@pytest.mark.parametrize("limit", [None, 10.0])
def test_swiglu_clamping(limit: float | None):
    config = FeedForwardConfig(hidden_size=4, bias=False, swiglu_limit=limit)
    ff = config.build(4)
    with torch.no_grad():
        for projection in (ff.w1, ff.w2, ff.w3):
            projection.weight.copy_(torch.eye(4))

    x = torch.tensor([[-20.0, -2.0, 2.0, 20.0]], requires_grad=True)
    y = ff(x)
    # Negative gates retain SiLU's tail; positive gates and both signs of the
    # linear branch saturate at the configured limit.
    expected = torch.nn.functional.silu(x.detach()) * x.detach()
    if limit is not None:
        expected[0, 0] = torch.nn.functional.silu(torch.tensor(-20.0)) * -limit
        expected[0, 3] = torch.nn.functional.silu(torch.tensor(limit)) * limit
    torch.testing.assert_close(y, expected)
    y.sum().backward()
    assert x.grad is not None
    assert x.grad[0, 0] != 0
    if limit is not None:
        assert x.grad[0, 3] == 0
        torch.testing.assert_close(ff.w3.weight.grad[0], torch.zeros(4))
    else:
        assert x.grad[0, 3] > 0


@pytest.mark.parametrize("limit", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_swiglu_limit(limit: float):
    with pytest.raises(OLMoConfigurationError, match="finite and positive"):
        FeedForwardConfig(hidden_size=4, swiglu_limit=limit).build(4)


def test_swiglu_clamping_requires_silu():
    with pytest.raises(OLMoConfigurationError, match="only supports 'silu'"):
        FeedForwardConfig(
            hidden_size=4, activation=ActivationFunction.gelu_tanh, swiglu_limit=10.0
        ).build(4)


def test_ungated_relu2_matches_manual_activation():
    seed_all(0)
    d_model, hidden_size = 16, 32
    ff = UngatedFeedForward(
        d_model=d_model,
        hidden_size=hidden_size,
        bias=False,
        activation=ActivationFunction.relu2,
    )

    x = torch.randn(2, 5, d_model)
    expected = torch.relu(ff.w1(x)).square() @ ff.w2.weight.T
    torch.testing.assert_close(ff(x), expected)

    ff(x).sum().backward()
    assert ff.w1.weight.grad is not None
    assert ff.w1.weight.grad.abs().sum() > 0
    assert not hasattr(ff, "w3")


def test_ungated_config_build():
    config = FeedForwardConfig(
        hidden_size=32,
        name=FeedForwardType.ungated,
        activation=ActivationFunction.relu2,
        bias=False,
    )
    ff = config.build(16)

    assert type(ff) is UngatedFeedForward
    assert ff.activation is ActivationFunction.relu2
    assert ff.gated is False
    assert ff(torch.randn(2, 5, 16)).shape == (2, 5, 16)


@pytest.mark.parametrize("bias", [True, False, None])
def test_ungated_num_params(bias: bool | None):
    config = FeedForwardConfig(hidden_size=32, name=FeedForwardType.ungated, bias=bias)
    ff = config.build(16)
    assert config.num_params(16) == sum(p.numel() for p in ff.parameters())


@pytest.mark.parametrize(
    "name",
    [FeedForwardType.default, FeedForwardType.ungated],
)
def test_num_params_matches_built_module(name: FeedForwardType):
    config = FeedForwardConfig(hidden_size=32, name=name, bias=False)

    ff = config.build(16)
    assert config.num_params(16) == sum(p.numel() for p in ff.parameters())


def test_ungated_rejects_swiglu_limit():
    with pytest.raises(OLMoConfigurationError, match="only supported by gated"):
        FeedForwardConfig(hidden_size=4, name=FeedForwardType.ungated, swiglu_limit=10.0).build(4)
