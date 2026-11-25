from typing import Any

import pytest
import torch
from torch.distributed.tensor import Shard, init_device_mesh

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.distributed.checkpoint import (
    load_model_and_optim_state,
    save_model_and_optim_state,
)
from lobotomy.modeling.nn.feed_forward import (
    ActivationFunction,
    BottleneckGatedFeedForward,
    FeedForward,
    FeedForwardConfig,
    FeedForwardType,
    UngatedFeedForward,
)
from lobotomy.modeling.testing import BACKENDS, run_distributed_test
from lobotomy.modeling.utils import record_flops
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.distributed import get_rank, get_world_size
from lobotomy.runtime.random import seed_all


def _run_tensor_parallel_feed_forward(
    checkpoint_dir: str,
    inputs_path: str,
    outputs_path: str,
    ff_kwargs: dict[str, Any],
    ungated: bool,
):
    device = get_default_device()
    mesh = init_device_mesh(device.type, (get_world_size(),), mesh_dim_names=("tp",))

    ff_type = UngatedFeedForward if ungated else FeedForward
    ff = ff_type(init_device=device.type, **ff_kwargs)

    ff.apply_tp(mesh["tp"], output_layout=Shard(1), use_local_output=False)
    load_model_and_optim_state(checkpoint_dir, ff)

    # Input x is replicated across ranks, output y is sharded on the sequence dimension.
    x = torch.load(inputs_path, map_location=device)
    y_local = ff(x).to_local()

    # Backward to exercise graph in TP mode.
    y_local.sum().backward()

    # Check the local shard of the output is the same as the corresponding shard of the reference output
    y_ref = torch.load(outputs_path, map_location=device)
    rank, world_size = get_rank(), get_world_size()
    chunk = x.size(1) // world_size
    y_ref_local = y_ref[:, rank * chunk : (rank + 1) * chunk, :]
    if ff_kwargs.get("swiglu_limit") is not None:
        # Large inputs exercise saturation; sharded FP32 reductions then have
        # larger absolute rounding differences than the unclamped test.
        torch.testing.assert_close(y_ref_local, y_local, atol=1e-4, rtol=1e-5)
    else:
        torch.testing.assert_close(y_ref_local, y_local)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("ungated", "swiglu_limit"), [(False, None), (False, 10.0), (True, None)])
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_tensor_parallel_feed_forward(
    backend: str, ungated: bool, swiglu_limit: float | None, tmp_path
):
    device = torch.device("cuda") if "nccl" in backend else torch.device("cpu")

    seed_all(0)
    d_model = 128
    hidden = 4 * d_model
    ff_kwargs: dict[str, Any] = {
        "d_model": d_model,
        "hidden_size": hidden,
        "swiglu_limit": swiglu_limit,
    }
    ff_type = UngatedFeedForward if ungated else FeedForward
    ff = ff_type(init_device=device.type, **ff_kwargs)

    bs, seq_len = 2, 64
    x = torch.randn(bs, seq_len, d_model, device=device)
    if swiglu_limit is not None:
        x.mul_(20)
    y = ff(x)

    outputs_path = tmp_path / "ff_y.pt"
    torch.save(y, outputs_path)
    inputs_path = tmp_path / "ff_x.pt"
    torch.save(x, inputs_path)
    checkpoint_dir = tmp_path / "checkpoint"
    save_model_and_optim_state(checkpoint_dir, ff)

    run_distributed_test(
        _run_tensor_parallel_feed_forward,
        backend=backend,
        start_method="spawn",
        func_args=(checkpoint_dir, inputs_path, outputs_path, ff_kwargs, ungated),
    )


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


@pytest.mark.parametrize(
    "name",
    [FeedForwardType.default, FeedForwardType.normalized, FeedForwardType.bottleneck_gated],
)
@pytest.mark.parametrize("limit", [None, 10.0])
def test_swiglu_clamping(name: FeedForwardType, limit: float | None):
    config = FeedForwardConfig(
        hidden_size=4,
        name=name,
        bias=None if name == FeedForwardType.normalized else False,
        swiglu_limit=limit,
        **({"bottleneck_rank": 2} if name == FeedForwardType.bottleneck_gated else {}),
    )
    ff = config.build(4)
    with torch.no_grad():
        for projection in (ff.w1, ff.w2, ff.w3):
            projection.weight.copy_(torch.eye(4))
        if name == FeedForwardType.normalized:
            ff.sw1.fill_(0.5)
        if name == FeedForwardType.bottleneck_gated:
            # Neutralize the gate branch so the base expectations hold unchanged.
            ff.wb2.weight.zero_()
            if ff.wb2.bias is not None:
                ff.wb2.bias.zero_()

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


def test_bottleneck_gated_matches_feed_forward_with_zeroed_gate():
    seed_all(0)
    d_model, hidden_size, rank = 16, 32, 4

    base = FeedForward(d_model=d_model, hidden_size=hidden_size, bias=False)
    gated = BottleneckGatedFeedForward(
        d_model=d_model, hidden_size=hidden_size, bottleneck_rank=rank, bias=False
    )
    with torch.no_grad():
        gated.w1.weight.copy_(base.w1.weight)
        gated.w2.weight.copy_(base.w2.weight)
        gated.w3.weight.copy_(base.w3.weight)
        gated.wb2.weight.zero_()

    x = torch.randn(2, 8, d_model)
    torch.testing.assert_close(gated(x), base(x))

    gated(x).sum().backward()
    base(x).sum().backward()
    torch.testing.assert_close(gated.w2.weight.grad, base.w2.weight.grad)


def test_bottleneck_gated_near_identity_at_init():
    seed_all(0)
    d_model, hidden_size, rank = 16, 32, 4

    base = FeedForward(d_model=d_model, hidden_size=hidden_size, bias=False)
    gated = BottleneckGatedFeedForward(
        d_model=d_model, hidden_size=hidden_size, bottleneck_rank=rank, bias=False
    )
    with torch.no_grad():
        gated.w1.weight.copy_(base.w1.weight)
        gated.w2.weight.copy_(base.w2.weight)
        gated.w3.weight.copy_(base.w3.weight)

    x = torch.randn(2, 8, d_model)
    # The gate branch is initialized near zero, so the module starts out
    # approximately equivalent to the ungated FeedForward.
    torch.testing.assert_close(gated(x), base(x), rtol=0.05, atol=0.05)


def test_bottleneck_gated_gradients_flow_to_bottleneck():
    seed_all(0)
    config = FeedForwardConfig(
        hidden_size=32, name=FeedForwardType.bottleneck_gated, bottleneck_rank=4, bias=False
    )
    ff = config.build(16)

    x = torch.randn(2, 8, 16)
    ff(x).sum().backward()

    for param in (ff.wb1.weight, ff.wb2.weight):
        assert param.grad is not None
        assert param.grad.abs().sum() > 0


@pytest.mark.parametrize("bias", [True, False])
def test_bottleneck_gated_num_params(bias: bool):
    d_model, hidden_size, rank = 16, 32, 4
    config = FeedForwardConfig(
        hidden_size=hidden_size,
        name=FeedForwardType.bottleneck_gated,
        bottleneck_rank=rank,
        bias=bias,
    )
    ff = config.build(d_model)
    assert config.num_params(d_model) == sum(p.numel() for p in ff.parameters())


def test_bottleneck_gated_requires_rank():
    with pytest.raises(OLMoConfigurationError, match="bottleneck_rank is required"):
        FeedForwardConfig(hidden_size=4, name=FeedForwardType.bottleneck_gated).build(4)


@pytest.mark.parametrize(
    "name",
    [FeedForwardType.default, FeedForwardType.normalized, FeedForwardType.ungated],
)
def test_bottleneck_rank_rejected_for_other_variants(name: FeedForwardType):
    with pytest.raises(OLMoConfigurationError, match="bottleneck_rank is only supported"):
        FeedForwardConfig(hidden_size=4, name=name, bottleneck_rank=2).build(4)


@pytest.mark.parametrize("rank", [0, -1])
def test_invalid_bottleneck_rank(rank: int):
    with pytest.raises(OLMoConfigurationError, match="bottleneck_rank must be a positive integer"):
        FeedForwardConfig(
            hidden_size=4, name=FeedForwardType.bottleneck_gated, bottleneck_rank=rank
        ).build(4)


def test_bottleneck_gated_tp_not_implemented():
    ff = FeedForwardConfig(
        hidden_size=8, name=FeedForwardType.bottleneck_gated, bottleneck_rank=2
    ).build(4)
    with pytest.raises(NotImplementedError, match="TP is not implemented"):
        ff.apply_tp(None)  # type: ignore[arg-type]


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
    [
        FeedForwardType.default,
        FeedForwardType.normalized,
        FeedForwardType.bottleneck_gated,
        FeedForwardType.ungated,
    ],
)
def test_num_params_matches_built_module(name: FeedForwardType):
    if name == FeedForwardType.bottleneck_gated:
        config = FeedForwardConfig(hidden_size=32, name=name, bias=False, bottleneck_rank=4)
    elif name == FeedForwardType.normalized:
        config = FeedForwardConfig(hidden_size=32, name=name)
    else:
        config = FeedForwardConfig(hidden_size=32, name=name, bias=False)

    ff = config.build(16)
    assert config.num_params(16) == sum(p.numel() for p in ff.parameters())


def test_ungated_rejects_swiglu_limit():
    with pytest.raises(OLMoConfigurationError, match="only supported by gated"):
        FeedForwardConfig(hidden_size=4, name=FeedForwardType.ungated, swiglu_limit=10.0).build(4)
