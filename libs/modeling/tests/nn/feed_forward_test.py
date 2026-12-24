import pytest
import torch
import torch.nn.functional as F

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.feed_forward import (
    ActivationFunction,
    FeedForward,
    FeedForwardConfig,
    FeedForwardType,
    FiLMConfig,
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
        f"Estimated FLOPs ({estimated_flops_per_token}) differs too much from actual "
        f"({actual_flops_per_token}), {relative_error=:.2%}, {tolerance=:.2%}"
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


def _stem(d_model: int = 16, hidden_size: int = 32, vocab_size: int = 11, **kwargs):
    config = FeedForwardConfig(
        hidden_size=hidden_size,
        name=FeedForwardType.stem,
        bias=False,
        **kwargs,
    )
    return config, config.build(d_model, vocab_size=vocab_size)


def test_stem_matches_manual_activation():
    seed_all(0)
    d_model, hidden_size, vocab_size = 16, 32, 11
    _, ff = _stem(d_model, hidden_size, vocab_size, dedup=False)

    x = torch.randn(2, 5, d_model)
    input_ids = torch.randint(0, vocab_size, (2, 5))
    expected = torch.nn.functional.silu(ff.w1(x)) * ff.table(input_ids) @ ff.w2.weight.T

    torch.testing.assert_close(ff(x, input_ids=input_ids), expected)
    assert ff.gated is False
    assert not hasattr(ff, "w3")


def test_stem_dedup_matches_naive_lookup():
    seed_all(0)
    d_model, hidden_size, vocab_size = 16, 32, 11
    _, naive = _stem(d_model, hidden_size, vocab_size, dedup=False)
    _, dedup = _stem(d_model, hidden_size, vocab_size, dedup=True)
    dedup.load_state_dict(naive.state_dict())

    # Repeated IDs exercise the inverse-index expansion.
    input_ids = torch.tensor([[0, 1, 1, 2, 0]])
    x = torch.randn(1, 5, d_model)
    torch.testing.assert_close(dedup(x, input_ids=input_ids), naive(x, input_ids=input_ids))


def test_stem_offload_matches_naive_lookup():
    seed_all(0)
    d_model, hidden_size, vocab_size = 16, 32, 11
    _, naive = _stem(d_model, hidden_size, vocab_size, dedup=True)
    _, offloaded = _stem(d_model, hidden_size, vocab_size, offload=True)
    offloaded.load_state_dict(naive.state_dict())

    x = torch.randn(2, 5, d_model)
    input_ids = torch.randint(0, vocab_size, (2, 5))
    with torch.no_grad():
        torch.testing.assert_close(offloaded(x, input_ids=input_ids), naive(x, input_ids=input_ids))
    assert offloaded.table.weight.device.type == "cpu"


def test_stem_offload_requires_no_grad():
    _, ff = _stem(offload=True)
    with pytest.raises(RuntimeError, match="does not support gradients"):
        ff(torch.randn(1, 3, 16), input_ids=torch.zeros(1, 3, dtype=torch.long))


def test_stem_config_num_params():
    config, ff = _stem()
    assert config.num_params(16, vocab_size=11) == sum(p.numel() for p in ff.parameters())


def test_stem_requires_vocab_size():
    with pytest.raises(OLMoConfigurationError, match="requires vocab_size"):
        FeedForwardConfig(hidden_size=32, name=FeedForwardType.stem).build(16)


def test_stem_requires_input_ids():
    _, ff = _stem()
    with pytest.raises(ValueError, match="requires input_ids"):
        ff(torch.randn(1, 3, 16))


def test_stem_rejects_swiglu_limit():
    with pytest.raises(OLMoConfigurationError, match="not supported by STEM"):
        FeedForwardConfig(hidden_size=32, name=FeedForwardType.stem, swiglu_limit=10.0).build(
            16, vocab_size=11
        )


@pytest.mark.parametrize(
    "options",
    [{"offload": True}, {"dedup": False}],
)
def test_stem_options_rejected_for_dense_feed_forward(options: dict):
    with pytest.raises(OLMoConfigurationError, match="only supported by STEM"):
        FeedForwardConfig(hidden_size=32, **options).build(16)


def test_stem_dedup_matches_naive_gradients():
    seed_all(0)
    d_model, hidden_size, vocab_size = 16, 32, 11
    _, naive = _stem(d_model, hidden_size, vocab_size, dedup=False)
    _, dedup = _stem(d_model, hidden_size, vocab_size, dedup=True)
    dedup.load_state_dict(naive.state_dict())

    # Duplicate IDs must accumulate into the same table rows in both paths.
    input_ids = torch.tensor([[0, 1, 1, 2, 0]])
    x = torch.randn(1, 5, d_model)
    naive(x, input_ids=input_ids).sum().backward()
    dedup(x, input_ids=input_ids).sum().backward()
    torch.testing.assert_close(dedup.table.weight.grad, naive.table.weight.grad)


def _film(
    rank: int | None = None,
    name: FeedForwardType = FeedForwardType.default,
    n: int = 1,
):
    d_model, hidden_size = 16, 32
    config = FeedForwardConfig(hidden_size=hidden_size, film=FiLMConfig(rank=rank, n=n), name=name)
    return d_model, hidden_size, config, config.build(d_model)


@pytest.mark.parametrize("n", [1, 4])
@pytest.mark.parametrize("rank", [None, 4])
@pytest.mark.parametrize("name", [FeedForwardType.default, FeedForwardType.ungated])
def test_film_starts_as_identity(rank: int | None, name: FeedForwardType, n: int):
    seed_all(0)
    d_model, _, _, ff = _film(rank, name, n)

    x = torch.randn(2, 5, d_model)
    token_embeddings = torch.randn(2, 5, d_model)
    expected = ff.w2(ff.hidden_activation(x))
    torch.testing.assert_close(ff(x, token_embeddings=token_embeddings), expected)


@pytest.mark.parametrize("n", [1, 4])
def test_film_num_params(n: int):
    for rank in (None, 4):
        d_model, hidden_size, config, ff = _film(rank, n=n)
        assert config.num_params(d_model) == sum(p.numel() for p in ff.parameters())
        # Two scale/shift values per hidden channel plus the projection.
        inner = d_model * n if rank is None else rank
        expected = 2 * hidden_size * (inner + 1)
        if rank is not None:
            expected += rank * d_model * n
        assert (
            config.num_params(d_model)
            - FeedForwardConfig(hidden_size=hidden_size).num_params(d_model)
            == expected
        )


def test_film_modulates_per_position():
    seed_all(0)
    d_model, _, _, ff = _film(rank=4)
    with torch.no_grad():
        ff.film.up_weight.normal_(std=0.1)

    x = torch.randn(2, 5, d_model)
    token_embeddings = torch.randn(2, 5, d_model)
    other_embeddings = token_embeddings.clone()
    other_embeddings[:, 0] += 1.0

    unmodulated = ff.w2(ff.hidden_activation(x))
    modulated = ff(x, token_embeddings=token_embeddings)
    assert not torch.allclose(modulated, unmodulated)

    # The modulation reads only the embedding of its own position.
    changed = ff(x, token_embeddings=other_embeddings)
    assert not torch.allclose(modulated[:, 0], changed[:, 0])
    torch.testing.assert_close(modulated[:, 1:], changed[:, 1:])


@pytest.mark.parametrize("rank", [None, 4])
def test_film_window_reads_prior_embeddings_with_zero_padding(rank: int | None):
    seed_all(0)
    d_model, _, _, ff = _film(rank=rank, n=4)
    with torch.no_grad():
        ff.film.up_weight.normal_(std=0.1)
        ff.film.bias.normal_(std=0.1)
        if ff.film.down_weight is not None:
            ff.film.down_weight.normal_(std=0.1)

    batch, seq_len = 2, 5
    embeddings = torch.randn(batch, seq_len, d_model)
    zeros = embeddings.new_zeros(batch, 3, d_model)
    padded = torch.cat((zeros, embeddings), dim=1)
    windowed = torch.cat([padded[:, start : start + seq_len] for start in range(4)], dim=-1)
    with torch.autocast(embeddings.device.type, enabled=False):
        hidden = windowed.float()
        if ff.film.down_weight is not None:
            hidden = F.linear(hidden, ff.film.down_weight.float())
        expected = F.linear(hidden, ff.film.up_weight.float(), ff.film.bias.float())
    torch.testing.assert_close(ff.film(embeddings), expected)

    # Changing an embedding only affects the current position and the following three.
    changed = embeddings.clone()
    changed[:, 1] += 1.0
    x = torch.randn(batch, seq_len, d_model)
    reference = ff(x, token_embeddings=embeddings)
    updated = ff(x, token_embeddings=changed)
    torch.testing.assert_close(updated[:, :1], reference[:, :1])
    assert all(
        not torch.allclose(updated[:, position], reference[:, position]) for position in range(1, 5)
    )


@pytest.mark.parametrize("name", [FeedForwardType.default, FeedForwardType.ungated])
@pytest.mark.parametrize("rank", [None, 4])
def test_film_window_gradients_reach_prior_embeddings(rank: int | None, name: FeedForwardType):
    seed_all(0)
    d_model, _, _, ff = _film(rank=rank, name=name, n=4)
    with torch.no_grad():
        ff.film.up_weight.normal_(std=0.1)

    x = torch.randn(1, 4, d_model)
    token_embeddings = torch.randn(1, 4, d_model, requires_grad=True)
    ff(x, token_embeddings=token_embeddings).sum().backward()

    assert ff.film.up_weight.grad is not None
    assert token_embeddings.grad is not None
    assert token_embeddings.grad.abs().sum(dim=-1).gt(0).all()


def test_film_requires_token_embeddings():
    _, _, _, ff = _film()
    with pytest.raises(ValueError, match="requires the input token embeddings"):
        ff(torch.randn(1, 3, 16))


def test_film_gradients():
    seed_all(0)
    d_model, _, _, ff = _film(rank=4)
    with torch.no_grad():
        ff.film.up_weight.normal_(std=0.1)

    x = torch.randn(1, 3, d_model)
    token_embeddings = torch.randn(1, 3, d_model, requires_grad=True)
    ff(x, token_embeddings=token_embeddings).sum().backward()

    assert ff.film.down_weight is not None
    assert ff.film.down_weight.grad is not None
    assert ff.film.down_weight.grad.abs().sum() > 0
    assert ff.film.up_weight.grad is not None
    assert token_embeddings.grad is not None
    assert token_embeddings.grad.abs().sum() > 0


def test_film_rejected_for_stem():
    with pytest.raises(OLMoConfigurationError, match="not supported by STEM"):
        FeedForwardConfig(hidden_size=32, name=FeedForwardType.stem, film=FiLMConfig()).build(
            16, vocab_size=11
        )


@pytest.mark.parametrize("rank", [0, -1, 1.5, True])
def test_invalid_film_rank(rank):
    with pytest.raises(OLMoConfigurationError, match="positive integer or None"):
        FiLMConfig(rank=rank)


@pytest.mark.parametrize("n", [0, -1, 1.5, True])
def test_invalid_film_window(n):
    with pytest.raises(OLMoConfigurationError, match="positive integer"):
        FiLMConfig(n=n)
