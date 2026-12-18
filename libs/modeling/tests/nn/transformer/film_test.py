"""FiLM modulation of feed-forward modules, conditioned on the input token embedding."""

import dataclasses
import json

import pytest
import torch

from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.feed_forward import FeedForward, FiLMConfig
from lobotomy.modeling.nn.hf.config import get_hf_config
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.nn.transformer.npu_graph import NPUBlockGraph
from lobotomy.modeling.testing import requires_npu


def _config(rank: int | None = None) -> TransformerConfig:
    config = TransformerConfig.llama_like(
        d_model=32, vocab_size=64, n_layers=2, n_heads=2, hidden_size_multiple_of=8
    )
    block = dataclasses.replace(
        config.block,
        feed_forward=dataclasses.replace(config.block.feed_forward, film=FiLMConfig(rank=rank)),
    )
    return dataclasses.replace(config, block=block)


def test_film_starts_as_unmodulated_model():
    plain = TransformerConfig.llama_like(
        d_model=32, vocab_size=64, n_layers=2, n_heads=2, hidden_size_multiple_of=8
    )
    plain_model = plain.build()
    plain_model.init_weights()
    film_model = _config().build()
    film_model.init_weights()
    film_model.load_state_dict(plain_model.state_dict(), strict=False)

    input_ids = torch.randint(0, 64, (2, 8))
    torch.testing.assert_close(film_model(input_ids), plain_model(input_ids))


def test_film_changes_output_and_receives_gradient():
    model = _config(rank=4).build()
    model.init_weights()
    film = model.blocks["0"].feed_forward.film
    assert film is not None

    input_ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        reference = model(input_ids)
        film.up_weight.normal_(std=0.1)
        assert not torch.allclose(model(input_ids), reference)

    model.blocks["0"].feed_forward.film.up_weight.grad = None
    model(input_ids).sum().backward()
    down_grad = model.blocks["0"].feed_forward.film.down_weight.grad
    assert down_grad is not None
    assert down_grad.abs().sum() > 0


def test_film_state_dict_keys():
    model = _config(rank=4).build()
    keys = {name for name in model.state_dict() if ".film." in name}
    assert keys == {
        "blocks.0.feed_forward.film.down_weight",
        "blocks.0.feed_forward.film.up_weight",
        "blocks.0.feed_forward.film.bias",
        "blocks.1.feed_forward.film.down_weight",
        "blocks.1.feed_forward.film.up_weight",
        "blocks.1.feed_forward.film.bias",
    }

    # A checkpoint from an unmodulated model does not describe this one.
    plain = TransformerConfig.llama_like(
        d_model=32, vocab_size=64, n_layers=2, n_heads=2, hidden_size_multiple_of=8
    ).build()
    with pytest.raises(RuntimeError, match="film"):
        model.load_state_dict(plain.state_dict())


def test_film_config_roundtrip():
    config = _config(rank=4)
    serialized = json.loads(json.dumps(config.as_dict(json_safe=True, include_class_name=True)))
    restored = TransformerConfig.from_dict(serialized)
    assert restored.block.feed_forward.film == FiLMConfig(rank=4)


def test_film_rejected_by_hf_export():
    with pytest.raises(NotImplementedError, match="FiLM"):
        get_hf_config(_config().build(init_device="meta"))


@requires_npu
def test_film_supported_by_npu_graph():
    config = _config()
    block = dataclasses.replace(
        config.block,
        sequence_mixer=dataclasses.replace(
            config.block.sequence_mixer, backend=AttentionBackendName.npu_fusion
        ),
    )
    model = dataclasses.replace(config, block=block).build(init_device="meta")
    NPUBlockGraph(model)


@pytest.mark.parametrize("rank", [8, None])
def test_film_projects_dense_shift_equivalently(rank):
    torch.manual_seed(0)
    ff = FeedForward(
        d_model=16,
        hidden_size=24,
        bias=True,
        dtype=torch.bfloat16,
        film=FiLMConfig(rank=rank),
    )
    with torch.no_grad():
        ff.film.up_weight.normal_(std=0.2)
        ff.film.bias.normal_(std=0.2)
    x = torch.randn(2, 3, 16, dtype=torch.bfloat16)
    emb = torch.randn(2, 3, 16, dtype=torch.bfloat16)
    hidden = ff.hidden_activation(x)
    expected = ff.w2(ff.film.modulate(hidden, emb))
    projected = ff.film.project_modulated(hidden, emb, ff.w2.weight, ff.w2.bias)
    assert projected is not None
    torch.testing.assert_close(projected.float(), expected.float(), rtol=5e-2, atol=5e-2)
    projected.float().sum().backward()
    params = [ff.film.up_weight, ff.film.bias, ff.w2.weight, ff.w2.bias]
    if ff.film.down_weight is not None:
        params.append(ff.film.down_weight)
    for parameter in params:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
