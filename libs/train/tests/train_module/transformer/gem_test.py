import pytest
import torch
from torch import nn

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.layer_norm import LayerNormConfig
from lobotomy.modeling.nn.lm_head import LMHeadConfig
from lobotomy.train.train_module.transformer.gem import (
    GemConfig,
    GemHeadLoss,
    gem_alignment_loss,
)


def test_gem_alignment_loss_matches_reference_and_detaches_target():
    torch.manual_seed(0)
    hidden = torch.randn(2, 3, 5, requires_grad=True)
    logits = torch.randn(2, 3, 7, requires_grad=True)
    embedding = nn.Embedding(7, 5)

    actual = gem_alignment_loss(hidden, logits, embedding, top_k=3)

    with torch.no_grad():
        values, indices = logits.detach().topk(3, dim=-1)
        weights = values.softmax(dim=-1)
        target = (weights.unsqueeze(-1) * embedding(indices)).sum(dim=-2)
        expected = (hidden.detach() - target).square().mean(dim=-1)
    torch.testing.assert_close(actual, expected)

    actual.sum().backward()
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()
    assert logits.grad is None
    assert embedding.weight.grad is None


def test_gem_head_loss_chunking_matches_reference_and_gradients():
    torch.manual_seed(1)
    head = LMHeadConfig(bias=False, layer_norm=LayerNormConfig()).build(
        d_model=6, vocab_size=11, init_device="cpu"
    )
    embedding = nn.Embedding(11, 6)
    hidden = torch.randn(1, 5, 6, requires_grad=True)
    labels = torch.tensor([[1, 2, -100, 3, 4]])
    config = GemConfig(top_k=4, coef=0.7)

    def make_loss(chunk_tokens):
        loss = GemHeadLoss(
            lm_head=head,
            embedding=embedding,
            labels=labels,
            config=config,
            ignore_index=-100,
            denominator=4,
            z_loss_multiplier=1e-4,
            vocab_size=11,
        )
        loss._chunk_tokens = chunk_tokens
        return loss

    chunked = make_loss(2)
    output = chunked(hidden)
    full = make_loss(100)
    reference = full(hidden)

    torch.testing.assert_close(output.loss, reference.loss, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(output.ce_loss, reference.ce_loss, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(chunked.gem_loss, full.gem_loss, atol=1e-6, rtol=1e-5)
    assert output.z_loss is not None
    assert reference.z_loss is not None
    torch.testing.assert_close(output.z_loss, reference.z_loss, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        output.loss,
        output.ce_loss + output.z_loss + config.coef * chunked.gem_loss,
        atol=1e-6,
        rtol=1e-5,
    )

    valid = labels[0] != -100
    assert head.norm is not None
    with torch.no_grad():
        normalized = head.norm(hidden)
        logits = head.w_out(normalized)
        expected_gem = gem_alignment_loss(normalized, logits, embedding, top_k=4)[:, valid].mean()
    torch.testing.assert_close(chunked.gem_loss, expected_gem)

    output.loss.backward()
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()
    assert head.w_out.weight.grad is not None
    assert torch.isfinite(head.w_out.weight.grad).all()
    assert embedding.weight.grad is None


def test_gem_head_loss_all_ignored_returns_zero_with_grad():
    head = LMHeadConfig(bias=False).build(d_model=4, vocab_size=7, init_device="cpu")
    hidden = torch.randn(1, 3, 4, requires_grad=True)
    loss = GemHeadLoss(
        lm_head=head,
        embedding=nn.Embedding(7, 4),
        labels=torch.full((1, 3), -100),
        config=GemConfig(top_k=2, coef=1.0),
        ignore_index=-100,
        denominator=1,
        z_loss_multiplier=None,
        vocab_size=7,
    )
    output = loss(hidden)
    assert output.loss.item() == 0
    assert output.loss.requires_grad
    assert loss.gem_loss is not None
    assert loss.gem_loss.item() == 0
    output.loss.backward()
    assert hidden.grad is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 0},
        {"top_k": True},
        {"coef": -0.1},
        {"coef": float("nan")},
    ],
)
def test_gem_config_validation(kwargs):
    with pytest.raises(OLMoConfigurationError):
        GemConfig(**kwargs)
