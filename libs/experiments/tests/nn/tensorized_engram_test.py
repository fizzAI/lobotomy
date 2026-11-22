import io

import pytest
import torch
import torch.nn.functional as F

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.experiments.nn.engram import EngramConfig, EngramType
from lobotomy.experiments.nn.tensorized_engram import TensorizedEngramConfig
from lobotomy.modeling.nn.attention import AttentionBackendName, AttentionConfig
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.layer_norm import LayerNormConfig
from lobotomy.modeling.nn.lm_head import LMHeadConfig
from lobotomy.modeling.nn.transformer import TransformerBlockConfig, TransformerConfig
from lobotomy.runtime.dtypes import DType


@pytest.mark.parametrize("order", [2, 3, 5])
def test_latents_against_explicit_cp(order):
    torch.manual_seed(1)
    config = TensorizedEngramConfig(max_order=order, rank=3)
    memory = config.build(4, 7)
    with torch.no_grad():
        memory.absorption.uniform_(0.5, 1.5)
        memory.log_scales.uniform_(-0.5, 0.5)
    ids = torch.tensor([[1, 2, 3, 4]])
    actual = memory.token_latents(ids).view(1, 4, order - 1, 3)
    for t in range(4):
        for n in range(2, order + 1):
            b = torch.ones(3)
            for k in range(order - n):
                b = b * memory.absorption[k]
            for k in range(order - n, order):
                pos = t - (order - k - 1)
                token = ids[0, pos] if pos >= 0 else 0
                b = b * memory.factors[k].weight[token]
            expected = b * torch.rsqrt(b.square().mean() + config.eps)
            expected = expected * memory.log_scales[n - 2].exp()
            torch.testing.assert_close(actual[0, t, n - 2], expected)
    assert sum(p.numel() for p in memory.parameters()) == config.num_params(4, 7)


def test_gating_and_convolution_against_equations():
    memory = TensorizedEngramConfig(max_order=3, rank=4).build(6, 10)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    hidden = torch.randn(1, 7, 6)
    latent = memory.token_latents(ids)
    key, value = memory.key(latent), memory.value(latent)

    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

    score = (norm(hidden) * norm(key)).sum(-1, keepdim=True) / 6**0.5
    gated = torch.sigmoid(score.sign() * score.abs().clamp_min(1e-6).sqrt()) * value
    conv = F.conv1d(
        F.pad(norm(gated).transpose(1, 2), (6, 0)), memory.conv.weight, groups=6, dilation=3
    ).transpose(1, 2)
    torch.testing.assert_close(memory(ids, hidden), gated + F.silu(conv))


@pytest.mark.parametrize("dtype", [DType.float32, DType.bfloat16])
def test_causality_and_gradients(dtype):
    memory = TensorizedEngramConfig(rank=4, max_order=5, dtype=dtype).build(8, 12)
    ids = torch.randint(0, 12, (2, 15))
    hidden = torch.randn(2, 15, 8, dtype=dtype.as_pt(), requires_grad=True)
    output = memory(ids, hidden)
    changed = ids.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 12
    altered_hidden = hidden.detach().clone()
    altered_hidden[:, 8:] += 2
    torch.testing.assert_close(output[:, :8], memory(changed, altered_hidden)[:, :8])
    output.float().square().mean().backward()
    for parameter in memory.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()


@pytest.mark.parametrize("lengths", [(1, 2), (4, 13)])
def test_packed_documents_match_independent_sequences(lengths):
    memory = TensorizedEngramConfig(rank=4, max_order=5).build(8, 12)
    ids = torch.randint(0, 12, (1, sum(lengths)))
    hidden = torch.randn(1, sum(lengths), 8)
    docs = torch.tensor([[0] * lengths[0] + [1] * lengths[1]])
    expected = torch.cat(
        [
            memory(tokens, states)
            for tokens, states in zip(
                ids.split(lengths, dim=1), hidden.split(lengths, dim=1), strict=False
            )
        ],
        dim=1,
    )
    torch.testing.assert_close(memory(ids, hidden, docs), expected)


def tiny_config():
    return TransformerConfig(
        d_model=8,
        vocab_size=16,
        n_layers=2,
        block=TransformerBlockConfig(
            sequence_mixer=AttentionConfig(n_heads=2, backend=AttentionBackendName.torch),
            layer_norm=LayerNormConfig(),
            feed_forward=FeedForwardConfig(hidden_size=16),
        ),
        lm_head=LMHeadConfig(),
        engram=EngramConfig(type=EngramType.tensorized, layers=(0, 1), rank=4, max_order=3),
    )


def test_transformer_integration_meta_init_and_checkpoint():
    config = tiny_config()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    assert config.num_params == model.num_params
    assert config.num_active_params == config.num_params
    ids = torch.randint(0, 16, (1, 9))
    logits = model(ids)
    assert logits.shape == (1, 9, 16)
    logits.square().mean().backward()
    assert all(p.grad is not None for p in model.engrams.parameters())
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = config.build()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    torch.testing.assert_close(logits, restored(ids))
    model.init_weights(device=torch.device("cpu"))
    torch.testing.assert_close(logits, model(ids))
    # All-ones absorption and zero scales must survive meta materialization.
    for memory in model.engrams.values():
        torch.testing.assert_close(memory.absorption, torch.ones_like(memory.absorption))
        torch.testing.assert_close(memory.log_scales, torch.zeros_like(memory.log_scales))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_order": 1},
        {"rank": 0},
        {"kernel_size": 0},
        {"eps": 0},
        {"layers": ()},
        {"layers": (0, 0)},
        {"layers": (-1,)},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(OLMoConfigurationError):
        TensorizedEngramConfig(**kwargs)


def test_invalid_model_layers_and_parallel_modes():
    config = tiny_config()
    config.engram.layers = (2,)
    with pytest.raises(OLMoConfigurationError):
        config.build()
    model = tiny_config().build()
    for method in (model.apply_tp, model.apply_cp, model.apply_pp):
        with pytest.raises(NotImplementedError, match="Engram"):
            method(None)


def test_config_roundtrip_and_overrides():
    config = tiny_config()
    restored = TransformerConfig.from_dict(config.as_config_dict())
    assert restored.engram == config.engram
    changed = config.merge(["engram.rank=6", "engram.max_order=4"])
    model = changed.build()
    assert model.num_params == changed.num_params


def test_transformer_packed_document_routing():
    model = tiny_config().build()
    model.init_weights(device=torch.device("cpu"))
    recorded = []
    handles = [
        memory.register_forward_pre_hook(lambda module, args: recorded.append(args[2]))
        for memory in model.engrams.values()
    ]

    # Capture routing before attention; torch attention does not support varlen inputs.
    def stop_after_memory(module, args):
        raise RuntimeError("captured document routing")

    handles.append(model.blocks["0"].register_forward_pre_hook(stop_after_memory))
    with pytest.raises(RuntimeError, match="captured document routing"):
        model(
            torch.ones(2, 5, dtype=torch.long),
            doc_lens=torch.tensor([[2, 3], [1, 4]], dtype=torch.int32),
            max_doc_lens=[3, 4],
        )
    torch.testing.assert_close(recorded[0], torch.tensor([[0, 0, 1, 1, 1], [2, 3, 3, 3, 3]]))
    for handle in handles:
        handle.remove()


def test_rejects_attention_cache():
    model = tiny_config().build()
    model.blocks["0"].attention.kv_cache_manager = object()
    with pytest.raises(NotImplementedError, match="cached decoding"):
        model(torch.ones(1, 2, dtype=torch.long))


def test_memory_flops_are_included():
    config = tiny_config()
    model = config.build()
    config.engram = None
    baseline = config.build()
    expected = sum(
        6 * (memory.key.weight.numel() + memory.value.weight.numel() + memory.conv.weight.numel())
        for memory in model.engrams.values()
    )
    assert model.num_flops_per_token(10) == baseline.num_flops_per_token(10) + expected


def shared_config():
    from lobotomy.experiments.nn.engram import EngramConfig, EngramType

    config = tiny_config()
    config.engram = None
    config.engram = EngramConfig(
        type=EngramType.tensorized, layers=(0, 1), rank=4, share_factors=True
    )
    return config


def test_shared_factors_meta_checkpoint_accounting_and_reinitialization():
    config = shared_config()
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    assert model.engram_factors is not None
    assert not hasattr(model.engrams["0"], "factors")
    assert model.engrams["0"].key.weight is not model.engrams["1"].key.weight
    assert model.engrams["0"].log_scales is not model.engrams["1"].log_scales
    assert model.engrams["0"].conv.weight is not model.engrams["1"].conv.weight
    assert model.num_params == config.num_params
    assert config.num_active_params == config.num_params
    independent_config = tiny_config()
    assert independent_config.num_params - config.num_params == config.engram.factor_num_params(16)
    ids = torch.randint(0, 16, (2, 9))
    expected = model(ids)
    restored = config.build()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(expected, restored(ids))
    model.init_weights(device=torch.device("cpu"))
    torch.testing.assert_close(expected, model(ids))
    assert len([key for key in model.state_dict() if key.endswith("absorption")]) == 1
    assert len([key for key in model.state_dict() if ".factors." in key]) == 3
    legacy = tiny_config()
    legacy.engram.share_factors = True
    assert legacy.build().num_params == config.num_params


def test_shared_outputs_and_gradients_match_tied_independent_factors():
    from unittest.mock import patch

    shared = shared_config().build()
    shared.init_weights(device=torch.device("cpu"))
    independent = tiny_config().build()
    shared_state = shared.state_dict()
    independent_state = {}
    for name in independent.state_dict():
        if name.startswith("engrams.") and (".factors." in name or name.endswith(".absorption")):
            suffix = name.split(".", 2)[2]
            independent_state[name] = shared_state["engram_factors." + suffix]
        else:
            independent_state[name] = shared_state[name]
    independent.load_state_dict(independent_state)
    ids = torch.randint(0, 16, (2, 9))
    with patch.object(
        shared.engram_factors,
        "normalized_token_latents",
        wraps=shared.engram_factors.normalized_token_latents,
    ) as extract:
        actual = shared(ids)
        assert extract.call_count == 1
    expected = independent(ids)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for name, parameter in shared.engram_factors.named_parameters():
        expected_gradient = sum(
            dict(memory.named_parameters())[name].grad for memory in independent.engrams.values()
        )
        torch.testing.assert_close(parameter.grad, expected_gradient)
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    for layer, reader in shared.engrams.items():
        for name, parameter in reader.named_parameters():
            torch.testing.assert_close(
                parameter.grad, dict(independent.engrams[layer].named_parameters())[name].grad
            )


def test_shared_bank_document_isolation_and_per_reader_scales():
    model = shared_config().build()
    bank = model.engram_factors
    ids = torch.randint(0, 16, (1, 9))
    docs = torch.tensor([[0] * 2 + [1] * 7])
    latents = bank.normalized_token_latents(ids, docs)
    separate = torch.cat(
        [bank.normalized_token_latents(ids[:, :2]), bank.normalized_token_latents(ids[:, 2:])],
        dim=1,
    )
    torch.testing.assert_close(latents, separate)
    states = torch.randn(1, 9, 8)
    with torch.no_grad():
        model.engrams["1"].log_scales.fill_(0.7)
    for memory in model.engrams.values():
        actual = memory(ids, states, docs, normalized_latents=latents)
        independent = torch.cat(
            [
                memory(ids[:, :2], states[:, :2], normalized_latents=latents[:, :2]),
                memory(ids[:, 2:], states[:, 2:], normalized_latents=latents[:, 2:]),
            ],
            dim=1,
        )
        torch.testing.assert_close(actual, independent)
    assert not torch.equal(
        model.engrams["0"].scale_token_latents(latents),
        model.engrams["1"].scale_token_latents(latents),
    )
