from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.experiments.nn.engram import (
    Engram,
    EngramConfig,
    EngramType,
    build_engram_token_id_map,
)
from lobotomy.experiments.nn.tensorized_engram import TensorizedEngram
from lobotomy.experiments.testing import tiny_engram_config as tiny_config
from lobotomy.modeling.nn.transformer import TransformerConfig, TransformerType
from lobotomy.runtime.dtypes import DType


def small_memory_config(**kwargs):
    defaults = {"num_heads": 2, "embedding_dim": 8, "table_size": 11}
    defaults.update(kwargs)
    return EngramConfig(**defaults)


def model_config(memory_config):
    config = tiny_config()
    config.engram = memory_config
    return config


@pytest.mark.parametrize("kind", ["hashed", "tensorized", "shared_tensorized", "shared_hashed"])
def test_compiled_engram_transformer_matches_eager(kind, monkeypatch):
    import copy

    config = model_config(
        small_memory_config(
            type="hashed" if kind in ("hashed", "shared_hashed") else "tensorized",
            layers=(0, 1),
            rank=4,
            share_factors=kind.startswith("shared_"),
        )
    )
    eager = config.build()
    compiled = copy.deepcopy(eager)
    original_compile = torch.compile
    targets = []

    def compile_for_test(target, **kwargs):
        targets.append(target)
        return original_compile(target, backend="aot_eager", **kwargs)

    monkeypatch.setattr(torch, "compile", compile_for_test)
    compiled.apply_compile()
    assert all(
        any(getattr(target, "__self__", None) is memory for target in targets)
        for memory in compiled.engrams.values()
    )
    if compiled.engram_factors is not None:
        assert any(
            getattr(target, "__self__", None) is compiled.engram_factors for target in targets
        )
    assert eager.state_dict().keys() == compiled.state_dict().keys()
    for shape in [(1, 5), (2, 7)]:
        ids = torch.randint(0, 16, shape)
        eager.zero_grad(set_to_none=True)
        compiled.zero_grad(set_to_none=True)
        expected = eager(ids)
        actual = compiled(ids)
        torch.testing.assert_close(actual, expected)
        expected.square().mean().backward()
        actual.square().mean().backward()
        for name, parameter in eager.named_parameters():
            torch.testing.assert_close(dict(compiled.named_parameters())[name].grad, parameter.grad)


def test_original_engram_is_default_when_enabled():
    config = model_config(small_memory_config())
    restored = TransformerConfig.from_dict(config.as_config_dict())
    assert restored.engram == config.engram
    assert EngramConfig().type == EngramType.hashed
    model = restored.build()
    assert isinstance(model.engrams["0"], Engram)
    assert model.engrams["0"].conv.kernel_size == (4,)
    assert not model.engrams["0"].signed_sqrt_gate
    assert not model.engrams["0"].conv.weight.count_nonzero()
    # A serialized Engram configuration without a "type" resolves to hashed, not TN-gram.
    # Modeling treats the field as an opaque sub-config, so the class path has to be there.
    dictionary = config.as_config_dict()
    dictionary["engram"] = {
        "_CLASS_": "lobotomy.experiments.nn.engram.EngramConfig",
        "table_size": 11,
        "num_heads": 2,
        "embedding_dim": 8,
    }
    deserialized = TransformerConfig.from_dict(dictionary)
    assert deserialized.engram.type == EngramType.hashed
    assert isinstance(deserialized.build().engrams["0"], Engram)


def test_hashes_match_authors_numpy_algorithm():
    config = small_memory_config(layers=(0, 2), max_order=4, hash_seed=19, table_size=(11, 17, 23))
    # Distinct primes across all orders/heads/layers, as in the author demo.
    sizes = config.table_sizes_for_layer(0) + config.table_sizes_for_layer(2)
    assert len(set(sizes)) == len(sizes)
    assert all(all(size % d for d in range(2, int(size**0.5) + 1)) for size in sizes)
    tokens = np.array([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]], dtype=np.int64)
    for layer in config.layers:
        memory = config.build(8, 16, layer_idx=layer)
        rng = np.random.default_rng(config.hash_seed + 10007 * layer)
        bound = ((2**63 - 1) // 16) // 2
        multipliers = rng.integers(0, bound, size=4, dtype=np.int64) * 2 + 1
        expected = []
        for order in range(2, 5):
            mixed = tokens * multipliers[0]
            for offset in range(1, order):
                shifted = np.pad(tokens, ((0, 0), (offset, 0)), constant_values=0)[:, :5]
                mixed = np.bitwise_xor(mixed, shifted * multipliers[offset])
            for size in config.table_sizes_for_layer(layer)[(order - 2) * 2 : (order - 1) * 2]:
                expected.append(mixed % size)
        torch.testing.assert_close(
            memory.hash_indices(torch.from_numpy(tokens)),
            torch.from_numpy(np.stack(expected, axis=-1)),
        )
    assert not torch.equal(
        config.build(8, 16, layer_idx=0).hash_indices(torch.from_numpy(tokens)),
        config.build(8, 16, layer_idx=2).hash_indices(torch.from_numpy(tokens)),
    )


class FakeTokenizer:
    texts = ["Apple", " apple", "ÁPPLE", "ＡＰＰＬＥ", "\t\n", " ", "", "�", "�", "<special>"]

    def __len__(self):
        return len(self.texts)

    def decode(self, ids, skip_special_tokens=False):
        assert not skip_special_tokens
        return self.texts[ids[0]]

    def convert_ids_to_tokens(self, token_id):
        return {7: "<byte-a>", 8: "<byte-b>"}[token_id]


def test_tokenizer_compression_and_special_byte_fallback():
    mapping = build_engram_token_id_map(FakeTokenizer())
    assert mapping == [0, 0, 0, 0, 1, 1, 2, 3, 4, 5]
    memory = small_memory_config(token_id_map=mapping, padding_token_id=4).build(8, 10)
    torch.testing.assert_close(
        memory.hash_indices(torch.tensor([[0, 1, 2, 3]])),
        memory.hash_indices(torch.tensor([[3, 2, 1, 0]])),
    )
    # Padding must be canonicalized too.
    compressed = small_memory_config(padding_token_id=1).build(8, 6)
    compressed.hash_multipliers.copy_(memory.hash_multipliers)
    torch.testing.assert_close(
        memory.hash_indices(torch.tensor([[0, 9]])), compressed.hash_indices(torch.tensor([[0, 5]]))
    )


@pytest.mark.parametrize("signed_sqrt", [False, True])
def test_original_paper_gate_and_causal_conv(signed_sqrt):
    memory = small_memory_config(signed_sqrt_gate=signed_sqrt).build(8, 16)
    with torch.no_grad():
        memory.conv.weight.normal_(std=0.2)
        memory.query_norm.weight.uniform_(0.5, 1.5)
        memory.key_norm.weight.uniform_(0.5, 1.5)
        memory.value_norm.weight.uniform_(0.5, 1.5)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    hidden = torch.randn(1, 10, 8)
    indices = memory.hash_indices(ids)
    retrieved = torch.cat([table(indices[..., i]) for i, table in enumerate(memory.tables)], -1)
    query = memory.query_norm(hidden)
    key = memory.key_norm(memory.key(retrieved))
    score = (query * key).sum(-1, keepdim=True) / 8**0.5
    if signed_sqrt:
        score = score.sign() * score.abs().clamp_min(1e-6).sqrt()
    gated = score.sigmoid() * memory.value(retrieved)
    conv = F.conv1d(
        F.pad(memory.value_norm(gated).transpose(1, 2), (9, 0)),
        memory.conv.weight,
        groups=8,
        dilation=3,
    ).transpose(1, 2)
    torch.testing.assert_close(memory(ids, hidden), gated + F.silu(conv))


@pytest.mark.parametrize("dtype", [DType.float32, DType.bfloat16])
def test_causal_document_isolation_and_gradients(dtype):
    memory = small_memory_config(dtype=dtype, max_order=5, table_size=101).build(8, 16)
    with torch.no_grad():
        memory.conv.weight.fill_(0.1)
    ids = torch.randint(0, 16, (2, 17))
    states = torch.randn(2, 17, 8, dtype=dtype.as_pt(), requires_grad=True)
    docs = torch.tensor([[0] * 3 + [1] * 14, [2] * 3 + [3] * 14])
    output = memory(ids, states, docs)
    independent = torch.cat(
        [
            memory(x, h)
            for x, h in zip(ids.split([3, 14], 1), states.split([3, 14], 1), strict=False)
        ],
        1,
    )
    torch.testing.assert_close(output, independent)
    changed = ids.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 16
    changed_states = states.detach().clone()
    changed_states[:, 8:] += 1
    torch.testing.assert_close(output[:, :8], memory(changed, changed_states, docs)[:, :8])
    output.float().square().mean().backward()
    for parameter in memory.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    # Only retrieved embedding rows receive gradients.
    for table in memory.tables:
        assert (table.weight.grad.abs().sum(-1) == 0).any()
    assert states.grad is not None
    assert states.grad.abs().sum() > 0


@pytest.mark.parametrize("implementation", [EngramType.hashed, EngramType.tensorized])
def test_model_meta_initialization_loss_and_checkpoint(implementation):
    config = model_config(small_memory_config(type=implementation, layers=(0, 1), rank=4))
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    assert model.num_params == config.num_params
    actual = sum(p.numel() for p in model.engrams.parameters())
    assert actual == sum(config.engram.num_params(8, 16, layer_idx=layer) for layer in (0, 1))
    if implementation == EngramType.hashed:
        assert config.num_active_params < config.num_params
    ids = torch.randint(0, 16, (2, 10))
    expected = model(ids)
    result = model(ids, labels=ids)
    result.loss.backward()
    for memory in model.engrams.values():
        assert memory.key.weight.grad is not None
    restored = config.build()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(expected, restored(ids))
    model.init_weights(device=torch.device("cpu"))
    torch.testing.assert_close(expected, model(ids))
    changed = config.merge(["engram.table_size=31"])
    if implementation == EngramType.hashed:
        assert changed.num_params > config.num_params
        assert changed.num_active_params == config.num_active_params
        assert changed.build().num_flops_per_token(10) == model.num_flops_per_token(10)


def test_tensorized_current_checkpoint_roundtrip():
    old_config = tiny_config()
    new_config = model_config(
        small_memory_config(type=EngramType.tensorized, layers=(0, 1), rank=4)
    )
    old = old_config.build()
    old.init_weights(device=torch.device("cpu"))
    assert isinstance(new_config.build().engrams["0"], TensorizedEngram)
    assert new_config.num_params == old_config.num_params
    new = new_config.build()
    new.load_state_dict(old.state_dict())
    ids = torch.randint(0, 16, (1, 7))
    torch.testing.assert_close(old(ids), new(ids))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"type": "oops"},
        {"num_heads": 0},
        {"embedding_dim": 7},
        {"table_size": 1},
        {"table_size": (11,)},
        {"hash_seed": -1},
        {"layers": ()},
        {"layers": (0, 0)},
        {"kernel_size": 0},
        {"max_order": 1},
        {"type": EngramType.tensorized, "token_id_map": [0]},
    ],
)
def test_invalid_engram_configuration(kwargs):
    defaults = {"num_heads": 2, "embedding_dim": 8, "table_size": 11}
    defaults.update(kwargs)
    with pytest.raises(OLMoConfigurationError):
        EngramConfig(**defaults)


def test_invalid_model_configuration_and_unsupported_execution():
    config = model_config(small_memory_config())
    with pytest.raises(OLMoConfigurationError, match="normalized"):
        replace(config, name=TransformerType.normalized)
    for memory_config in (
        small_memory_config(token_id_map=[0]),
        small_memory_config(layers=(3,)),
        small_memory_config(padding_token_id=16),
    ):
        with pytest.raises(OLMoConfigurationError):
            model_config(memory_config).build()
    model = config.build()
    for method in (model.apply_tp, model.apply_cp, model.apply_pp):
        with pytest.raises(NotImplementedError, match="Engram"):
            method(None)
    model.blocks["0"].attention.kv_cache_manager = object()
    with pytest.raises(NotImplementedError, match="cached decoding"):
        model(torch.ones(1, 2, dtype=torch.long))


@pytest.mark.parametrize("variant", ["hashed", "tensorized"])
def test_engram_type_survives_config_merge(variant):
    config = model_config(small_memory_config(type=variant, rank=4))
    merged = config.merge(["engram.rank=6"])
    assert merged.engram.type == variant
    assert merged.engram.rank == 6
    cls = Engram if variant == "hashed" else TensorizedEngram
    assert isinstance(merged.build().engrams["0"], cls)


def test_shared_hashed_tables_checkpoint_accounting_and_gradients():
    import copy
    from unittest.mock import patch

    config = model_config(small_memory_config(layers=(0, 1), share_factors=True))
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    bank = model.engram_factors
    assert bank is not None
    assert not hasattr(model.engrams["0"], "tables")
    assert model.engrams["0"].key.weight is not model.engrams["1"].key.weight
    assert model.num_params == config.num_params
    memory = config.engram
    assert memory is not None
    assert memory.table_sizes_for_layer(0) == memory.table_sizes_for_layer(1)
    expected_active = copy.deepcopy(config)
    expected_active.engram = None
    reader_active = memory.num_active_params(8, 16) - 2 * memory.embedding_dim
    assert (
        config.num_active_params
        == expected_active.num_active_params + 2 * reader_active + 2 * memory.embedding_dim
    )
    reference = copy.deepcopy(model)
    reference.engram_factors = None
    # The extras compute shared latents from the bank when it is present; with the bank
    # replaced by per-layer readers each reader has to retrieve from its own tables.
    reference._extras.factors = None
    for layer in ("0", "1"):
        reader = Engram(8, 16, memory, layer_idx=int(layer))
        reader.load_state_dict({**bank.state_dict(), **model.engrams[layer].state_dict()})
        reference.engrams[layer] = reader
    ids = torch.randint(0, 16, (2, 9))
    with patch.object(
        bank, "normalized_token_latents", wraps=bank.normalized_token_latents
    ) as lookup:
        actual = model(ids)
        assert lookup.call_count == 1
    expected = reference(ids)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for i, table in enumerate(bank.tables):
        torch.testing.assert_close(
            table.weight.grad,
            sum(reader.tables[i].weight.grad for reader in reference.engrams.values()),
        )
    restored = config.build()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(ids), actual)
    for name, parameter in model.engrams.named_parameters():
        torch.testing.assert_close(
            parameter.grad, dict(reference.engrams.named_parameters())[name].grad
        )
    model.init_weights(device=torch.device("cpu"))
    torch.testing.assert_close(model(ids), actual)


def test_shared_hashed_packed_documents_and_causality():
    config = small_memory_config(layers=(0, 1), share_factors=True, max_order=5)
    from lobotomy.experiments.nn.engram import EngramTables

    bank = EngramTables(16, config)
    reader = Engram(8, 16, config, with_tables=False)
    ids = torch.randint(0, 16, (1, 9))
    h = torch.randn(1, 9, 8)
    docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1]])
    actual = reader(ids, h, docs, normalized_latents=bank.normalized_token_latents(ids, docs))
    expected = torch.cat(
        [
            reader(tokens, hidden, normalized_latents=bank.normalized_token_latents(tokens))
            for tokens, hidden in zip(ids.split((4, 5), 1), h.split((4, 5), 1), strict=False)
        ],
        1,
    )
    torch.testing.assert_close(actual, expected)
    changed = ids.clone()
    changed[:, 6:] = (changed[:, 6:] + 1) % 16
    altered = reader(
        changed, h, docs, normalized_latents=bank.normalized_token_latents(changed, docs)
    )
    torch.testing.assert_close(actual[:, :6], altered[:, :6])
