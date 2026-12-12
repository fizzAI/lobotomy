"""Ascend fused attention and its portable paths."""

from types import SimpleNamespace

import pytest
import torch

from lobotomy.modeling.nn.attention import Attention, AttentionBackendName
from lobotomy.modeling.nn.attention import backend as backend_mod
from lobotomy.modeling.nn.attention.backend import (
    NPUFusionAttentionBackend,
    NPUPackedDocuments,
    TorchAttentionBackend,
    _overlap_window_blocks,
    _window_block_mask,
    causal_attention_mask,
)
from lobotomy.modeling.nn.attention.kv_cache import KVCacheManager
from lobotomy.modeling.nn.buffer_cache import BufferCache
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.accelerator import resolve

# A string, so this module still imports on a machine where Torch cannot name the device.
NPU = "npu"


def test_causal_attention_mask_excludes_the_future():
    """The Ascend convention is the inverse of the one PyTorch uses."""
    mask = causal_attention_mask(4, 4, torch.device("cpu"))

    assert mask.tolist() == [
        [False, True, True, True],
        [False, False, True, True],
        [False, False, False, True],
        [False, False, False, False],
    ]


def test_causal_attention_mask_applies_the_window():
    mask = causal_attention_mask(5, 5, torch.device("cpu"), (2, 0))

    # Each row keeps the query itself and the two keys before it.
    assert mask.tolist() == [
        [False, True, True, True, True],
        [False, False, True, True, True],
        [False, False, False, True, True],
        [True, False, False, False, True],
        [True, True, False, False, False],
    ]


def test_window_blocks_keep_the_same_keys_and_accumulate_overlap_gradients():
    # Give each sequence distinct positive token IDs, so padding cannot look like a key.
    tokens = torch.arange(1.0, 769).reshape(2, 384, 1, 1).requires_grad_()
    blocks = _overlap_window_blocks(tokens)
    excluded = _window_block_mask(2, 3, tokens.device).squeeze(1)
    for batch in range(2):
        for block in range(3):
            group = batch * 3 + block
            # Check both sides of each block boundary and a query inside the block.
            for offset in (0, 63, 127):
                position = block * 128 + offset
                expected = tokens[batch, max(0, position - 127) : position + 1, 0, 0]
                torch.testing.assert_close(blocks[group, ~excluded[group, offset], 0, 0], expected)
    blocks.sum().backward()
    assert tokens.grad is not None
    torch.testing.assert_close(tokens.grad[:, :256], torch.full_like(tokens[:, :256], 2))
    torch.testing.assert_close(tokens.grad[:, 256:], torch.ones_like(tokens[:, 256:]))


def test_fused_backends_share_masks_with_an_initially_empty_cache(monkeypatch):
    monkeypatch.setattr(
        NPUFusionAttentionBackend, "assert_supported", classmethod(lambda cls: None)
    )
    cache = BufferCache()
    kwargs = {"head_dim": 16, "n_heads": 4, "window_size": (2, 0), "cache": cache}
    first = AttentionBackendName.npu_fusion.build(**kwargs)
    second = AttentionBackendName.npu_fusion.build(**kwargs)
    device = torch.device("cpu")

    mask = first._mask(8, 8, device)
    assert second._mask(8, 8, device) is mask
    assert second._mask(7, 7, device) is not mask


def test_fused_backend_does_not_allocate_a_mask_at_warmup(monkeypatch):
    monkeypatch.setattr(
        NPUFusionAttentionBackend, "assert_supported", classmethod(lambda cls: None)
    )
    cache = BufferCache()
    fused = NPUFusionAttentionBackend(head_dim=16, n_heads=4, cache=cache)
    fused.warmup_cache(65_536, torch.device("meta"))
    assert not cache


@pytest.mark.parametrize(
    "requested", [None, AttentionBackendName.npu_fusion, AttentionBackendName.flash_4]
)
def test_missing_npu_fusion_operator_falls_back_to_torch(monkeypatch, requested):
    npu = SimpleNamespace(supports_fused_attention=True, is_available=lambda: True)
    monkeypatch.setattr(backend_mod, "resolve", lambda *args: npu)
    monkeypatch.setattr(backend_mod, "_torch_npu", SimpleNamespace)
    if requested == AttentionBackendName.flash_4:

        def unavailable(cls, **kwargs):
            raise RuntimeError("Flash attention is unavailable")

        monkeypatch.setattr(
            requested.get_class(), "assert_device_supported", classmethod(unavailable)
        )

    with pytest.warns(UserWarning, match="Defaulting to torch"):
        attention = Attention(d_model=64, n_heads=4, head_dim=16, backend=requested)
    assert isinstance(attention.backend, TorchAttentionBackend)
    assert attention(torch.randn(2, 16, 64)).shape == (2, 16, 64)


def _backends(head_dim=16, n_heads=4, n_kv_heads=2, window_size=(-1, -1)):
    kwargs = {
        "head_dim": head_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "window_size": window_size,
        "cache": BufferCache(),
    }
    return TorchAttentionBackend(**kwargs), NPUFusionAttentionBackend(**kwargs)


def _assert_matches_portable(dtype, n_heads=4, n_kv_heads=2, window_size=(-1, -1), batch=2, seq=32):
    torch.manual_seed(0)
    head_dim = 16
    portable, fused = _backends(head_dim, n_heads, n_kv_heads, window_size)
    qkv = tuple(
        torch.randn(batch, seq, heads, head_dim, dtype=dtype, device=NPU)
        for heads in (n_heads, n_kv_heads, n_kv_heads)
    )

    with torch.no_grad():
        expected = portable(qkv)
        actual = fused(qkv)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.fixture
def fused_layouts(monkeypatch):
    torch_npu = backend_mod._torch_npu()
    fused = torch_npu.npu_fusion_attention
    layouts = []

    def record(q, k, v, heads, layout, **kwargs):
        layouts.append((layout, kwargs["sparse_mode"]))
        return fused(q, k, v, heads, layout, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_fusion_attention", record)
    return layouts


@requires_npu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_backend_matches_the_portable_one(dtype, fused_layouts):
    _assert_matches_portable(dtype)
    assert fused_layouts == [("BNSD", 0)]


@requires_npu
@pytest.mark.parametrize(("n_heads", "n_kv_heads"), [(4, 4), (4, 2), (8, 1)])
def test_fused_backend_handles_grouped_heads(n_heads, n_kv_heads):
    _assert_matches_portable(torch.bfloat16, n_heads=n_heads, n_kv_heads=n_kv_heads, seq=64)


@requires_npu
@pytest.mark.parametrize("window_size", [(7, 0), (0, 0), (3, 2)])
def test_fused_backend_handles_a_sliding_window(window_size):
    _assert_matches_portable(torch.bfloat16, window_size=window_size)


@requires_npu
@pytest.mark.parametrize("window_size", [(-1, -1), (128, 0), (127, 0)])
@pytest.mark.parametrize(
    ("seq", "head_dim", "n_heads", "layout"), [(512, 32, 4, "BNSD"), (2048, 128, 16, "BSND")]
)
def test_fixed_length_attention_matches_the_portable_one(
    window_size, seq, head_dim, n_heads, layout, fused_layouts
):
    torch.manual_seed(0)
    n_kv_heads, batch = 2, 2
    portable, fused = _backends(head_dim, n_heads, n_kv_heads, window_size=window_size)
    qkv = tuple(
        torch.randn(batch, seq, heads, head_dim, dtype=torch.bfloat16, device=NPU)
        for heads in (n_heads, n_kv_heads, n_kv_heads)
    )
    grad = torch.randn(batch, seq, n_heads, head_dim, dtype=torch.bfloat16, device=NPU)

    def run(backend):
        inputs = tuple(t.detach().requires_grad_() for t in qkv)
        output = backend(inputs)
        return output, torch.autograd.grad(output, inputs, grad)

    torch.testing.assert_close(run(fused), run(portable), rtol=2e-2, atol=2e-2)
    blocked_window = (
        layout == "BSND"
        and window_size == (127, 0)
        and resolve().device_name(qkv[0].device) in ("Ascend910B3", "Ascend910_9382")
    )
    sparse_mode = 4 if (layout == "BSND" or window_size[0] >= 0) and not blocked_window else 0
    assert fused_layouts == [(layout, sparse_mode)]


@requires_npu
@pytest.mark.parametrize("window_size", [(-1, -1), (127, 0)])
def test_compiled_fixed_length_attention_matches_eager(window_size):
    torch.manual_seed(42)
    resolve(NPU).configure_compile()
    _, fused = _backends(128, 16, 2, window_size)
    qkv = tuple(
        torch.randn(2, 2048, heads, 128, device=NPU, dtype=torch.bfloat16, requires_grad=True)
        for heads in (16, 2, 2)
    )
    grad = torch.randn_like(qkv[0])

    def run(backend):
        output = backend(qkv)
        return output, torch.autograd.grad(output, qkv, grad)

    compiled = torch.compile(fused, fullgraph=True)
    actual = run(compiled)
    expected = run(fused)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_npu
@pytest.mark.parametrize("window_size", [(-1, -1), (127, 0)])
@pytest.mark.parametrize("compiled", [False, True])
def test_fixed_length_sink_training(window_size, compiled, monkeypatch):
    """Compare Q, K, V and learned bias gradients to an explicit extra softmax column."""
    if not backend_mod._has_fused_sink():
        pytest.skip("torch-npu lacks the sink argument")
    resolve(NPU).configure_compile()
    torch.manual_seed(63)
    portable, fused = _backends(128, 16, 2, window_size)
    qkv = tuple(
        torch.randn(1, 2048, heads, 128, device=NPU, dtype=torch.bfloat16, requires_grad=True)
        for heads in (16, 2, 2)
    )
    sink = torch.linspace(-3, 8, 16, device=NPU, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(qkv[0])

    def run(backend):
        output = backend(qkv, sink_bias=sink)
        return (output, *torch.autograd.grad(output, (*qkv, sink), grad))

    expected = run(portable)

    def unexpected_fallback(*args, **kwargs):
        raise AssertionError("did not use native sink attention")

    monkeypatch.setattr(TorchAttentionBackend, "forward", unexpected_fallback)
    actual = run(torch.compile(fused, fullgraph=True) if compiled else fused)
    for got, ref in zip(actual, expected, strict=True):
        error = (got.float() - ref.float()).norm() / ref.float().norm()
        assert error.item() < 0.025


def _packed_reference(q, k, v, lengths):
    """Causal attention inside each document, and nothing across documents."""
    repeats = q.shape[1] // k.shape[1]
    pieces = []
    start = 0
    for length in lengths:
        rows = slice(start, start + length)
        query = q[rows].transpose(0, 1).unsqueeze(0)
        key = k[rows].transpose(0, 1).unsqueeze(0).repeat_interleave(repeats, 1)
        value = v[rows].transpose(0, 1).unsqueeze(0).repeat_interleave(repeats, 1)
        attended = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, is_causal=True
        )
        pieces.append(attended.squeeze(0).transpose(0, 1))
        start += length
    return torch.cat(pieces, 0)


@requires_npu
@pytest.mark.parametrize("prepare_endpoints", [False, True])
def test_fused_backend_packs_documents_and_backpropagates(prepare_endpoints):
    torch.manual_seed(0)
    lengths = [5, 9, 3, 12]
    total, n_heads, n_kv_heads, head_dim = sum(lengths), 4, 2, 16
    tensors = [
        torch.randn(total, heads, head_dim, dtype=torch.bfloat16, device=NPU)
        for heads in (n_heads, n_kv_heads, n_kv_heads)
    ]
    # The cumulative lengths carry a leading zero, as the batch helper produces them.
    cu_doc_lens = torch.tensor(
        [0, *[sum(lengths[: i + 1]) for i in range(len(lengths))]],
        dtype=torch.int32,
        device=NPU,
    )
    fused = NPUFusionAttentionBackend(
        head_dim=head_dim, n_heads=n_heads, n_kv_heads=n_kv_heads, cache=BufferCache()
    )

    q, k, v = (tensor.clone().requires_grad_() for tensor in tensors)
    packed_documents = NPUPackedDocuments(cu_doc_lens.tolist()[1:]) if prepare_endpoints else None
    output = fused((q, k, v), cu_doc_lens=cu_doc_lens, packed_documents=packed_documents)
    output.float().square().mean().backward()

    reference_q, reference_k, reference_v = (tensor.clone().requires_grad_() for tensor in tensors)
    reference = _packed_reference(reference_q, reference_k, reference_v, lengths)
    reference.float().square().mean().backward()

    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    for actual, expected in (
        (q.grad, reference_q.grad),
        (k.grad, reference_k.grad),
        (v.grad, reference_v.grad),
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def _assert_packed_sink_attention(device, prepare_endpoints):
    torch.manual_seed(0)
    portable, fused = _backends(window_size=(2, 0))
    # Include a document that crosses the original batch rows after flattening.
    lengths = [2, 5, 4, 1]
    qkv = tuple(torch.randn(2, 6, heads, 16, device=device) for heads in (4, 2, 2))
    sink = torch.randn(4, device=device)
    grad = torch.randn_like(qkv[0])
    ends = [2, 7, 11, 12]
    boundaries = torch.tensor([0, *ends], device=device)
    packed_documents = NPUPackedDocuments(ends) if prepare_endpoints else None

    inputs = tuple(t.detach().requires_grad_() for t in qkv)
    sink_actual = sink.detach().requires_grad_()
    actual = fused(
        inputs, cu_doc_lens=boundaries, packed_documents=packed_documents, sink_bias=sink_actual
    )
    actual_grads = torch.autograd.grad(actual, (*inputs, sink_actual), grad)

    reference_inputs = tuple(t.detach().requires_grad_() for t in qkv)
    sink_reference = sink.detach().requires_grad_()
    doc_outputs = []
    start = 0
    for length in lengths:
        doc_qkv = tuple(t.flatten(0, 1)[None, start : start + length] for t in reference_inputs)
        doc_outputs.append(portable(doc_qkv, sink_bias=sink_reference))
        start += length
    expected = torch.cat(doc_outputs, dim=1).reshape_as(actual)
    expected_grads = torch.autograd.grad(expected, (*reference_inputs, sink_reference), grad)

    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_packed_sink_attention_uses_document_boundaries(monkeypatch):
    monkeypatch.setattr(
        NPUFusionAttentionBackend, "assert_supported", classmethod(lambda cls: None)
    )
    _assert_packed_sink_attention("cpu", prepare_endpoints=False)


@requires_npu
def test_packed_sink_attention_backpropagates_on_npu():
    _assert_packed_sink_attention(NPU, prepare_endpoints=True)


@requires_npu
def test_transformer_shares_packed_inputs_across_layers(monkeypatch):
    config = TransformerConfig.llama_like(
        d_model=64,
        vocab_size=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        hidden_size_multiple_of=32,
        attn_backend=AttentionBackendName.npu_fusion,
    )
    model = config.build().to(NPU)
    model.init_weights()
    input_ids = torch.arange(16, device=NPU).view(2, 8)
    doc_lens = torch.tensor([[3, 5, 0], [4, 2, 2]], dtype=torch.int32)
    seen = []

    def record(_, args, kwargs):
        seen.append((kwargs["packed_documents"], kwargs["packed_rope"]))

    hooks = [
        block.attention.register_forward_pre_hook(record, with_kwargs=True)
        for block in model.blocks.values()
    ]
    kwargs = {"doc_lens": doc_lens, "max_doc_lens": [5, 4], "return_logits": True}
    actual = model(input_ids, **kwargs)
    actual.float().square().mean().backward()
    grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    assert len(seen) == 2
    assert seen[0][0] is seen[1][0]
    assert seen[0][1] is seen[1][1]
    assert seen[0][0].ends == [3, 8, 12, 14, 16]

    for hook in hooks:
        hook.remove()
    model.zero_grad()
    monkeypatch.setattr(model, "_prepare_packed_attention", lambda *args: {})
    expected = model(input_ids, **kwargs)
    expected.float().square().mean().backward()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected_grads = [p.grad for p in model.parameters() if p.grad is not None]
    for actual_grad, expected_grad in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)


@requires_npu
def test_fused_backend_hands_the_cached_and_sink_paths_to_the_portable_one():
    """Decoding and unsupported sink shapes still use the portable implementation."""
    torch.manual_seed(0)
    portable, fused = _backends()
    qkv = tuple(
        torch.randn(2, 8, heads, 16, dtype=torch.bfloat16, device=NPU) for heads in (4, 2, 2)
    )
    sink = torch.zeros(4, device=NPU)

    def cache():
        return KVCacheManager(batch_size=2, max_seq_len=32, num_kv_heads=2, head_dim=16, device=NPU)

    with torch.no_grad():
        torch.testing.assert_close(
            fused(qkv, kv_cache_manager=cache()),
            portable(qkv, kv_cache_manager=cache()),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            fused(qkv, sink_bias=sink), portable(qkv, sink_bias=sink), rtol=0, atol=0
        )


@requires_npu
@pytest.mark.parametrize("use_attention_sink", [False, True])
def test_attention_prefers_the_fused_backend_and_matches_the_portable_one(
    use_attention_sink, fused_layouts
):
    assert AttentionBackendName.preferred() is AttentionBackendName.npu_fusion

    kwargs = {
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16,
        "use_attention_sink": use_attention_sink,
    }
    fused = Attention(**kwargs).to(NPU)
    assert isinstance(fused.backend, NPUFusionAttentionBackend)
    portable = Attention(**kwargs, backend=AttentionBackendName.torch).to(NPU)
    portable.load_state_dict(fused.state_dict())

    tokens = torch.randn(2, 16, 64, device=NPU)
    with torch.no_grad():
        torch.testing.assert_close(fused(tokens), portable(tokens), rtol=0, atol=0)
    assert fused_layouts == ([] if use_attention_sink else [("BNSD", 0)])


@requires_npu
def test_a_backend_that_cannot_run_falls_back_to_the_one_the_device_prefers():
    """A backend chosen for a GPU must reach the kernel of the device it actually runs on.

    The fallback is not the portable backend unconditionally: on an NPU the portable one
    cannot attend within a packed batch of documents, so it is not a usable replacement.
    """
    with pytest.warns(UserWarning, match="Defaulting to npu_fusion"):
        attention = Attention(
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            backend=AttentionBackendName.flash_4,
        )

    assert isinstance(attention.backend, NPUFusionAttentionBackend)


@requires_npu
def test_flex_attention_falls_back_even_when_npu_model_compilation_is_supported():
    assert resolve().supports_compile
    with pytest.warns(UserWarning, match="Defaulting to npu_fusion"):
        attention = Attention(
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            backend=AttentionBackendName.flex,
        )

    assert isinstance(attention.backend, NPUFusionAttentionBackend)
