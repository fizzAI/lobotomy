from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention import (
    Attention,
    AttentionBackendName,
    AttentionConfig,
    AttentionType,
    flash_attn_api,
)
from lobotomy.modeling.nn.attention.backend import FlashAttention2Backend, FlashAttention4Backend
from lobotomy.modeling.nn.attention.kv_cache import KVCacheManager
from lobotomy.modeling.nn.transformer.init import InitMethod
from lobotomy.modeling.testing import FLASH_4_MARKS


def _reference(q, k, v, sink, window_size=(-1, -1), scale=None):
    # Evaluate the supplied equations directly, including the stable maximum over the sink.
    n_rep = q.shape[2] // k.shape[2]
    q = q.transpose(1, 2)
    k = k.repeat_interleave(n_rep, dim=2).transpose(1, 2)
    v = v.repeat_interleave(n_rep, dim=2).transpose(1, 2)
    logits = (q @ k.transpose(-1, -2)) * (scale if scale is not None else q.shape[-1] ** -0.5)
    row = torch.arange(q.shape[-2], device=q.device)[:, None]
    col = torch.arange(k.shape[-2], device=q.device)[None, :]
    mask = col <= row
    if window_size[0] >= 0:
        mask = mask & (col >= row - window_size[0])
    logits = logits.masked_fill(~mask, float("-inf"))
    sink = sink.view(1, -1, 1, 1)
    maximum = torch.maximum(logits.amax(-1, keepdim=True), sink)
    numerator = (logits - maximum).exp()
    weights = numerator / ((sink - maximum).exp() + numerator.sum(-1, keepdim=True))
    return (weights @ v).transpose(1, 2)


@pytest.mark.parametrize("n_kv_heads", [1, 2, 4])
@pytest.mark.parametrize("window_size", [(-1, -1), (0, 0), (2, 0)])
@pytest.mark.parametrize("scale", [None, 0.7])
def test_attention_sink_equations_and_gradients(n_kv_heads, window_size, scale):
    torch.manual_seed(0)
    backend = AttentionBackendName.torch.build(
        head_dim=8, n_heads=4, n_kv_heads=n_kv_heads, window_size=window_size, scale=scale
    )
    inputs = [
        torch.randn(2, 5, heads, 8, dtype=torch.float64, requires_grad=True)
        for heads in (4, n_kv_heads, n_kv_heads)
    ]
    sink = torch.tensor([-3.0, 0.0, 1.0, 4.0], dtype=torch.float64, requires_grad=True)
    output = backend(tuple(inputs), sink_bias=sink)
    reference = _reference(*inputs, sink, window_size, scale)
    torch.testing.assert_close(output, reference)
    grad = torch.randn_like(output)
    actual_grads = torch.autograd.grad(output, [*inputs, sink], grad)
    expected_grads = torch.autograd.grad(reference, [*inputs, sink], grad)
    for actual, expected in zip(actual_grads, expected_grads, strict=False):
        torch.testing.assert_close(actual, expected)


def test_attention_sink_gradcheck():
    backend = AttentionBackendName.torch.build(head_dim=2, n_heads=2, n_kv_heads=1)
    q, k, v = [
        torch.randn(1, 3, heads, 2, dtype=torch.float64, requires_grad=True) for heads in (2, 1, 1)
    ]
    sink = torch.randn(2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda q, k, v, s: backend((q, k, v), sink_bias=s), (q, k, v, sink)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_attention_sink_extremes_and_autocast(dtype):
    backend = AttentionBackendName.torch.build(head_dim=8, n_heads=3)
    q = torch.zeros(1, 4, 3, 8, dtype=dtype, requires_grad=True)
    k = torch.zeros_like(q, requires_grad=True)
    v = torch.ones_like(q, requires_grad=True)
    sink = torch.tensor([-10000.0, 0.0, 10000.0], requires_grad=True)
    with torch.autocast("cpu", dtype=dtype, enabled=dtype != torch.float32):
        output = backend((q, k, v), sink_bias=sink)
    assert output.dtype == dtype
    torch.testing.assert_close(output[:, :, 0], torch.ones_like(output[:, :, 0]))
    count = torch.arange(1, 5, dtype=torch.float32)
    expected = (count / (count + 1)).to(dtype)[None, :, None].expand(1, 4, 8)
    torch.testing.assert_close(output[:, :, 1], expected)
    torch.testing.assert_close(output[:, :, 2], torch.zeros_like(output[:, :, 2]))
    output.float().sum().backward()
    for tensor in (q, k, v, sink):
        assert torch.isfinite(tensor.grad).all()


def test_attention_sink_config_and_initialization():
    config = AttentionConfig(
        name=AttentionType.default, n_heads=4, n_kv_heads=2, use_attention_sink=True
    )
    attention = config.build(32, layer_idx=0, n_layers=1, init_device="meta")
    assert config.num_params(32) == sum(p.numel() for p in attention.parameters())
    attention.to_empty(device="cpu")
    attention.init_weights(init_method=InitMethod.normal, d_model=32, block_idx=0, num_blocks=1)
    torch.testing.assert_close(attention.sink_bias, torch.zeros(4))
    attention(torch.randn(2, 5, 32)).sum().backward()
    assert attention.sink_bias.grad is not None
    assert torch.isfinite(attention.sink_bias.grad).all()
    assert attention.sink_bias.grad.abs().sum() > 0
    with torch.no_grad():
        attention.sink_bias.fill_(2.0)
    restored = config.build(32, layer_idx=0, n_layers=1)
    restored.load_state_dict(attention.state_dict())
    torch.testing.assert_close(restored.sink_bias, torch.full((4,), 2.0))
    restored.reset_parameters()
    torch.testing.assert_close(restored.sink_bias, torch.zeros(4))


def test_attention_sink_disabled():
    config = AttentionConfig(n_heads=4)
    attention = config.build(32, layer_idx=0, n_layers=1)
    assert attention.sink_bias is None
    assert "sink_bias" not in attention.state_dict()
    assert config.num_params(32) == sum(p.numel() for p in attention.parameters())
    config.use_attention_sink = True
    assert config.num_params(32) == sum(p.numel() for p in attention.parameters()) + 4


def test_attention_sink_sliding_window_default_backend(monkeypatch):
    """A window and sinks together must not select the fused window kernel.

    Which backend that leaves depends on the device: the portable one almost everywhere,
    and the fused one on a device that has it, which handles sinks through the portable
    implementation. What matters is that the default can train the sinks at all.
    """
    monkeypatch.setattr(flash_attn_api, "has_flash_attn_2", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    attention = Attention(d_model=32, n_heads=4, window_size=3, use_attention_sink=True)
    assert not isinstance(attention.backend, FlashAttention2Backend)
    attention.backend.assert_supports_attention_sink()
    attention(torch.randn(1, 5, 32)).sum().backward()
    assert attention.sink_bias.grad is not None


def test_attention_sink_dropout():
    backend = AttentionBackendName.torch.build(head_dim=2, n_heads=2, dropout_p=1.0)
    q, k, v = [torch.randn(1, 3, 2, 2) for _ in range(3)]
    sink = torch.zeros(2, requires_grad=True)
    output = backend((q, k, v), sink_bias=sink)
    torch.testing.assert_close(output, torch.zeros_like(output))
    output.sum().backward()
    torch.testing.assert_close(sink.grad, torch.zeros_like(sink))


@pytest.mark.parametrize("backend_name", ["flash_2", "flash_3", "te"])
def test_attention_sink_unsupported_backend(backend_name, monkeypatch):
    backend_name = AttentionBackendName(backend_name)
    with pytest.raises(RuntimeError, match="doesn't support learned attention sink"):
        backend_name.assert_supports_attention_sink()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backend_name.get_class(), "assert_supported", lambda: None)
    with pytest.raises(RuntimeError, match="doesn't support learned attention sink"):
        Attention(d_model=32, n_heads=4, use_attention_sink=True, backend=backend_name)


def test_attention_sink_unsupported_fused():
    config = AttentionConfig(name=AttentionType.fused, use_attention_sink=True)
    with pytest.raises(OLMoConfigurationError, match="not supported with fused attention"):
        config.build(32, layer_idx=0, n_layers=1)


@pytest.mark.parametrize("installed_version", ["4.0.0b4", "4.0.0b25", "4.0.0b26"])
def test_flash_attention_sink_version_guard(installed_version, monkeypatch):
    flash_attn_api._assert_flash_attn_4_sink_version.cache_clear()
    monkeypatch.setattr(flash_attn_api, "flash_attn_4", object())
    monkeypatch.setattr(flash_attn_api, "version", lambda _: installed_version)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    try:
        if installed_version != "4.0.0b26":
            with pytest.raises(RuntimeError, match=r"require flash-attn-4>=4\.0\.0b26"):
                FlashAttention4Backend.assert_supports_attention_sink()
        else:
            FlashAttention4Backend.assert_supports_attention_sink()
    finally:
        flash_attn_api._assert_flash_attn_4_sink_version.cache_clear()


def test_flash_attention_sink_gpu_guard(monkeypatch):
    """SM120 sinks fail before JIT, and changing the selected GPU rechecks support."""
    monkeypatch.setattr(flash_attn_api, "_assert_flash_attn_4_sink_version", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    capability = [9, 0]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: tuple(capability))
    for major in (9, 10, 11):
        capability[0] = major
        flash_attn_api.assert_flash_attn_4_supports_attention_sink(torch.device("cuda:0"))
    for major in (8, 12):
        capability[0] = major
        with pytest.raises(RuntimeError, match=f"got SM{major}0.*backend=flex"):
            flash_attn_api.assert_flash_attn_4_supports_attention_sink(torch.device("cuda:0"))


@pytest.mark.parametrize("mode", ["standard", "varlen", "cache"])
@pytest.mark.parametrize("use_sink", [False, True])
def test_flash_attention_sink_dispatch(mode, use_sink, monkeypatch):
    mock = Mock(return_value=(torch.zeros(2, 4, 4, 8), None))
    monkeypatch.setattr(
        flash_attn_api,
        "flash_attn_4",
        SimpleNamespace(flash_attn_func=mock, flash_attn_varlen_func=mock),
    )
    monkeypatch.setattr(
        flash_attn_api, "assert_flash_attn_4_supports_attention_sink", lambda *_: None
    )
    monkeypatch.setattr(FlashAttention4Backend, "assert_supported", staticmethod(lambda: None))
    backend = FlashAttention4Backend(head_dim=8, n_heads=4, n_kv_heads=2)
    q = torch.randn(2, 4, 4, 8)
    k, v = [torch.randn(2, 4, 2, 8) for _ in range(2)]
    sink = torch.randn(4, requires_grad=True) if use_sink else None
    kwargs = {}
    if mode == "varlen":
        kwargs.update(cu_doc_lens=torch.tensor([0, 2, 4, 8], dtype=torch.int32), max_doc_len=4)
    elif mode == "cache":
        kwargs["kv_cache_manager"] = KVCacheManager(
            batch_size=2, max_seq_len=8, num_kv_heads=2, head_dim=8, device=q.device, dtype=q.dtype
        )
    backend((q, k, v), sink_bias=sink, **kwargs)
    args, call_kwargs = mock.call_args
    if use_sink:
        assert call_kwargs["learnable_sink"] is sink
    else:
        assert "learnable_sink" not in call_kwargs
    assert len(args) == 3
    if mode == "varlen":
        assert call_kwargs["cu_seqlens_q"] is kwargs["cu_doc_lens"]
        assert call_kwargs["max_seqlen_q"] == 4
    if mode == "cache":
        torch.testing.assert_close(
            call_kwargs["seqused_k"], torch.tensor([4, 4], dtype=torch.int32)
        )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend_name", [pytest.param(AttentionBackendName.flash_4, marks=FLASH_4_MARKS)]
)
@pytest.mark.parametrize("n_kv_heads", [1, 4])
@pytest.mark.parametrize("window_size", [(-1, -1), (3, 0)])
@pytest.mark.parametrize("intra_doc_masking", [False, True])
def test_flash_attention_sink_gradients(backend_name, n_kv_heads, window_size, intra_doc_masking):
    try:
        backend_name.assert_supports_attention_sink()
    except RuntimeError as e:
        pytest.skip(str(e))
    torch.manual_seed(0)
    backend = backend_name.build(
        head_dim=64, n_heads=4, n_kv_heads=n_kv_heads, window_size=window_size
    )
    inputs = [
        torch.randn(2, 8, heads, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for heads in (4, n_kv_heads, n_kv_heads)
    ]
    sink = torch.randn(4, device="cuda", requires_grad=True)
    if intra_doc_masking:
        cu_doc_lens = torch.tensor([0, 3, 8, 10, 16], dtype=torch.int32, device="cuda")
        output = backend(
            tuple(inputs), sink_bias=sink, cu_doc_lens=cu_doc_lens, max_doc_len=6
        ).view_as(inputs[0])
        flat_inputs = [t.float().flatten(0, 1) for t in inputs]
        reference = torch.cat(
            [
                _reference(*(t[None, start:end] for t in flat_inputs), sink, window_size)
                for start, end in zip([0, 3, 8, 10], [3, 8, 10, 16], strict=False)
            ],
            dim=1,
        ).view_as(output)
    else:
        output = backend(tuple(inputs), sink_bias=sink)
        reference = _reference(*(t.float() for t in inputs), sink, window_size)
    torch.testing.assert_close(output.float(), reference, rtol=2e-2, atol=1e-2)
    grad = torch.randn_like(output)
    actual_grads = torch.autograd.grad(output, [*inputs, sink], grad)
    expected_grads = torch.autograd.grad(reference, [*inputs, sink], grad.float())
    for actual, expected in zip(actual_grads, expected_grads, strict=False):
        torch.testing.assert_close(actual, expected, rtol=3e-2, atol=2e-2)
