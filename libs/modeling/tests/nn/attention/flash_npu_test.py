"""Optional Ascend FlashAttention backends."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lobotomy.modeling.nn.attention import Attention, AttentionBackendName
from lobotomy.modeling.nn.attention import backend as backend_mod
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.accelerator import resolve


@pytest.fixture(params=[AttentionBackendName.flash_npu, AttentionBackendName.flash_npu_3])
def backend_name(request):
    return request.param


def test_missing_flash_npu_keeps_the_native_ascend_default(monkeypatch, backend_name):
    def missing():
        raise ImportError("no flash_attn_npu")

    npu = SimpleNamespace(supports_fused_attention=True, is_available=lambda: True)
    monkeypatch.setattr(backend_mod, "resolve", lambda *args: npu)
    monkeypatch.setattr(backend_name.get_class(), "_api", staticmethod(missing))
    monkeypatch.setattr(
        backend_mod, "_torch_npu", lambda: SimpleNamespace(npu_fusion_attention=object())
    )
    assert AttentionBackendName.preferred() == AttentionBackendName.npu_fusion
    with pytest.warns(UserWarning, match="flash-attn-npu.*Defaulting to npu_fusion"):
        layer = Attention(d_model=128, n_heads=2, backend=backend_name)
    assert isinstance(layer.backend, backend_mod.NPUFusionAttentionBackend)


def test_flash_npu_3_rejects_dropout():
    with pytest.raises(ValueError, match="zero attention dropout"):
        AttentionBackendName.flash_npu_3.build(head_dim=64, n_heads=4, dropout_p=0.1)


def test_flash_npu_forwards_window_and_device_boundaries(monkeypatch, backend_name):
    calls = []

    def record(q, k, v, *metadata, **options):
        calls.append((q.shape, k.shape, v.shape, metadata, options))
        return q

    api = SimpleNamespace(flash_attn_func=record, flash_attn_varlen_func=record)
    monkeypatch.setattr(backend_name.get_class(), "_api", staticmethod(lambda: api))
    npu = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setattr(backend_mod, "resolve", lambda *args: npu)
    dropout = 0.1 if backend_name == AttentionBackendName.flash_npu else 0.0
    backend = backend_name.build(
        head_dim=64, n_heads=4, n_kv_heads=2, dropout_p=dropout, scale=0.25, window_size=(7, 0)
    )
    qkv = tuple(torch.randn(2, 16, heads, 64) for heads in (4, 2, 2))
    boundaries = torch.tensor([0, 5, 16, 32], dtype=torch.int32)
    torch.testing.assert_close(backend(qkv), qkv[0])
    torch.testing.assert_close(backend(qkv, cu_doc_lens=boundaries, max_doc_len=16), qkv[0])
    options = {"causal": True, "window_size": (7, 0), "softmax_scale": 0.25}
    if dropout:
        options["dropout_p"] = dropout
    fixed, packed = calls
    assert fixed == ((2, 16, 4, 64), (2, 16, 2, 64), (2, 16, 2, 64), (), options)
    assert packed[:3] == ((32, 4, 64), (32, 2, 64), (32, 2, 64))
    torch.testing.assert_close(packed[3], (boundaries, boundaries, 16, 16))
    assert packed[4] == options
    with pytest.raises(ValueError, match="max_doc_len"):
        backend(qkv, cu_doc_lens=boundaries)
    with pytest.raises(RuntimeError, match="shared"):
        backend(qkv, cu_doc_lens_q=boundaries)


@requires_npu
@pytest.mark.parametrize("window", [(-1, -1), (31, 0)])
@pytest.mark.parametrize("packed", [False, True])
def test_flash_npu_matches_independent_documents(backend_name, window, packed):
    package = (
        "flash_attn_npu" if backend_name == AttentionBackendName.flash_npu else "flash_attn_npu_3"
    )
    pytest.importorskip(package, exc_type=ImportError)
    torch.manual_seed(42)
    backend = backend_name.build(
        head_dim=64, n_heads=4, n_kv_heads=2, scale=0.09, window_size=window
    )
    inputs = tuple(
        torch.randn(2, 193, heads, 64, dtype=torch.bfloat16, device="npu", requires_grad=True)
        for heads in (4, 2, 2)
    )
    grad = torch.randn_like(inputs[0])
    lengths = [23, 170, 132, 61] if packed else [193, 193]
    boundaries = torch.tensor([0, *lengths], device="npu").cumsum(0, dtype=torch.int32)
    kwargs = {"cu_doc_lens": boundaries, "max_doc_len": max(lengths)} if packed else {}

    # Compute the reference in FP32 one document at a time, without either NPU backend.
    reference = tuple(x.detach().cpu().float().requires_grad_() for x in inputs)
    documents = [x.flatten(0, 1).split(lengths) for x in reference]
    chunks = []
    for q, k, v in zip(*documents, strict=True):
        pos = torch.arange(q.shape[0])
        distance = pos[:, None] - pos[None, :]
        allowed = distance >= 0
        if window[0] >= 0:
            allowed &= distance <= window[0]
        result = F.scaled_dot_product_attention(
            q.transpose(0, 1),
            k.repeat_interleave(2, dim=1).transpose(0, 1),
            v.repeat_interleave(2, dim=1).transpose(0, 1),
            attn_mask=allowed,
            scale=0.09,
        )
        chunks.append(result.transpose(0, 1))
    expected = torch.cat(chunks).reshape_as(reference[0])
    expected_grads = torch.autograd.grad(expected, reference, grad.cpu().float())

    resolve(inputs[0].device).configure_compile()
    for run in (backend, torch.compile(backend, fullgraph=True)):
        output = run(inputs, **kwargs)
        grads = torch.autograd.grad(output, inputs, grad)
        assert output.dtype == inputs[0].dtype
        for actual, target in zip((output, *grads), (expected, *expected_grads), strict=True):
            torch.testing.assert_close(actual.float().cpu(), target, atol=2e-2, rtol=2e-2)
