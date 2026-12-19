from types import SimpleNamespace

import pytest
import torch

from lobotomy.modeling.nn.layer_norm import LayerNormConfig
from lobotomy.modeling.nn.lm_head import LMHeadConfig, LMHeadType, LMLossImplementation
from lobotomy.modeling.testing import requires_gpu
from lobotomy.modeling.utils import record_flops
from lobotomy.runtime.dtypes import DType
from lobotomy.runtime.random import seed_all


def test_lm_head_return_hidden_returns_post_norm_input():
    head = LMHeadConfig(layer_norm=LayerNormConfig()).build(
        d_model=16, vocab_size=32, init_device="cpu"
    )
    inputs = torch.randn(2, 4, 16)
    logits = head(inputs)
    projected_logits, hidden = head(inputs, return_hidden=True)
    torch.testing.assert_close(projected_logits, logits)
    torch.testing.assert_close(hidden, head.norm(inputs))
    with pytest.raises(ValueError, match="return_hidden"):
        head(inputs, labels=torch.zeros(2, 4, dtype=torch.long), return_hidden=True)


def test_lm_head_builder_config():
    lm_head = LMHeadConfig(name=LMHeadType.default).build(d_model=64, vocab_size=128)
    assert lm_head.w_out.bias is not None

    lm_head = LMHeadConfig(name=LMHeadType.default, bias=False).build(d_model=64, vocab_size=128)
    assert lm_head.w_out.bias is None


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_fused_linear_explicit_logits(reduction):
    """Eval can request logits without invoking the GPU-only fused loss."""
    head = LMHeadConfig(loss_implementation=LMLossImplementation.fused_linear).build(
        d_model=16, vocab_size=32, init_device="cpu"
    )
    reference = LMHeadConfig().build(d_model=16, vocab_size=32, init_device="cpu")
    reference.load_state_dict(head.state_dict())
    inputs = torch.randn(2, 4, 16)
    labels = torch.randint(0, 32, (2, 4))
    labels[0, -1] = -100
    kwargs = {"labels": labels, "loss_reduction": reduction, "z_loss_multiplier": 1e-4}
    with torch.no_grad():
        actual = head(inputs, return_logits=True, **kwargs)
        expected = reference(inputs, **kwargs)
    assert actual.logits is not None
    for actual_tensor, expected_tensor in zip(actual, expected, strict=False):
        torch.testing.assert_close(actual_tensor, expected_tensor)


@requires_gpu
@pytest.mark.parametrize("d_model", [256])
@pytest.mark.parametrize("vocab_size", [1024])
@pytest.mark.parametrize("z_loss_multiplier", [1e-3])
@pytest.mark.parametrize("loss_reduction", ["sum"])
def test_lm_head_fused_linear_loss(
    d_model: int,
    vocab_size: int,
    z_loss_multiplier: float,
    loss_reduction: str,
):
    pytest.importorskip("liger_kernel")
    seed_all(42)
    device = torch.device("cuda")

    config1 = LMHeadConfig(loss_implementation=LMLossImplementation.default, bias=False)
    lm_head1 = config1.build(d_model=d_model, vocab_size=vocab_size, init_device="cuda")
    config2 = LMHeadConfig(loss_implementation=LMLossImplementation.fused_linear, bias=False)
    lm_head2 = config2.build(d_model=d_model, vocab_size=vocab_size, init_device="cuda")

    lm_head2.load_state_dict(lm_head1.state_dict())

    B, S = 2, 32
    inputs1 = torch.randn(B, S, d_model, device=device, requires_grad=True)
    inputs2 = inputs1.detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab_size, (B, S), device=device)
    loss_div_factor = B * S

    output1 = lm_head1(
        inputs1,
        labels=labels,
        loss_div_factor=loss_div_factor,
        loss_reduction=loss_reduction,
        z_loss_multiplier=z_loss_multiplier,
    )
    _, loss1, ce_loss1, z_loss1 = output1
    loss1.backward()
    assert inputs1.grad is not None

    output2 = lm_head2(
        inputs2,
        labels=labels,
        loss_div_factor=loss_div_factor,
        loss_reduction=loss_reduction,
        z_loss_multiplier=z_loss_multiplier,
    )
    _, loss2, ce_loss2, z_loss2 = output2
    loss2.backward()
    assert inputs2.grad is not None

    torch.testing.assert_close(loss1, loss2)
    torch.testing.assert_close(ce_loss1, ce_loss2)
    torch.testing.assert_close(z_loss1, z_loss2)
    torch.testing.assert_close(inputs1.grad, inputs2.grad)


@pytest.mark.parametrize("head_type", [LMHeadType.default])
def test_lm_head_logits_to_keep(head_type):
    seed_all(42)
    device = torch.device("cuda")
    d_model, vocab_size = 256, 1024
    B, S = 2, 32

    config = LMHeadConfig(name=head_type, loss_implementation=LMLossImplementation.default)
    lm_head = config.build(d_model=d_model, vocab_size=vocab_size, init_device="cuda")

    inputs = torch.randn(B, S, d_model, device=device)
    labels = torch.randint(0, vocab_size, (B, S), device=device)

    # Test integer logits_to_keep (keep last N positions)
    logits_to_keep = 8
    output = lm_head(inputs, labels=labels, logits_to_keep=logits_to_keep, return_logits=True)
    assert output.logits.shape == (B, logits_to_keep, vocab_size)
    output_ref = lm_head(
        inputs[:, -logits_to_keep:], labels=labels[:, -logits_to_keep:], return_logits=True
    )
    assert torch.allclose(output.logits, output_ref.logits) if "output_ref" in locals() else True
    assert torch.allclose(output.loss, output_ref.loss) if "output_ref" in locals() else True

    # Test tensor logits_to_keep (keep specific positions)
    positions = torch.tensor([[5, 10, 15, 20], [8, 12, 16, 24]], device=device)
    output = lm_head(inputs, labels=labels, logits_to_keep=positions, return_logits=True)
    assert output.logits.shape == (B, 4, vocab_size)

    # Test logits_to_keep=0 (keep all)
    output = lm_head(inputs, labels=labels, logits_to_keep=0, return_logits=True)
    assert output.logits.shape == (B, S, vocab_size)

    # Test inference mode
    logits = lm_head(inputs, logits_to_keep=logits_to_keep)
    assert logits.shape == (B, logits_to_keep, vocab_size)


@pytest.mark.parametrize("head_type", [LMHeadType.default])
@pytest.mark.parametrize(
    "loss_implementation", [LMLossImplementation.default, LMLossImplementation.fused_linear]
)
def test_lm_head_num_flops_per_token(
    head_type: LMHeadType, loss_implementation: LMLossImplementation
):
    seed_all(0)

    d_model = 128
    seq_len = 32
    batch_size = 1
    vocab_size = 1024

    config = LMHeadConfig(name=head_type, loss_implementation=loss_implementation)
    lm_head = config.build(d_model=d_model, vocab_size=vocab_size, init_device="cpu")

    x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)

    actual_flops = record_flops(lm_head, x, with_backward=True)
    actual_flops_per_token = actual_flops / seq_len

    estimated_flops_per_token = lm_head.num_flops_per_token(seq_len)

    tolerance = 0.02
    relative_error = (
        abs(estimated_flops_per_token - actual_flops_per_token) / actual_flops_per_token
    )
    assert relative_error < tolerance, (
        f"Estimated FLOPs ({estimated_flops_per_token}) differs too much from actual "
        f"({actual_flops_per_token}), {relative_error=:.2%}, {tolerance=:.2%}"
    )


def _run_head_loss(head, inputs, *, chunked, monkeypatch, **kwargs):
    from lobotomy.modeling.nn import lm_head as lm_head_mod

    monkeypatch.setattr(
        lm_head_mod, "resolve", lambda device: SimpleNamespace(prefers_chunked_loss=chunked)
    )
    # Disable the size gate so the capability flag alone selects the path under test.
    monkeypatch.setattr(lm_head_mod, "_MAX_FULL_LOGITS_BYTES", 0)
    x = inputs.detach().clone().requires_grad_(True)
    head.zero_grad(set_to_none=True)
    out = head(x, return_logits=False, **kwargs)
    grad = torch.ones_like(out.loss) if out.loss.ndim else None
    out.loss.backward(grad)
    return out, x.grad.clone(), head.w_out.weight.grad.clone()


@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("z_loss_multiplier", [None, 1e-4])
def test_chunked_loss_matches_full_logits(monkeypatch, reduction, z_loss_multiplier):
    seed_all(42)
    d_model, vocab_size, B, S = 16, 32, 2, 5
    head = LMHeadConfig(bias=False).build(d_model=d_model, vocab_size=vocab_size, init_device="cpu")
    # Force several chunks so the loop and the cross-chunk reduction are exercised.
    monkeypatch.setattr(head, "_loss_chunk_size", lambda: 3)

    inputs = torch.randn(B, S, d_model)
    labels = torch.randint(0, vocab_size, (B, S))
    labels[0, -1] = -100
    labels[1, 0] = -100
    kwargs = {
        "labels": labels,
        "loss_reduction": reduction,
        "z_loss_multiplier": z_loss_multiplier,
        "loss_div_factor": float((labels != -100).sum()),
    }

    full, gx_full, gw_full = _run_head_loss(
        head, inputs, chunked=False, monkeypatch=monkeypatch, **kwargs
    )
    chunk, gx_chunk, gw_chunk = _run_head_loss(
        head, inputs, chunked=True, monkeypatch=monkeypatch, **kwargs
    )

    assert chunk.logits is None
    torch.testing.assert_close(chunk.loss, full.loss, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(chunk.ce_loss, full.ce_loss, atol=1e-4, rtol=1e-4)
    if z_loss_multiplier is None:
        assert chunk.z_loss is None
        assert full.z_loss is None
    else:
        torch.testing.assert_close(chunk.z_loss, full.z_loss, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(gx_chunk, gx_full, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(gw_chunk, gw_full, atol=1e-4, rtol=1e-4)


def test_chunked_loss_keeps_full_logits_when_logits_requested(monkeypatch):
    """return_logits=True must still materialise logits, so chunking is bypassed."""
    from lobotomy.modeling.nn import lm_head as lm_head_mod

    seed_all(0)
    head = LMHeadConfig(bias=False).build(d_model=16, vocab_size=32, init_device="cpu")
    monkeypatch.setattr(
        lm_head_mod, "resolve", lambda device: SimpleNamespace(prefers_chunked_loss=True)
    )
    inputs = torch.randn(2, 4, 16)
    labels = torch.randint(0, 32, (2, 4))
    out = head(inputs, labels=labels, loss_reduction="sum", return_logits=True)
    assert out.logits is not None
    assert out.logits.shape == (2, 4, 32)


def test_chunking_only_kicks_in_for_large_logits(monkeypatch):
    from lobotomy.modeling.nn import lm_head as lm_head_mod

    head = LMHeadConfig(bias=False).build(d_model=16, vocab_size=32, init_device="cpu")
    monkeypatch.setattr(
        lm_head_mod, "resolve", lambda device: SimpleNamespace(prefers_chunked_loss=True)
    )
    calls = []
    original = head._chunked_loss_forward

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(head, "_chunked_loss_forward", spy)
    inputs = torch.randn(2, 4, 16)
    labels = torch.randint(0, 32, (2, 4))
    kwargs = {"labels": labels, "loss_reduction": "sum", "return_logits": False}

    # 8 tokens x 32 vocab x 4 bytes is far under the budget: the full-logits path runs.
    head(inputs, **kwargs)
    assert not calls

    # Drop the budget below that size and the chunked path takes over.
    monkeypatch.setattr(lm_head_mod, "_MAX_FULL_LOGITS_BYTES", 512)
    head(inputs, **kwargs)
    assert calls


@pytest.mark.parametrize("use_autocast", [False, True])
def test_chunking_gate_sizes_the_logits_in_the_dtype_the_loss_holds(monkeypatch, use_autocast):
    from lobotomy.modeling.nn import lm_head as lm_head_mod

    # A bf16 projection at 8 tokens x 32 vocab is 512 bytes fused against 1024 native;
    # a 768-byte budget must chunk only on the native path, even with fp32 parameters.
    param_dtype = DType.float32 if use_autocast else DType.bfloat16
    head = LMHeadConfig(bias=False, dtype=param_dtype).build(
        d_model=16, vocab_size=32, init_device="cpu"
    )
    monkeypatch.setattr(
        lm_head_mod, "resolve", lambda device: SimpleNamespace(prefers_chunked_loss=True)
    )
    monkeypatch.setattr(lm_head_mod, "_MAX_FULL_LOGITS_BYTES", 768)
    calls = []
    original = head._chunked_loss_forward

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(head, "_chunked_loss_forward", spy)
    inputs = torch.randn(2, 4, 16, dtype=param_dtype.as_pt())
    labels = torch.randint(0, 32, (2, 4))
    kwargs = {"labels": labels, "loss_reduction": "sum", "return_logits": False}

    def supports_dtype(dtype, device, labels):
        assert dtype == torch.bfloat16
        return True

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_autocast):
        # Native loss stores fp32 and exceeds the budget.
        head(inputs, **kwargs)
        assert len(calls) == 1

        # Fused loss stores bf16, so the full logits fit.
        monkeypatch.setattr(lm_head_mod, "fused_cross_entropy_supported", supports_dtype)
        head(inputs, **kwargs)
        assert len(calls) == 1
