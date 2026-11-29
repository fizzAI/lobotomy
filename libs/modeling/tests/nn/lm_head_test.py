import pytest
import torch

from lobotomy.modeling.nn.lm_head import LMHeadConfig, LMHeadType, LMLossImplementation
from lobotomy.modeling.testing import requires_gpu
from lobotomy.modeling.utils import record_flops
from lobotomy.runtime.random import seed_all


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
