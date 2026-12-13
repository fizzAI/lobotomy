"""Compare fused patch losses and gradients with independent token cross entropy."""

from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from lobotomy.modeling.nn.functional.patch_loss import fused_linear_patch_cross_entropy_loss
from lobotomy.modeling.nn.lm_head import LMHeadConfig, LMLossImplementation
from lobotomy.modeling.testing import requires_gpu

# Every test runs the Triton patch-loss kernel, which JIT-compiles per shape/dtype.
pytestmark = pytest.mark.cpu_intensive


def _assert_bf16_gradient_close(actual, expected):
    actual, expected = actual.float(), expected.float()
    error = actual - expected
    rms_error = error.square().mean().sqrt()
    rms_reference = expected.square().mean().sqrt()
    max_error = error.abs().max()
    max_reference = expected.abs().max()
    assert rms_error <= 0.01 * rms_reference + 1e-7, (
        f"BF16 gradient RMS error {rms_error.item()} exceeds 1% of {rms_reference.item()}"
    )
    assert max_error <= 0.02 * max_reference + 1e-7, (
        f"BF16 gradient max error {max_error.item()} exceeds 2% of {max_reference.item()}"
    )


@requires_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vocab", [257, 16384])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize(("patch_size", "z_multiplier"), [(1, 0.0), (4, 0.03), (7, 0.0)])
def test_patch_kernel_identical_logits(dtype, vocab, reduction, patch_size, z_multiplier):
    """Isolate loss/gradient math from GEMM shape, bias, and upstream-scale rounding."""
    import triton

    from lobotomy.modeling.kernels.cuda.patch_loss import patch_cross_entropy_kernel

    torch.manual_seed(4)
    logits = torch.randn(37, vocab, device="cuda", dtype=dtype)
    # Clone so the in-place gradient write below cannot overwrite the reference values.
    reference = logits.detach().float().clone().requires_grad_()
    targets = torch.randint(0, vocab, (37, patch_size), device="cuda")
    targets[:3] = -100
    targets[3:10] = 5
    targets[10:20, 0] = -100
    denominator = (
        (targets != -100).sum().clamp_min(1).float()
        if reduction == "mean"
        else logits.new_ones((), dtype=torch.float32)
    )
    losses = logits.new_empty(37, dtype=torch.float32)
    z_losses = torch.empty_like(losses)
    patch_cross_entropy_kernel[(37,)](
        logits,
        targets,
        losses,
        z_losses,
        denominator,
        vocab,
        patch_size,
        -100,
        z_multiplier,
        True,
        triton.next_power_of_2(vocab),
        num_warps=8,
    )
    expanded = reference[:, None, :].expand(-1, patch_size, -1)
    ce = (
        F.cross_entropy(expanded.reshape(-1, vocab), targets.flatten(), reduction="none")
        .view_as(targets)
        .sum(-1)
    )
    z = reference.logsumexp(-1).square() * (targets != -100).sum(-1) * z_multiplier
    expected = (ce + z) / denominator
    torch.testing.assert_close(losses, expected, atol=1e-6, rtol=2e-6)
    torch.testing.assert_close(z_losses, z / denominator, atol=1e-6, rtol=2e-6)
    expected.sum().backward()
    torch.testing.assert_close(
        logits.float(),
        reference.grad,
        atol=1e-7,
        rtol=2e-5 if dtype == torch.float32 else torch.finfo(dtype).eps / 2,
    )


@requires_gpu
@pytest.mark.parametrize("precision", ["fp32", "bf16-mixed", "bf16-native"])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize(("width", "vocab"), [(64, 257), (896, 16384)])
@pytest.mark.parametrize(
    ("patch_size", "z_multiplier", "bias"), [(1, 0.0, False), (4, 0.03, True), (7, 0.0, True)]
)
def test_fused_patch_loss_gradients(
    precision, reduction, width, vocab, patch_size, z_multiplier, bias
):
    """Compare full heads, allowing BF16 GEMM/chunk/scaling roundoff.

    The full-matrix reference has different rounding boundaries from forward-computed,
    chunked gradients. BF16 losses allow 0.05% relative error; gradients require both
    RMS error below 1% and peak error below 2% of the corresponding reference scale.
    Peak error allows for several BF16 rounding steps in the chunked path. The separate
    identical-logit test retains strict checks of the actual loss kernel.
    """
    torch.manual_seed(4)
    dtype = torch.bfloat16 if precision == "bf16-native" else torch.float32
    hidden = torch.randn(259, width, device="cuda", dtype=dtype, requires_grad=True)
    weight = (torch.randn(vocab, width, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    offset = torch.randn(vocab, device="cuda", dtype=dtype, requires_grad=True) if bias else None
    targets = torch.randint(0, vocab, (259, patch_size), device="cuda")
    targets[:3] = -100
    targets[3:10] = 5
    targets[10:20, 0] = -100
    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    ref_bias = offset.detach().clone().requires_grad_() if bias else None
    context = (
        torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16-mixed" else nullcontext()
    )
    with context:
        loss, z_loss = fused_linear_patch_cross_entropy_loss(
            hidden,
            weight,
            targets,
            bias=offset,
            reduction=reduction,
            z_loss_multiplier=z_multiplier,
        )
        logits = F.linear(ref_hidden, ref_weight, ref_bias).float()
        expanded = logits[:, None, :].expand(-1, patch_size, -1)
        ce = F.cross_entropy(expanded.reshape(-1, vocab), targets.flatten(), reduction="sum")
        z = (logits.logsumexp(-1).square() * (targets != -100).sum(-1)).sum() * z_multiplier
        denominator = (targets != -100).sum() if reduction == "mean" else 1
        expected = (ce + z) / denominator
    loss_rtol = 1e-5 if precision == "fp32" else 5e-4
    torch.testing.assert_close(loss, expected, atol=1e-4, rtol=loss_rtol)
    torch.testing.assert_close(z_loss, z / denominator, atol=1e-4, rtol=loss_rtol)
    assert not z_loss.requires_grad
    (loss * 0.37).backward()
    (expected * 0.37).backward()
    for actual, reference in [(hidden, ref_hidden), (weight, ref_weight), (offset, ref_bias)]:
        if actual is not None:
            if precision == "fp32":
                torch.testing.assert_close(actual.grad, reference.grad, atol=2e-5, rtol=2e-4)
            else:
                _assert_bf16_gradient_close(actual.grad, reference.grad)


@requires_gpu
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("all_ignored", [False, True])
def test_fused_patch_head_tied_weights(compiled, all_ignored):
    torch.manual_seed(3)
    head = LMHeadConfig(loss_implementation=LMLossImplementation.fused_linear).build(
        d_model=32, vocab_size=129, init_device="cuda"
    )
    reference = LMHeadConfig().build(d_model=32, vocab_size=129, init_device="cuda")
    reference.load_state_dict(head.state_dict())
    if compiled:
        head.compile(fullgraph=False)
    ids = torch.randint(0, 129, (2, 19), device="cuda")
    labels = torch.randint(0, 129, (2, 19, 4), device="cuda")
    if all_ignored:
        labels.fill_(-100)
    kwargs = {"labels": labels, "z_loss_multiplier": 0.02, "loss_div_factor": 3.0}
    actual = head(F.embedding(ids, head.w_out.weight), **kwargs)
    expected = reference(F.embedding(ids, reference.w_out.weight), **kwargs)
    for name in ("loss", "ce_loss", "z_loss"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name))
    actual.loss.backward()
    expected.loss.backward()
    for parameter, ref_parameter in zip(head.parameters(), reference.parameters(), strict=False):
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, atol=2e-6, rtol=1e-4)
    with torch.no_grad():
        result = head(F.embedding(ids, head.w_out.weight), **kwargs)
    torch.testing.assert_close(result.loss, expected.loss.detach())


@requires_gpu
@pytest.mark.parametrize(
    ("train_hidden", "train_weight", "train_bias"),
    [(True, False, False), (False, True, False), (False, False, True)],
)
def test_fused_patch_frozen_inputs(train_hidden, train_weight, train_bias):
    torch.manual_seed(3)
    inputs = [
        torch.randn(33, 16, device="cuda", requires_grad=train_hidden),
        torch.randn(65, 16, device="cuda", requires_grad=train_weight),
        torch.randn(65, device="cuda", requires_grad=train_bias),
    ]
    refs = [x.detach().clone().requires_grad_(x.requires_grad) for x in inputs]
    labels = torch.randint(0, 65, (33, 4), device="cuda")
    actual, _ = fused_linear_patch_cross_entropy_loss(*inputs[:2], labels, bias=inputs[2])
    logits = F.linear(*refs)
    expected = sum(F.cross_entropy(logits, labels[:, k]) for k in range(4)) / 4
    actual.backward()
    expected.backward()
    for x, ref in zip(inputs, refs, strict=False):
        torch.testing.assert_close(x.grad, ref.grad, atol=2e-6, rtol=1e-4)
