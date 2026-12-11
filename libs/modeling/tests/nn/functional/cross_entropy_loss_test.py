import pytest
import torch
import torch.nn.functional as F

from lobotomy.modeling.nn.functional import cross_entropy_loss
from lobotomy.modeling.testing import DEVICES


def _reference_loss(logits, labels, *, ignore_index, reduction, z_loss_multiplier):
    """The previous implementation: F.cross_entropy plus an independent logsumexp."""
    logits = logits.float()
    loss = F.cross_entropy(logits, labels, ignore_index=ignore_index, reduction=reduction)
    z_squared = logits.logsumexp(-1).pow(2)
    mask = labels != ignore_index
    if reduction == "mean":
        z_squared = (z_squared * mask).sum() / mask.sum()
    elif reduction == "sum":
        z_squared = (z_squared * mask).sum()
    return loss, z_loss_multiplier * z_squared


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_cross_entropy_loss(device, reduction):
    vocab_size = 50257
    N = 32

    logits = torch.randn(N, vocab_size, device=device)
    labels = torch.randint(0, vocab_size, (N,), device=device)

    ce_loss, z_loss = cross_entropy_loss(logits, labels, reduction=reduction, compute_z_loss=True)
    assert ce_loss.shape == ()
    assert ce_loss.numel() == 1
    assert z_loss is not None
    assert z_loss.shape == ()
    assert z_loss.numel() == 1

    # Now add some masked values to logits and labels and make sure we get the same result.
    logits_padded = torch.cat([logits, torch.rand(3, vocab_size, device=device)], dim=0)
    labels_padded = torch.cat([labels, torch.tensor([-100] * 3, device=device)], dim=0)
    ce_loss1, z_loss1 = cross_entropy_loss(
        logits_padded, labels_padded, reduction=reduction, compute_z_loss=True
    )
    torch.testing.assert_close(ce_loss, ce_loss1)
    torch.testing.assert_close(z_loss, z_loss1)


@pytest.mark.parametrize("reduction", ["sum", "mean", "none"])
@pytest.mark.parametrize("with_ignored", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shared_log_normalizer_matches_separate_passes(reduction, with_ignored, dtype):
    torch.manual_seed(0)
    N, vocab_size = 64, 512
    logits = torch.randn(N, vocab_size, dtype=dtype)
    labels = torch.randint(0, vocab_size, (N,))
    if with_ignored:
        labels[::4] = -100

    x = logits.clone().requires_grad_()
    ce, z = cross_entropy_loss(
        x, labels, reduction=reduction, compute_z_loss=True, z_loss_multiplier=1e-5
    )
    (ce.sum() + z.sum()).backward()

    x_ref = logits.clone().requires_grad_()
    ce_ref, z_ref = _reference_loss(
        x_ref, labels, ignore_index=-100, reduction=reduction, z_loss_multiplier=1e-5
    )
    (ce_ref.sum() + z_ref.sum()).backward()

    torch.testing.assert_close(ce, ce_ref, rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(z, z_ref, rtol=2e-5, atol=1e-6)
    # The input gradient comes back in the input dtype, so bf16 comparisons need to
    # allow a couple of bf16 ULPs of reduction-order difference.
    if dtype == torch.bfloat16:
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=2e-2, atol=2e-5)
    else:
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=2e-5, atol=1e-7)
    if with_ignored and reduction in ("sum", "mean"):
        assert (x.grad[labels == -100] == 0).all()


def test_shared_log_normalizer_without_z_loss_unchanged():
    torch.manual_seed(0)
    logits = torch.randn(32, 256)
    labels = torch.randint(0, 256, (32,))
    labels[::5] = -100
    for reduction in ("sum", "mean", "none"):
        ce, z = cross_entropy_loss(logits, labels, reduction=reduction)
        assert z is None
        torch.testing.assert_close(
            ce, F.cross_entropy(logits, labels, ignore_index=-100, reduction=reduction)
        )


def test_shared_log_normalizer_all_ignored_mean_is_nan():
    logits = torch.randn(8, 64)
    labels = torch.full((8,), -100, dtype=torch.long)
    ce, z = cross_entropy_loss(
        logits, labels, reduction="mean", compute_z_loss=True, z_loss_multiplier=1e-5
    )
    ce_ref, z_ref = _reference_loss(
        logits, labels, ignore_index=-100, reduction="mean", z_loss_multiplier=1e-5
    )
    assert torch.isnan(ce) and torch.isnan(ce_ref)
    assert torch.isnan(z) and torch.isnan(z_ref)
