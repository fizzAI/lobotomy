import importlib

import pytest
import torch
import torch.nn.functional as F

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.nn.functional import cross_entropy_loss
from lobotomy.modeling.nn.functional.cross_entropy_loss import (
    _fused_cross_entropy_sums,
    fused_cross_entropy_supported,
)
from lobotomy.modeling.testing import DEVICES, requires_npu

# The package attribute of this name is the function, so get the module explicitly.
_ce_module = importlib.import_module("lobotomy.modeling.nn.functional.cross_entropy_loss")
requires_npu_triton = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")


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
    assert torch.isnan(ce)
    assert torch.isnan(ce_ref)
    assert torch.isnan(z)
    assert torch.isnan(z_ref)


def test_fused_kernel_declined_on_a_device_that_does_not_prefer_it():
    # The CPU accelerator does not prefer the fused kernel, so the dispatch returns
    # None and the function keeps the native ops.
    logits = torch.randn(8, 64)
    labels = torch.randint(0, 64, (8,))
    assert _fused_cross_entropy_sums(logits, labels, -100) is None


def test_fused_support_predicate_tracks_capability_and_dtypes():
    labels = torch.randint(0, 64, (8,))
    # The CPU accelerator does not prefer the fused kernel, so nothing is supported
    # here; the dtype and labels gates hold regardless of the device.
    assert not fused_cross_entropy_supported(torch.bfloat16, torch.device("cpu"), labels)
    assert not fused_cross_entropy_supported(torch.float64, torch.device("cpu"), labels)
    assert not fused_cross_entropy_supported(
        torch.float32, torch.device("cpu"), torch.zeros(8, dtype=torch.int16)
    )


def test_fused_sums_reduced_and_composed_like_native_ops(monkeypatch):
    # Exercise the wrapper math around the fused sums (reduction, z-loss composition,
    # gradient flow) on any host by feeding it the sums from the torch reference.
    torch.manual_seed(0)
    N, vocab_size = 32, 64
    logits = torch.randn(N, vocab_size)
    labels = torch.randint(0, vocab_size, (N,))
    labels[::4] = -100

    def fake_sums(logits_, labels_, ignore_index):
        x = logits_.float()
        log_z = torch.logsumexp(x, -1)
        valid = labels_ != ignore_index
        t = x.gather(-1, labels_.masked_fill(~valid, 0).unsqueeze(-1)).squeeze(-1)
        return ((log_z - t) * valid).sum(), log_z

    monkeypatch.setattr(_ce_module, "_fused_cross_entropy_sums", fake_sums)
    for reduction in ("sum", "mean"):
        for compute_z_loss in (True, False):
            x = logits.clone().requires_grad_()
            ce, z = cross_entropy_loss(
                x,
                labels,
                reduction=reduction,
                compute_z_loss=compute_z_loss,
                z_loss_multiplier=1e-5,
            )
            (ce if z is None else ce + z).backward()

            x_ref = logits.clone().requires_grad_()
            ce_ref, z_ref = _reference_loss(
                x_ref,
                labels,
                ignore_index=-100,
                reduction=reduction,
                z_loss_multiplier=1e-5,
            )
            (ce_ref if not compute_z_loss else ce_ref + z_ref).backward()

            torch.testing.assert_close(ce, ce_ref)
            if compute_z_loss:
                torch.testing.assert_close(z, z_ref)
            else:
                assert z is None
            torch.testing.assert_close(x.grad, x_ref.grad)


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("with_ignored", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_fused_kernel_values_match_native_ops(reduction, with_ignored, dtype):
    torch.manual_seed(0)
    N, vocab_size = 128, 4097
    logits = torch.randn(N, vocab_size, device="npu", dtype=dtype)
    labels = torch.randint(0, vocab_size, (N,), device="npu")
    if with_ignored:
        labels[::5] = -100

    ce, z = cross_entropy_loss(
        logits, labels, reduction=reduction, compute_z_loss=True, z_loss_multiplier=1e-5
    )
    ce_ref, z_ref = _reference_loss(
        logits, labels, ignore_index=-100, reduction=reduction, z_loss_multiplier=1e-5
    )
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(ce, ce_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(z, z_ref, atol=tol, rtol=tol)


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_kernel_gradients_match_native_ops(reduction, dtype):
    torch.manual_seed(0)
    N, vocab_size = 128, 4097
    logits = torch.randn(N, vocab_size, device="npu", dtype=dtype)
    labels = torch.randint(0, vocab_size, (N,), device="npu")
    labels[::5] = -100

    x = logits.clone().requires_grad_()
    ce, z = cross_entropy_loss(
        x, labels, reduction=reduction, compute_z_loss=True, z_loss_multiplier=1e-5
    )
    (ce + z).backward()

    x_ref = logits.clone().float().requires_grad_()
    ce_ref, z_ref = _reference_loss(
        x_ref, labels, ignore_index=-100, reduction=reduction, z_loss_multiplier=1e-5
    )
    (ce_ref + z_ref).backward()

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(x.grad.float(), x_ref.grad, atol=tol, rtol=tol)
    assert (x.grad[labels == -100] == 0).all()
