"""The fused patch cross-entropy: validation on any host, numerics on an NPU."""

import pytest

pytest.importorskip("triton")

import torch

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.kernels.npu import patch_loss
from lobotomy.modeling.kernels.npu.patch_loss import patch_cross_entropy_sums
from lobotomy.modeling.testing import requires_npu

requires_npu_triton = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")


def _torch_patch(logits, targets, ignore_index):
    """The same math in plain torch, as the chunked patch path expresses it."""
    x = logits.float()
    log_z = torch.logsumexp(x, dim=-1)
    valid = targets != ignore_index
    selected = x.gather(-1, targets.masked_fill(~valid, 0))
    ce = ((log_z.unsqueeze(-1) - selected) * valid).sum(-1)
    return ce, log_z


def test_rejects_mismatched_targets():
    with pytest.raises(ValueError, match="shape \\(rows, K\\)"):
        patch_cross_entropy_sums(torch.randn(4, 8), torch.zeros(5, 2, dtype=torch.long))
    with pytest.raises(ValueError, match="shape \\(rows, K\\)"):
        patch_cross_entropy_sums(torch.randn(4, 8), torch.zeros(4, dtype=torch.long))


def test_rejects_empty_patch():
    with pytest.raises(ValueError, match="at least one target"):
        patch_cross_entropy_sums(torch.randn(4, 8), torch.zeros(4, 0, dtype=torch.long))


def test_rejects_unsupported_target_dtype():
    with pytest.raises(ValueError, match="integer dtype"):
        patch_cross_entropy_sums(torch.randn(4, 8), torch.zeros(4, 2, dtype=torch.int16))


@pytest.mark.parametrize("target", [-1, 8, 2**32 + 1])
@pytest.mark.parametrize("compiled", [False, True])
def test_rejects_out_of_bounds_targets_before_launch(target, compiled):
    logits = torch.randn(4, 8)
    targets = torch.tensor([[-100, 2], [3, target], [7, 1], [0, -100]], dtype=torch.long)
    run = (
        torch.compile(patch_cross_entropy_sums, backend="eager", fullgraph=True)
        if compiled
        else patch_cross_entropy_sums
    )
    with pytest.raises(IndexError, match="Target is out of bounds"):
        run(logits, targets)


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("target", [-1, 8, 2**32 + 1])
def test_rejects_out_of_bounds_targets_on_npu(target):
    logits = torch.randn(4, 8, device="npu")
    targets = torch.tensor([[-100, 2], [3, target], [7, 1], [0, -100]], device="npu")
    with pytest.raises(IndexError, match="Target is out of bounds"):
        patch_cross_entropy_sums(logits, targets)


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("k", [1, 6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_ignored", [False, True])
def test_losses_and_log_normalizer_match_torch(k, dtype, with_ignored):
    torch.manual_seed(0)
    rows, vocab = 128, 4097  # a non-power-of-two vocab exercises the masked tail chunk
    logits = torch.randn(rows, vocab, device="npu", dtype=dtype)
    targets = torch.randint(0, vocab, (rows, k), device="npu")
    if with_ignored:
        targets[::5] = -100

    ce, log_z = patch_cross_entropy_sums(logits, targets)
    ce_ref, log_z_ref = _torch_patch(logits, targets, -100)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(ce, ce_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(log_z, log_z_ref, atol=tol, rtol=tol)


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("wide_offsets", [False, True])
def test_gradients_match_torch(dtype, wide_offsets, monkeypatch):
    if wide_offsets:
        monkeypatch.setattr(patch_loss, "_MAX_INT32_ELEMENTS", 0)
    torch.manual_seed(0)
    rows, vocab, k = 128, 4097, 6
    logits = torch.randn(rows, vocab, device="npu", dtype=dtype)
    targets = torch.randint(0, vocab, (rows, k), device="npu")
    targets[::5] = -100
    valid = targets != -100
    # Exercise both outputs: any linear combination of the per-row cross entropy and the
    # log-normalizer must backpropagate the exact gradient of that combination.
    a, b = 0.7, 1e-5

    x = logits.clone().requires_grad_()
    ce, log_z = patch_cross_entropy_sums(x, targets)
    (ce.sum() * a + (log_z.square() * valid.sum(-1)).sum() * b).backward()

    x_ref = logits.clone().float().requires_grad_()
    ce_ref, log_z_ref = _torch_patch(x_ref, targets, -100)
    (ce_ref.sum() * a + (log_z_ref.square() * valid.sum(-1)).sum() * b).backward()

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(x.grad.float(), x_ref.grad, atol=tol, rtol=tol)
    assert (x.grad[(targets == -100).all(-1)] == 0).all()


@requires_npu
@requires_npu_triton
def test_duplicate_targets_are_counted_once_each():
    # A target predicted m times must subtract m * grad_ce at its column.
    torch.manual_seed(0)
    rows, vocab = 64, 512
    logits = torch.randn(rows, vocab, device="npu")
    targets = torch.randint(0, 8, (rows, 6), device="npu")  # tiny target set -> duplicates

    x = logits.clone().requires_grad_()
    ce, log_z = patch_cross_entropy_sums(x, targets)
    (ce.sum() + log_z.sum()).backward()

    x_ref = logits.clone().float().requires_grad_()
    ce_ref, log_z_ref = _torch_patch(x_ref, targets, -100)
    (ce_ref.sum() + log_z_ref.sum()).backward()
    torch.testing.assert_close(x.grad.float(), x_ref.grad, atol=1e-4, rtol=1e-4)


@requires_npu
@requires_npu_triton
@pytest.mark.parametrize("ignore_index", [-100, 0, 512])
def test_fully_ignored_rows_get_zero_gradient(ignore_index):
    torch.manual_seed(0)
    rows, vocab = 64, 512
    logits = torch.randn(rows, vocab, device="npu")
    targets = torch.randint(0, vocab, (rows, 3), device="npu")
    targets[::4] = ignore_index

    x = logits.clone().requires_grad_()
    ce, _ = patch_cross_entropy_sums(x, targets, ignore_index)
    ce.sum().backward()
    ignored = (targets == ignore_index).all(-1)
    assert (x.grad[ignored] == 0).all()
    assert (x.grad[~ignored] != 0).any()


@requires_npu
@requires_npu_triton
def test_is_deterministic():
    torch.manual_seed(0)
    logits = torch.randn(128, 1024, device="npu")
    targets = torch.randint(0, 1024, (128, 6), device="npu")
    targets[::7] = -100

    first = patch_cross_entropy_sums(logits, targets)
    second = patch_cross_entropy_sums(logits, targets)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
