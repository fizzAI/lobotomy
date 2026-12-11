"""The fused cross-entropy sums: validation on any host, numerics on an NPU."""

import pytest

pytest.importorskip("triton")

import torch

from lobotomy.modeling.kernels.cross_entropy import cross_entropy_sums
from lobotomy.modeling.testing import requires_npu


def _torch_sums(logits, labels, ignore_index):
    """The same math in plain torch, as the chunked patch path expresses it."""
    x = logits.float()
    log_z = torch.logsumexp(x, dim=-1)
    valid = labels != ignore_index
    t = x.gather(-1, labels.masked_fill(~valid, 0).unsqueeze(-1)).squeeze(-1)
    return ((log_z - t) * valid).sum(), log_z


def test_rejects_non_2d_logits():
    with pytest.raises(ValueError, match="expected 2D logits"):
        cross_entropy_sums(torch.randn(4, 8, 8), torch.zeros(4, dtype=torch.long))


def test_rejects_mismatched_labels():
    with pytest.raises(ValueError, match="labels must have shape"):
        cross_entropy_sums(torch.randn(4, 8), torch.zeros(5, dtype=torch.long))


def test_rejects_non_contiguous_inputs():
    with pytest.raises(ValueError, match="contiguous"):
        cross_entropy_sums(torch.randn(4, 16).t(), torch.zeros(16, dtype=torch.long))


def test_rejects_unsupported_dtypes():
    with pytest.raises(ValueError, match="logits dtype"):
        cross_entropy_sums(torch.randn(4, 8, dtype=torch.float64), torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError, match="labels dtype"):
        cross_entropy_sums(torch.randn(4, 8), torch.zeros(4, dtype=torch.int16))


@requires_npu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_ignored", [False, True])
def test_sums_and_log_normalizer_match_torch(dtype, with_ignored):
    torch.manual_seed(0)
    rows, vocab = 128, 4097  # a non-power-of-two vocab exercises the masked tail chunk
    logits = torch.randn(rows, vocab, device="npu", dtype=dtype)
    labels = torch.randint(0, vocab, (rows,), device="npu")
    if with_ignored:
        labels[::5] = -100

    ce, log_z = cross_entropy_sums(logits, labels)
    ce_ref, log_z_ref = _torch_sums(logits, labels, -100)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(ce, ce_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(log_z, log_z_ref, atol=tol, rtol=tol)


@requires_npu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gradients_match_torch(dtype):
    torch.manual_seed(0)
    rows, vocab = 128, 4097
    logits = torch.randn(rows, vocab, device="npu", dtype=dtype)
    labels = torch.randint(0, vocab, (rows,), device="npu")
    labels[::5] = -100
    valid = labels != -100
    # Exercise both outputs: any linear combination of the cross-entropy sum and the
    # log-normalizer must backpropagate the exact gradient of that combination.
    a, b = 0.7, 1e-5

    x = logits.clone().requires_grad_()
    ce, log_z = cross_entropy_sums(x, labels)
    (ce * a + (log_z.square() * valid).sum() * b).backward()

    x_ref = logits.clone().float().requires_grad_()
    ce_ref, log_z_ref = _torch_sums(x_ref, labels, -100)
    (ce_ref * a + (log_z_ref.square() * valid).sum() * b).backward()

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(x.grad.float(), x_ref.grad, atol=tol, rtol=tol)
    assert (x.grad[labels == -100] == 0).all()


@requires_npu
def test_ignored_rows_get_zero_gradient():
    torch.manual_seed(0)
    rows, vocab = 64, 512
    logits = torch.randn(rows, vocab, device="npu")
    labels = torch.randint(0, vocab, (rows,), device="npu")
    labels[::4] = -100

    x = logits.clone().requires_grad_()
    ce, _ = cross_entropy_sums(x, labels)
    ce.backward()
    assert (x.grad[labels == -100] == 0).all()
    assert (x.grad[labels != -100] != 0).any()


@requires_npu
def test_is_deterministic():
    torch.manual_seed(0)
    logits = torch.randn(128, 1024, device="npu")
    labels = torch.randint(0, 1024, (128,), device="npu")
    labels[::7] = -100

    first = cross_entropy_sums(logits, labels)
    second = cross_entropy_sums(logits, labels)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
