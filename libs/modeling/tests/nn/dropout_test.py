import pytest
import torch
import torch.nn.functional as F

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.dropout import DropoutConfig, DropoutType, VariancePreservingDropout

# A wide activation makes the empirical moments of a single dropout draw accurate enough to
# compare against the moments of the input, since their sampling error falls as 1/sqrt(size).
WIDTH = 1 << 20


@pytest.mark.parametrize(
    ("name", "p", "expected"),
    [
        pytest.param(DropoutType.standard, 0.0, torch.nn.Identity, id="standard-p0"),
        pytest.param(DropoutType.vpad, 0.0, torch.nn.Identity, id="vpad-p0"),
        pytest.param(DropoutType.standard, 0.1, torch.nn.Dropout, id="standard"),
        pytest.param(DropoutType.vpad, 0.1, VariancePreservingDropout, id="vpad"),
    ],
)
def test_dropout_config_builds_expected_module(name, p, expected):
    module = DropoutConfig(name=name, p=p).build()
    assert type(module) is expected
    if p > 0.0:
        assert module.p == p


@pytest.mark.parametrize("p", [-0.5, 1.0, 2.0])
def test_dropout_config_rejects_invalid_probability(p):
    with pytest.raises(OLMoConfigurationError):
        DropoutConfig(p=p)


def test_vpad_is_identity_at_eval_and_at_zero_probability():
    x = torch.randn(4, 256)
    vpad = VariancePreservingDropout(0.5).eval()
    torch.testing.assert_close(vpad(x), x)
    vpad.train()
    torch.testing.assert_close(VariancePreservingDropout(0.0)(x), x)


def test_vpad_is_reproducible_from_the_seed():
    x = torch.randn(4, 256)
    vpad = VariancePreservingDropout(0.2).train()
    torch.manual_seed(7)
    first = vpad(x)
    torch.manual_seed(7)
    torch.testing.assert_close(vpad(x), first)


@pytest.mark.parametrize(
    ("mean", "std"),
    [
        pytest.param(0.0, 1.0, id="centered"),
        pytest.param(1.0, 1.0, id="offset"),
        pytest.param(5.0, 0.5, id="offset-and-narrow"),
    ],
)
def test_vpad_preserves_the_moments_of_a_non_centered_activation(mean, std):
    x = torch.randn(2, WIDTH, dtype=torch.float64) * std + mean
    out = VariancePreservingDropout(0.3)(x)
    torch.testing.assert_close(out.mean(-1), x.mean(-1), rtol=0.0, atol=0.01 * std)
    torch.testing.assert_close(
        out.var(-1, unbiased=False), x.var(-1, unbiased=False), rtol=0.02, atol=0.0
    )


def test_vpad_is_more_variance_preserving_than_inverted_dropout():
    p = 0.3
    x = torch.randn(2, WIDTH, dtype=torch.float64) + 2.0
    reference = x.var(-1, unbiased=False)
    vpad_error = (VariancePreservingDropout(p)(x).var(-1, unbiased=False) - reference).abs()
    standard_error = (F.dropout(x, p, True).var(-1, unbiased=False) - reference).abs()
    assert (standard_error > 10 * vpad_error).all()


def test_vpad_keeps_the_input_dtype():
    x = torch.randn(4, 8192, dtype=torch.bfloat16) + 8.0
    out = VariancePreservingDropout(0.2)(x)
    assert out.dtype is torch.bfloat16
    torch.testing.assert_close(out.float().mean(-1), x.float().mean(-1), rtol=0.0, atol=0.05)
    torch.testing.assert_close(
        out.float().var(-1, unbiased=False), x.float().var(-1, unbiased=False), rtol=0.1, atol=0.0
    )


def test_vpad_masks_each_position_independently():
    width = 1024
    x = torch.randn(2, 8, width)
    out = VariancePreservingDropout(0.5)(x)
    # Dropped coordinates all collapse onto the token's shift, so the number of distinct
    # values in a token counts the coordinates that kept their own value.
    kept = torch.tensor([row.unique().numel() - 1 for row in out.reshape(-1, width).float()])
    assert ((kept > 0.35 * width) & (kept < 0.65 * width)).all()
    assert kept.unique().numel() > 1


def test_vpad_backward_reaches_the_input():
    x = torch.randn(4, 256, requires_grad=True)
    assert x.grad is None
    VariancePreservingDropout(0.3)(x).sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0.0


def test_vpad_zero_variance_token_keeps_a_finite_gradient():
    # A token whose coordinates are all equal makes the variance zero, where the derivative of
    # sqrt diverges. Without the variance floor this poisons every other token through nan.
    x = torch.randn(2, 64) + 2.0
    x[1] = 3.0
    x.requires_grad_(True)
    VariancePreservingDropout(0.3)(x).sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_vpad_detaches_the_shift_by_default():
    def gradient(**kwargs) -> torch.Tensor:
        x = torch.randn(2, 1024) + 2.0
        x.requires_grad_(True)
        torch.manual_seed(0)
        VariancePreservingDropout(0.3, **kwargs)(x).sum().backward()
        assert x.grad is not None
        return x.grad

    assert VariancePreservingDropout(0.3).detach_beta
    detached, attached = gradient(), gradient(detach_beta=False)
    assert torch.isfinite(detached).all()
    assert torch.isfinite(attached).all()
    assert not torch.allclose(detached, attached)
