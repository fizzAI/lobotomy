import pytest
import torch

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.nn.rope import RotaryEmbedding
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.accelerator import resolve

pytestmark = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")


@requires_npu
@pytest.mark.parametrize("compiled", [False, True])
def test_rotary_embedding_matches_fp32(compiled, monkeypatch):
    def unexpected_fallback(*args):
        pytest.fail("Expected the fused Ascend rotation")

    torch.manual_seed(0)
    module = RotaryEmbedding(head_size=128)
    # Distinct halves check the transpose in backward, and an offset checks
    # that the same slice of the tables is used for each batch element.
    sin, cos = (torch.randn(35, 128, device="npu") for _ in range(2))
    inputs = tuple(
        torch.randn(2, 32, heads, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
        for heads in (16, 2)
    )
    grads = tuple(
        torch.randn(32, 2, x.size(2), 128, device=x.device, dtype=x.dtype).transpose(0, 1)
        for x in inputs
    )
    monkeypatch.setattr(module, "_rotate_half", unexpected_fallback)
    if compiled:
        resolve(inputs[0].device).configure_compile()
        module = torch.compile(module, fullgraph=True)

    actual = module(*inputs, head_first=False, start_pos=3, pos_sin=sin, pos_cos=cos)

    def reference(x):
        # Share the cast so both gradient contributions sum before BF16 rounding.
        fp32 = x.float()
        left, right = fp32.chunk(2, dim=-1)
        rotated = torch.cat((-right, left), dim=-1)
        return (fp32 * cos[3:, None, :] + rotated * sin[3:, None, :]).to(x.dtype)

    expected = tuple(reference(x) for x in inputs)
    actual_grad = torch.autograd.grad(actual, inputs, grads)
    expected_grad = torch.autograd.grad(expected, inputs, grads)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)


@requires_npu
def test_fused_rope_declines_unsupported_layouts_and_trainable_tables():
    from lobotomy.modeling.kernels.npu.rope import try_fused_rope

    x = torch.randn(2, 32, 16, 128, device="npu", dtype=torch.bfloat16)
    sin, cos = (torch.randn(1, 32, 1, 128, device="npu") for _ in range(2))
    assert try_fused_rope(x[:1, :-1], sin[:, :-1], cos[:, :-1]) is None
    assert try_fused_rope(x, sin[..., :64], cos[..., :64]) is None
    assert try_fused_rope(x, sin.expand(2, -1, -1, -1), cos) is None
    assert try_fused_rope(x, sin.requires_grad_(), cos) is None
    # Batch*seq must be divisible by the per-head-count token block size (16 for 8 heads, 32 for 4).
    assert (
        try_fused_rope(
            torch.randn(1, 8, 8, 128, device="npu", dtype=torch.bfloat16),
            torch.randn(1, 8, 1, 128, device="npu"),
            torch.randn(1, 8, 1, 128, device="npu"),
        )
        is None
    )
    assert (
        try_fused_rope(
            torch.randn(1, 16, 4, 128, device="npu", dtype=torch.bfloat16),
            torch.randn(1, 16, 1, 128, device="npu"),
            torch.randn(1, 16, 1, 128, device="npu"),
        )
        is None
    )
