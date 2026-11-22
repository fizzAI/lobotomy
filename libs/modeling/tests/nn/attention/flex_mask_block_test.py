import pytest
import torch

from lobotomy.modeling.nn.attention import AttentionBackendName

# Compiles real FlexAttention kernels (Inductor/Triton) for each mask configuration.
pytestmark = pytest.mark.cpu_intensive


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("packed", [False, True])
def test_small_window_blocks_match_default(packed):
    torch.manual_seed(4)
    options = {"head_dim": 32, "n_heads": 8, "n_kv_heads": 2, "window_size": (127, 0)}
    actual_backend = AttentionBackendName.flex.build(**options)
    reference_backend = AttentionBackendName.flex.build(**options)
    actual_backend._mask_block_size = lambda device: (64, 64)
    reference_backend._mask_block_size = lambda device: (128, 128)
    q = torch.randn(2, 160, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 160, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    sink = torch.randn(8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    boundaries = (
        torch.tensor([0, 73, 160, 235, 320], device="cuda", dtype=torch.int32) if packed else None
    )
    inputs = (q, k, v, sink)
    ref_inputs = tuple(value.detach().clone().requires_grad_() for value in inputs)
    actual = actual_backend((q, k, v), sink_bias=sink, cu_doc_lens=boundaries)
    expected = reference_backend(ref_inputs[:3], sink_bias=ref_inputs[3], cu_doc_lens=boundaries)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    expected_grads = torch.autograd.grad(expected, ref_inputs, grad)
    for got, want in zip((actual, *actual_grads), (expected, *expected_grads), strict=False):
        torch.testing.assert_close(got, want, atol=0.025, rtol=0.04)
