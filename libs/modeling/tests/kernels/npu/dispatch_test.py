"""Check the functional schemas that direct NPU kernel registration relies on."""

import pytest
import torch

from lobotomy.modeling.kernels._triton import has_npu_triton
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.accelerator import resolve

pytestmark = pytest.mark.skipif(not has_npu_triton(), reason="Requires Ascend Triton")


@requires_npu
def test_npu_kernel_schemas():
    from lobotomy.modeling.kernels.npu import eigh, gate_norm, hyper_mix, relu2, rms_norm, rope

    def check(op, *args):
        torch.library.opcheck(op, args, test_utils=("test_schema", "test_faketensor"))

    def values(*shape):
        return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

    x = values(64, 1024)
    for weight in (None, values(1024)):
        check(rms_norm._fused_rms_norm_op, x, 1024, 1e-6, weight)
        check(
            rms_norm._fused_rms_norm_backward_op,
            x,
            weight if weight is not None else x.new_empty(0),
            values(64, 1024),
            torch.empty(64, device="npu", dtype=torch.float32),
            1e-6,
            1024,
            weight is not None,
            True,
        )

    state = values(64, 1792)
    gate_weights = values(8, 1792)
    logits, raw, inv = gate_norm._rms_norm_gate_projection_op(state, gate_weights, 1e-6)
    check(gate_norm._rms_norm_gate_projection_op, state, gate_weights, 1e-6)
    check(
        gate_norm._rms_norm_gate_projection_backward_op,
        state,
        gate_weights,
        logits,
        raw,
        inv,
    )

    tables = torch.randn(2, 1, 64, 1, 128, device="npu")
    check(rope._rotate_heads, values(1, 64, 16, 128), tables[0], tables[1], False)
    check(hyper_mix._stream_update_backward, x, values(64, 4, 1), values(64, 4096), False)
    residual = values(64, 4 * 512)
    projections = values(64, 8)
    read_base = values(4, 1)
    write_base = values(4, 1)
    read_scale = values(1)
    write_scale = values(1)
    check(
        hyper_mix._identity_read_op,
        residual,
        projections,
        read_base,
        write_base,
        read_scale,
        write_scale,
    )
    check(
        hyper_mix._identity_read_backward_op,
        residual,
        projections,
        read_base,
        write_base,
        read_scale,
        write_scale,
        values(64, 512),
        values(64, 4, 1),
        True,
    )
    ihc_residual = values(16, 4 * 128)
    ihc_weights = values(8, 4 * 128)
    check(
        hyper_mix._ascendc_ihc_mix_op,
        ihc_residual,
        ihc_weights,
        read_base,
        write_base,
        read_scale,
        write_scale,
        1e-6,
    )
    check(
        hyper_mix._ascendc_ihc_mix_backward_op,
        ihc_residual,
        ihc_weights,
        values(16, 16),
        torch.empty(16, device="npu", dtype=torch.float32),
        read_base,
        write_base,
        read_scale,
        write_scale,
        values(16, 128),
        values(16, 4, 1),
    )
    covariance = torch.randn(32, 32, device="npu", dtype=torch.float32)
    check(eigh._blocked_jacobi_eigh_op, covariance + covariance.T)
    check(relu2._relu2_forward_op, x)
    check(relu2._relu2_backward_op, x, values(64, 1024))


@requires_npu
def test_compiled_norms_preserve_forward_and_backward():
    from lobotomy.modeling.kernels.npu.rms_norm import fused_rms_norm

    def norms(x, weight):
        y = fused_rms_norm(x, (4096,), 1e-6)
        return fused_rms_norm(y.view(-1, 1024), (1024,), 1e-6, weight)

    x = torch.randn(64, 4096, device="npu", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(1024, device="npu", dtype=x.dtype, requires_grad=True)
    grad = torch.randn_like(x).view(-1, 1024)
    resolve(x.device).configure_compile()

    def run(fn):
        y = fn(x, weight)
        return y, *torch.autograd.grad(y, (x, weight), grad)

    expected = run(norms)
    actual = run(torch.compile(norms, fullgraph=True))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
