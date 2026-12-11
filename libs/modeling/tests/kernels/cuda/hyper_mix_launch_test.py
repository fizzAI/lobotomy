"""Launch-config sizing for the VHA expansion backward kernel (no CUDA required)."""

import pytest

pytest.importorskip("triton")

from lobotomy.modeling.kernels.cuda.hyper_mix import _expand_backward_num_stages

# Opt-in shared memory per block: H100 227KB, A100 163KB, Ada (4090/L40S) 99KB.
H100, A100, ADA = 232448, 166912, 101376


@pytest.mark.parametrize(
    ("limit", "itemsize", "expected"),
    [
        (H100, 2, 3),  # bf16 keeps the default pipelining on H100
        (A100, 2, 3),
        (ADA, 2, 1),  # bf16 at head_dim 128 must drop stages on Ada
        (ADA, 4, 1),  # fp32 fits only a single stage
        (H100, 4, 2),
    ],
)
def test_stage_count_fits_device(limit, itemsize, expected):
    assert _expand_backward_num_stages(limit, itemsize, 32, 128) == expected


def test_stage_count_small_head_dim_keeps_default():
    # head_dim 32 tiles are small enough for three stages everywhere.
    assert _expand_backward_num_stages(ADA, 4, 32, 32) == 3


def test_stage_count_never_zero():
    assert _expand_backward_num_stages(1, 4, 32, 256) == 1
