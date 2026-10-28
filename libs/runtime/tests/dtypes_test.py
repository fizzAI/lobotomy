import pytest
import torch

from lobotomy.runtime.dtypes import DType


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.bfloat16,
        torch.float16,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ],
)
def test_dtype_round_trip_with_torch(dtype: torch.dtype):
    assert DType.from_pt(dtype).as_pt() == dtype


def test_dtype_from_pt_rejects_unsupported():
    with pytest.raises(NotImplementedError):
        DType.from_pt(torch.int32)


def test_dtype_str_representation_uses_value():
    assert str(DType.bfloat16) == "bfloat16"
    assert DType("float16") is DType.float16
