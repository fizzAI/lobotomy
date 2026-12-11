import logging
import os

import pytest
import torch

from lobotomy.modeling.nn.attention import flash_attn_api, flash_linear_attn_api
from lobotomy.runtime import accelerator as accelerator_module
from lobotomy.runtime.accelerator import resolve

log = logging.getLogger(__name__)

#: Tolerances for comparing a bfloat16 result against a full-precision reference.
BF16_RTOL = 1e-5
BF16_ATOL = 5e-3

HF_TOKEN = os.environ.get("HF_TOKEN")

# Device facts come from the accelerator layer, which is the one place that knows how to
# ask a given device type anything. ``has_cuda`` is deliberately narrow: the kernel
# packages most device tests exercise are CUDA-only, so an accelerator that cannot run
# them must skip rather than fail.
_cuda = resolve("cuda")
_mps = resolve("mps")
_npu = resolve("npu")

has_cuda = _cuda.is_available()
has_multiple_gpus = has_cuda and _cuda.device_count() > 1
has_mps = _mps.is_available()
has_npu = _npu.is_available()
_capability = _cuda.compute_capability() if has_cuda else None
compute_capability = _capability[0] if _capability is not None else None
has_flash_attn_2 = flash_attn_api.has_flash_attn_2()
has_flash_attn_3 = flash_attn_api.has_flash_attn_3()
has_flash_attn_4 = flash_attn_api.has_flash_attn_4()
has_fla = flash_linear_attn_api.has_fla()
has_torchao = False
has_grouped_gemm = False
has_te = False
has_quack = False


try:
    import torchao

    has_torchao = True
    del torchao
except ModuleNotFoundError:
    pass

try:
    import grouped_gemm  # type: ignore[missing-import]

    has_grouped_gemm = True
    del grouped_gemm
except ModuleNotFoundError:
    pass

try:
    import transformer_engine.pytorch  # type: ignore[missing-import]

    has_te = True
    del transformer_engine
except ImportError:
    pass


try:
    import quack  # type: ignore[missing-import]

    has_quack = True
    del quack
except ImportError:
    pass


#: Marks for a test that needs CUDA specifically, not merely some accelerator.
GPU_MARKS = (pytest.mark.gpu, pytest.mark.skipif(not has_cuda, reason="Requires a GPU"))


def requires_gpu(func):
    for mark in GPU_MARKS:
        func = mark(func)
    return func


MULTI_GPU_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(not has_multiple_gpus, reason="Requires multiple GPUs"),
)


def requires_multi_gpu(func):
    for mark in MULTI_GPU_MARKS:
        func = mark(func)
    return func


def requires_compute_capability(min_cc: int):
    def decorator(func):
        return pytest.mark.skipif(
            compute_capability is None or compute_capability < min_cc,
            reason=f"Requires compute capability >={min_cc}, device has {compute_capability=}",
        )(func)

    return decorator


FLASH_2_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(not has_flash_attn_2, reason="Requires flash-attn 2"),
)


def requires_flash_attn_2(func):
    for mark in FLASH_2_MARKS:
        func = mark(func)
    return func


FLASH_3_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(not has_flash_attn_3, reason="Requires flash-attn 3"),
)


def requires_flash_attn_3(func):
    for mark in FLASH_3_MARKS:
        func = mark(func)
    return func


FLASH_4_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(not has_flash_attn_4, reason="Requires flash-attn 4"),
)


def requires_flash_attn_4(func):
    for mark in FLASH_4_MARKS:
        func = mark(func)
    return func


FLA_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(not has_fla, reason="Requires flash-linear-attention (fla)"),
)


def requires_fla(func):
    for mark in FLA_MARKS:
        func = mark(func)
    return func


GROUPED_GEMM_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(not has_grouped_gemm, reason="Requires grouped_gemm"),
)


def requires_grouped_gemm(func):
    for mark in GROUPED_GEMM_MARKS:
        func = mark(func)
    return func


TE_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(not has_te, reason="Requires Transformer Engine"),
)


def requires_te(func):
    for mark in TE_MARKS:
        func = mark(func)
    return func


QUACK_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(not has_quack, reason="Requires Quack"),
)


def requires_quack(func):
    for mark in QUACK_MARKS:
        func = mark(func)
    return func


# MPS is a GPU, and tests parametrized over it are as slow and as memory-hungry as the
# CUDA ones. Marking them ``gpu`` is what makes ``-m "not gpu"`` a CPU-only lane on Apple
# Silicon rather than a filter that quietly leaves most of the device work in.
MPS_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(not has_mps, reason="Requires MPS"),
)


def requires_mps(func):
    for mark in MPS_MARKS:
        func = mark(func)
    return func


def _device_parametrization(device_type: str):
    """Parametrize over one registered accelerator, skipped when it is not present.

    Built from the accelerator registry rather than a fixed list, so a device type that
    gets registered later is exercised by every test parametrized this way. Any device
    other than the CPU is device work, so it carries the ``gpu`` marker and stays out of
    the CPU-only lane.
    """
    if device_type == "cpu":
        return pytest.param(torch.device("cpu"), id="device=CPU")
    accelerator = resolve(device_type)
    try:
        device = accelerator.default_device()
    except RuntimeError:
        # Torch cannot name this device type in this installation, so the parameter exists
        # only to be skipped. Give it a device every test can parse; the skip is what
        # keeps it from running.
        device = torch.device("cpu")
    return pytest.param(
        device,
        id=f"device={device_type.upper()}",
        marks=(
            pytest.mark.gpu,
            pytest.mark.skipif(
                not accelerator.is_available(),
                reason=f"Requires {device_type.upper()}",
            ),
        ),
    )


# Tests that exercise the Ascend kernels specifically. The ``gpu`` marker keeps them out
# of the CPU-only lane like every other device test, and ``npu`` makes ``-m npu`` a way to
# run just them.
NPU_MARKS = (
    pytest.mark.gpu,
    pytest.mark.npu,
    pytest.mark.skipif(not has_npu, reason="Requires an Ascend NPU"),
)


def requires_npu(func):
    for mark in NPU_MARKS:
        func = mark(func)
    return func


requires_hf_token = pytest.mark.skipif(
    HF_TOKEN is None,
    reason="HF_TOKEN environment variable not set - required for accessing gated models",
)


INIT_DEVICES = [pytest.param(torch.device("meta"), id="device=meta")] + [
    _device_parametrization(device_type) for device_type in sorted(accelerator_module.registered())
]

DEVICES = [
    _device_parametrization(device_type) for device_type in sorted(accelerator_module.registered())
]


BACKENDS = [
    pytest.param("gloo", id="backend=GLOO"),
    pytest.param(
        "cuda:nccl,cpu:gloo",
        id="backend=NCCL",
        marks=MULTI_GPU_MARKS,
    ),
]

LOW_PRECISION_DTYPES = [
    pytest.param(torch.float16, id="dtype=float16"),
    pytest.param(
        torch.bfloat16,
        id="dtype=bfloat16",
        marks=GPU_MARKS,
    ),
]
