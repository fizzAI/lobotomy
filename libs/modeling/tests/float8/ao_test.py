import importlib.util

import pytest
import torch
from torch import nn

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.float8 import Float8Config
from lobotomy.modeling.float8.ao import (
    AOCastConfig,
    AOFloat8LinearConfig,
    AOKernelPreference,
    AOMXFP8LinearConfig,
    AOScaleCalculationMode,
    AOScalingType,
)


def has_torchao() -> bool:
    return importlib.util.find_spec("torchao") is not None


requires_torchao = pytest.mark.skipif(not has_torchao(), reason="Requires torchao")


@pytest.fixture
def blackwell(monkeypatch):
    """Pretend the Blackwell MXFP8 kernels are present so conversions run without them."""
    monkeypatch.setattr("lobotomy.modeling.float8._mxfp8_unavailable_reasons", list)


@requires_torchao
def test_ao_float8_linear_config():
    from torchao.float8.config import Float8LinearConfig, ScalingType

    assert isinstance(AOFloat8LinearConfig().to_ao_type(), Float8LinearConfig)
    assert AOFloat8LinearConfig(emulate=True).to_ao_type().emulate
    assert AOFloat8LinearConfig(pad_inner_dim=True).to_ao_type().pad_inner_dim

    # torchao requires both operands of every GEMM to agree on scaled or unscaled casts.
    disabled = AOCastConfig(scaling_type=AOScalingType.disabled)
    float8_config = AOFloat8LinearConfig(
        cast_config_input=disabled,
        cast_config_weight=disabled,
        cast_config_grad_output=disabled,
    ).to_ao_type()
    assert float8_config.cast_config_input.scaling_type == ScalingType.DISABLED

    recommended = AOFloat8LinearConfig.recommended()
    assert recommended.enable_fsdp_float8_all_gather
    assert recommended.round_scales_to_power_of_2


def test_mxfp8_config_defaults_and_validation():
    config = AOMXFP8LinearConfig()
    assert config.kernel_preference is AOKernelPreference.auto
    assert config.scale_calculation_mode is AOScaleCalculationMode.rceil
    assert not config.wgrad_with_hp

    with pytest.raises(OLMoConfigurationError, match="'floor' or 'rceil'"):
        AOMXFP8LinearConfig(scale_calculation_mode=AOScaleCalculationMode.even)


def test_mxfp8_is_exclusive_with_float8_configs():
    with pytest.raises(OLMoConfigurationError, match="mutually exclusive"):
        Float8Config(ao=AOFloat8LinearConfig(), ao_mxfp8=AOMXFP8LinearConfig())


def test_disabled_float8_config_is_a_no_op():
    model = nn.Sequential(nn.Linear(64, 64))
    Float8Config(ao_mxfp8=AOMXFP8LinearConfig(), enabled=False).apply_float8_linear(model)
    assert isinstance(model[0], nn.Linear)


@requires_torchao
def test_mxfp8_rejects_unavailable_kernels():
    from lobotomy.modeling import float8

    if not float8._mxfp8_unavailable_reasons():
        pytest.skip("the Blackwell MXFP8 kernels are available in this environment")

    with pytest.raises(RuntimeError, match="emulated") as error:
        Float8Config(ao_mxfp8=AOMXFP8LinearConfig()).apply_float8_linear(
            nn.Sequential(nn.Linear(64, 64).to(torch.bfloat16))
        )
    assert "cannot use the Blackwell kernels" in str(error.value)


@requires_torchao
def test_mxfp8_emulated_forward_and_backward():
    model = nn.Sequential(nn.Linear(64, 96))
    Float8Config(
        ao_mxfp8=AOMXFP8LinearConfig(kernel_preference=AOKernelPreference.emulated)
    ).apply_float8_linear(model)

    # The emulated dim1 cast needs every GEMM dimension, including the batch, in
    # 32-element blocks. Training microbatches count tokens and are far larger.
    model(torch.randn(32, 64)).sum().backward()

    assert model[0].weight.grad is not None
    assert model[0].weight.grad.shape == (96, 64)


@requires_torchao
def test_mxfp8_linear_conversion(blackwell):
    from torchao.prototype.moe_training.mxfp8_linear import MXFP8Linear

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.eligible = nn.Linear(64, 96)
            self.narrow = nn.Linear(64, 48)
            self.ignored = nn.Linear(64, 64)
            self.nested = nn.Sequential(nn.Linear(64, 128))

    model = Model().to(torch.bfloat16)
    weights = dict(model.named_parameters())

    Float8Config(
        ao_mxfp8=AOMXFP8LinearConfig(wgrad_with_hp=True),
        modules_to_ignore=["ignored"],
    ).apply_float8_linear(model, modules_to_ignore={"ignored"})

    assert isinstance(model.eligible, MXFP8Linear)
    assert model.eligible.wgrad_with_hp
    # Dimensions must be divisible by the 32-element MX block size.
    assert not isinstance(model.narrow, MXFP8Linear)
    assert not isinstance(model.ignored, MXFP8Linear)
    assert isinstance(model.nested[0], MXFP8Linear)
    # The conversion reuses the original parameters.
    for name, parameter in model.named_parameters():
        assert parameter is weights[name]


@requires_torchao
def test_mxfp8_linear_rejects_float32_parameters(blackwell):
    from torchao.quantization.quantize_.common import KernelPreference

    model = nn.Sequential(nn.Linear(64, 64))

    with pytest.raises(OLMoConfigurationError, match="BF16 parameters"):
        Float8Config(ao_mxfp8=AOMXFP8LinearConfig()).apply_float8_linear(model)

    # Emulated kernels accept high precision parameters and need no SM100 GPU.
    Float8Config(
        ao_mxfp8=AOMXFP8LinearConfig(kernel_preference=AOKernelPreference.emulated)
    ).apply_float8_linear(model)
    assert model[0].kernel_preference is KernelPreference.EMULATED
