"""Capability flags gate the parallel strategies a model class does not implement.

`parallelize_model` used to recognise a specific model class and hard-code its limits.
These tests pin the replacement contract: a model class declares `supports_*` and is
rejected before any strategy is applied.
"""

import pytest
from torch import nn

from lobotomy.modeling.nn.transformer.parallel import reject_unsupported_parallelism


def check(model, **kwargs) -> None:
    defaults = {
        "tp_config": None,
        "cp_config": None,
        "ep_config": None,
        "pp_enabled": False,
        "float8_config": None,
    }
    reject_unsupported_parallelism(model, **{**defaults, **kwargs})


class Restricted(nn.Module):
    supports_tensor_parallel = False
    supports_pipeline_parallel = False
    supports_float8 = False


class Permissive(nn.Module):
    pass


def test_a_model_without_the_flag_accepts_every_strategy():
    check(Permissive(), tp_config=object(), pp_enabled=True)


def test_declared_unsupported_strategies_are_rejected():
    with pytest.raises(ValueError, match="Restricted does not support tensor parallel"):
        check(Restricted(), tp_config=object())
    with pytest.raises(ValueError, match="Restricted does not support pipeline parallel"):
        check(Restricted(), pp_enabled=True)


def test_declared_supported_strategies_still_pass():
    check(Restricted(), cp_config=object(), ep_config=object())


def test_every_part_of_a_model_list_is_checked():
    with pytest.raises(ValueError, match="Restricted does not support tensor parallel"):
        check([Permissive(), Restricted()], tp_config=object())


def test_float8_is_only_rejected_when_enabled():
    class Float8Config:
        def __init__(self, enabled: bool):
            self.enabled = enabled

    check(Restricted(), float8_config=Float8Config(False))
    with pytest.raises(ValueError, match="does not support float8"):
        check(Restricted(), float8_config=Float8Config(True))


def test_transformer_declares_every_strategy():
    from lobotomy.modeling.nn.transformer import Transformer

    for capability in (
        "tensor_parallel",
        "context_parallel",
        "expert_parallel",
        "pipeline_parallel",
        "float8",
        "patch_training",
        "matrix_optim",
    ):
        assert getattr(Transformer, f"supports_{capability}") is True


def test_bare_module_declares_no_capability():
    assert not hasattr(nn.Module, "supports_tensor_parallel")
