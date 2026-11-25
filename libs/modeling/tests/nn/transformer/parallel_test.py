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
        "float8_config": None,
    }
    reject_unsupported_parallelism(model, **{**defaults, **kwargs})


class Restricted(nn.Module):
    supports_float8 = False


class Permissive(nn.Module):
    pass


def test_a_model_without_the_flag_accepts_float8():
    check(Permissive(), float8_config=type("Float8Config", (), {"enabled": True})())


def test_declared_unsupported_float8_is_rejected():
    with pytest.raises(ValueError, match="Restricted does not support float8"):
        check(Restricted(), float8_config=type("Float8Config", (), {"enabled": True})())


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
        "float8",
        "patch_training",
        "matrix_optim",
    ):
        assert getattr(Transformer, f"supports_{capability}") is True


def test_bare_module_declares_no_capability():
    assert not hasattr(nn.Module, "supports_float8")
