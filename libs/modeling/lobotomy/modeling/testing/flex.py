"""Shared pytest fixtures for attention backend testing."""

from importlib import import_module

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from ..nn.attention import backend as backend_module


@pytest.fixture
def flex_math_backend(monkeypatch):
    """Exercise FlexAttention's actual math/autograd dispatch on CPU, without Triton."""
    flex_module = import_module("torch.nn.attention.flex_attention")
    torch.compiler.reset()
    # New PyTorch versions reject CPU backward at the public API boundary. Its
    # math dispatch still provides an independent reference for this wrapper, so the
    # device check it uses is patched out; torch exposes it only as a private hook.
    if hasattr(flex_module, "_validate_device"):
        monkeypatch.setattr(flex_module, "_validate_device", lambda *_: None)
    backend_module._get_flex_program.cache_clear()  # noqa: SLF001
    compile_kernel = backend_module._compile_flex_kernel  # noqa: SLF001
    counters = []

    def compile_counted(fn):
        counter = CompileCounter()
        counters.append(counter)
        return compile_kernel(fn, compiler_backend=counter)

    monkeypatch.setattr(backend_module, "_compile_flex_kernel", compile_counted)
    yield counters
    backend_module._get_flex_program.cache_clear()  # noqa: SLF001
    torch.compiler.reset()
