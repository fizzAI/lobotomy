import pytest
import torch

from lobotomy.runtime import accelerator as accelerator_module
from lobotomy.runtime.accelerator import (
    Accelerator,
    GenericAccelerator,
    MemoryStats,
    register,
    registered,
    resolve,
)


def test_the_devices_torch_ships_with_are_registered():
    assert {"cpu", "cuda", "mps"} <= set(registered())


def test_cpu_is_always_available():
    assert resolve("cpu").is_available() is True


def test_resolve_accepts_a_device_a_string_or_an_index():
    cpu = resolve("cpu")
    assert resolve(torch.device("cpu")) is cpu
    assert resolve("cuda") is resolve("cuda:1")


def test_resolve_without_a_device_returns_an_available_accelerator():
    assert resolve().is_available() is True


def test_unregistered_device_types_resolve_to_the_generic_accelerator():
    """A device nobody wrote code for still runs; it just reports nothing optional."""
    generic = resolve("privateuseone")

    assert isinstance(generic, GenericAccelerator)
    assert generic.device_type == "privateuseone"
    assert generic.dist_backend is None
    assert generic.supports_compile is False
    assert generic.supports_graph_capture is False
    assert generic.supports_streams is False
    assert generic.supports_sync_debug is False
    assert generic.supports_triton_kernels is False
    assert generic.supports_compiled_attention_lse is False
    assert generic.supports_reduced_precision is False


def test_generic_accelerator_operations_are_harmless():
    generic = resolve("privateuseone")

    generic.synchronize()
    generic.empty_cache()
    generic.set_rng_state(None)
    generic.set_sync_debug_mode(0)
    assert generic.memory_stats() == MemoryStats()
    assert generic.memory_stats().as_gib() == {}
    assert generic.allocation_counters() == {}
    assert generic.compute_capability() is None
    assert generic.shared_memory_per_block() is None
    assert generic.rng_version() is None
    assert generic.fork_rng_devices() == []


def test_memory_stats_as_gib_skips_counters_the_device_cannot_report():
    stats = MemoryStats(allocated_bytes=1024**3, peak_reserved_bytes=2 * 1024**3)

    assert stats.as_gib() == {"allocated": 1.0, "peak_reserved": 2.0}


def test_sync_debug_mode_is_a_no_op_where_unsupported(monkeypatch):
    generic = resolve("privateuseone")
    monkeypatch.setattr(
        GenericAccelerator,
        "_sync_debug_mode",
        lambda self, mode: (_ for _ in ()).throw(AssertionError("must not be entered")),
    )

    with generic.sync_debug_mode(0):
        pass


def test_a_device_without_a_torch_module_keeps_running():
    """An extension package registers ``torch.<type>`` only once it is imported."""
    generic = resolve("privateuseone")

    assert generic.module is not None
    generic.synchronize()
    assert generic.device_count() == 1


def test_peak_flops_is_only_known_for_recognised_devices():
    assert resolve("cpu").peak_flops_per_second(reduced_precision=True) is None
    assert resolve("mps").peak_flops_per_second(reduced_precision=True) is None
    assert resolve("cpu").peak_flops_per_second(reduced_precision=False) is None


def test_peak_flops_table_halves_the_sparsity_figures():
    from lobotomy.runtime.accelerator import _nvidia_peak_bf16_flops

    assert _nvidia_peak_bf16_flops("NVIDIA H100 SXM") == int(1979e12)
    assert _nvidia_peak_bf16_flops("NVIDIA H100 NVL") == int(1671e12)
    assert _nvidia_peak_bf16_flops("NVIDIA GeForce RTX 5090") == int(209.6e12)
    assert _nvidia_peak_bf16_flops("Some Unreleased Part") is None


def test_register_rejects_the_fallback():
    with pytest.raises(TypeError, match="fallback"):

        @register
        class _Fallback(GenericAccelerator):
            device_type = "privateuseone"

            def is_available(self):
                return False


def test_register_replaces_resolution_for_that_device_type(monkeypatch):
    registry = dict(accelerator_module._ACCELERATORS)
    monkeypatch.setattr(accelerator_module, "_ACCELERATORS", registry)

    @register
    class _Test(Accelerator):
        device_type = "privateuseone"
        supports_compile = True

        def is_available(self):
            return True

    assert resolve("privateuseone").supports_compile is True
    assert "privateuseone" in registered()
