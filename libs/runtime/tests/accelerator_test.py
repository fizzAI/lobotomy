import importlib.util
import os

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
    generic = resolve("meta")

    assert isinstance(generic, GenericAccelerator)
    assert generic.device_type == "meta"
    assert generic.dist_backend is None
    assert generic.supports_compile is False
    assert generic.supports_graph_capture is False
    assert generic.supports_streams is False
    assert generic.supports_sync_debug is False
    assert generic.supports_triton_kernels is False
    assert generic.supports_compiled_attention_lse is False
    assert generic.supports_reduced_precision is False


def test_generic_accelerator_operations_are_harmless():
    generic = resolve("meta")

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
    generic = resolve("meta")
    monkeypatch.setattr(
        GenericAccelerator,
        "_sync_debug_mode",
        lambda self, mode: (_ for _ in ()).throw(AssertionError("must not be entered")),
    )

    with generic.sync_debug_mode(0):
        pass


def test_a_device_without_a_torch_module_keeps_running():
    """An extension package registers ``torch.<type>`` only once it is imported."""
    generic = resolve("meta")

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


class _FakeNPUModule:
    """The parts of ``torch.npu`` the accelerator reads, without a device."""

    def __init__(self, *, available: bool = True):
        self._available = available
        self.seeded = None

    def is_available(self) -> bool:
        return self._available

    def device_count(self) -> int:
        return 1

    def get_device_name(self, device=None) -> str:
        return "Ascend910B3"

    def memory_allocated(self, device=None) -> int:
        return 2 * 1024**3

    def memory_reserved(self, device=None) -> int:
        return 4 * 1024**3

    def max_memory_allocated(self, device=None) -> int:
        return 3 * 1024**3

    def max_memory_reserved(self, device=None) -> int:
        return 5 * 1024**3

    def memory_stats(self, device=None) -> dict:
        return {
            "inactive_split_bytes.all.current": 1024**3,
            "num_alloc_retries": 2,
            "num_ooms": 1,
        }

    def current_device(self) -> int:
        return 0

    def is_initialized(self) -> bool:
        return False


def _disable_other_accelerators(monkeypatch):
    """Make discovery deterministic on a machine that has one of the built-in devices."""
    for device_type in ("cuda", "mps"):
        monkeypatch.setattr(type(resolve(device_type)), "is_available", lambda self: False)


def test_npu_reports_unavailable_when_the_package_is_not_installed():
    npu = resolve("npu")

    assert npu.device_type == "npu"
    assert npu.dist_backend == "hccl"
    assert npu.supports_streams is True
    assert npu.supports_reduced_precision is True
    assert isinstance(npu, accelerator_module.NPUAccelerator)
    if importlib.util.find_spec("torch_npu") is not None:
        pytest.skip("torch_npu is installed, so this device does have a package")
    # Nothing has told Torch this device type exists, so it cannot be available.
    assert npu.is_available() is False
    assert npu.memory_stats().as_gib() == {}


@pytest.mark.parametrize(("backend", "threads"), [(None, None), ("ascendc", "4")])
def test_npu_compile_defaults_preserve_explicit_settings(monkeypatch, backend, threads):
    settings = (
        ("TORCHINDUCTOR_NPU_BACKEND", backend, "dvm"),
        ("TORCHNPU_PRECOMPILE_THREADS", threads, "1"),
    )
    for key, value, _ in settings:
        monkeypatch.setenv(key, value or "")
        if value is None:
            # Track the initial value even if configure_compile adds a previously unset key.
            monkeypatch.delenv(key)

    npu = resolve("npu")
    assert npu.supports_compile
    resolve("cpu").configure_compile()
    for key, value, _ in settings:
        assert os.environ.get(key) == value

    npu.configure_compile()
    for key, value, default in settings:
        assert os.environ[key] == (default if value is None else value)


def test_npu_reads_the_counters_its_module_exposes(monkeypatch):
    fake = _FakeNPUModule()
    monkeypatch.setattr(accelerator_module.NPUAccelerator, "module", property(lambda self: fake))
    npu = resolve("npu")

    assert npu.is_available() is True
    assert npu.device_name() == "Ascend910B3"
    assert npu.memory_stats().as_gib() == {
        "allocated": 2.0,
        "reserved": 4.0,
        "peak_allocated": 3.0,
        "peak_reserved": 5.0,
    }
    assert npu.allocation_counters() == {
        "inactive split (GiB)": 1.0,
        "allocation retries": 2.0,
        "OOMs": 1.0,
    }
    assert npu.fork_rng_devices() == [0]
    # No kernel has run, so there is no generator state to snapshot yet.
    assert npu.get_rng_state() is None


def test_a_device_getter_that_answers_none_reports_no_capability(monkeypatch):
    """``torch_npu`` exposes the getter and answers ``None`` on an unconfigured device."""

    class _Module:
        def get_device_capability(self, device=None):
            return None

    generic = resolve("meta")
    monkeypatch.setattr(type(generic), "module", property(lambda self: _Module()))

    assert generic.compute_capability() is None


def test_npu_reports_no_compute_capability(monkeypatch):
    """The number torch_npu returns comes from an environment variable, not the device."""
    fake = _FakeNPUModule()
    fake.get_device_capability = lambda device=None: (12, 0)
    monkeypatch.setattr(accelerator_module.NPUAccelerator, "module", property(lambda self: fake))

    assert resolve("npu").compute_capability() is None


def test_npu_is_discovered_when_torch_reports_no_accelerator(monkeypatch):
    """Torch older than 2.14 does not autoload contributed backends."""
    fake = _FakeNPUModule()
    monkeypatch.setattr(accelerator_module.NPUAccelerator, "module", property(lambda self: fake))
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    _disable_other_accelerators(monkeypatch)

    assert isinstance(resolve(), accelerator_module.NPUAccelerator)


def test_discovery_does_not_import_a_backend_package(monkeypatch):
    """Only a device type Torch already knows is considered during discovery."""
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.delattr(torch, "npu", raising=False)
    _disable_other_accelerators(monkeypatch)

    assert resolve().device_type == "cpu"


def test_a_private_use_device_resolves_to_the_accelerator_that_owns_it():
    """Torch backs its private-use device with whichever package claimed it."""
    try:
        module = torch.get_device_module("privateuseone")
    except RuntimeError:
        pytest.skip("no package claims Torch's private-use device here")

    owner = [acc for acc in accelerator_module.available() if acc.module is module]
    if not owner:
        pytest.skip("the private-use device is not a registered accelerator")
    assert resolve("privateuseone") is owner[0]


@pytest.mark.parametrize(
    ("name", "peak"),
    [
        ("Ascend910B1", 363_724_800_000_000),
        ("Ascend910B3", 294_912_000_000_000),
        ("Ascend910B4-1", 245_760_000_000_000),
        ("Ascend910_9382", 353_894_400_000_000),
        ("Ascend910B3-unknown", None),
    ],
)
def test_npu_peak_flops_per_logical_device(monkeypatch, name, peak):
    monkeypatch.setattr(accelerator_module.NPUAccelerator, "device_name", lambda self, device: name)
    npu = resolve("npu")
    assert npu.peak_flops_per_second(reduced_precision=True) == peak
    assert npu.peak_flops_per_second(reduced_precision=False) is None
    assert npu.peak_flops_per_second(reduced_precision=True, fp8=True) is None
