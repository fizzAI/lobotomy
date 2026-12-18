"""Accelerator capabilities and device-specific execution primitives.

Code above this module asks what the current accelerator can do, not which device type it
is. A scattered ``torch.device.type`` check cannot answer "is compiling this device worth
it" or "does this device have streams" for a device nobody has written a branch for, and
the branches that were written for one vendor are wrong for the next one. Every question
the rest of the workspace needs to ask about a device is asked here instead, once.

Capabilities are queried, not declared, and they fail closed. A device type that nothing
has registered still resolves to an :class:`Accelerator`, and it still runs eager PyTorch
correctly; it reports every optional feature as unavailable, so each caller falls back at
the point where the feature would be used rather than taking a different path earlier and
quietly doing something else.

Registering an accelerator
--------------------------
Most operations forward to the device module that :func:`torch.get_device_module` returns,
so a device Torch already knows about needs no code here to run. Register a subclass with
:func:`register` to add knowledge that cannot be probed:

- :attr:`Accelerator.device_type`, the ``torch.device.type`` string it answers for.
- :attr:`Accelerator.dist_backend`, the default ``torch.distributed`` backend.
- The ``supports_*`` flags, which start false so an unregistered device keeps the slow but
  correct path.
- Anything that differs from the generic forwarding, such as a peak throughput table.

Overriding a method is optional. The base class implementations are the generic answers,
and the concrete accelerators in this module are short because of that.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Final

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "Accelerator",
    "CPUAccelerator",
    "CUDAAccelerator",
    "GenericAccelerator",
    "MPSAccelerator",
    "MemoryStats",
    "NPUAccelerator",
    "available",
    "register",
    "registered",
    "resolve",
]


@dataclass(frozen=True)
class MemoryStats:
    """Device memory counters in bytes.

    A counter is ``None`` when the device cannot report it, which is different from
    reporting zero. Callers that publish these numbers skip the missing ones rather than
    publishing a zero that looks like a measurement.
    """

    allocated_bytes: int | None = None
    reserved_bytes: int | None = None
    peak_allocated_bytes: int | None = None
    peak_reserved_bytes: int | None = None

    def as_gib(self) -> dict[str, float]:
        """The reported counters in GiB, keyed by the field name without the suffix."""
        gib = 1024**3
        reported = {
            "allocated": self.allocated_bytes,
            "reserved": self.reserved_bytes,
            "peak_allocated": self.peak_allocated_bytes,
            "peak_reserved": self.peak_reserved_bytes,
        }
        return {name: value / gib for name, value in reported.items() if value is not None}


class _NoDeviceModule:
    """Stands in for a device type that Torch has no module for.

    Every lookup against it finds nothing, which turns the forwarding helpers into no-ops
    without a ``None`` check at each one.
    """


_NO_DEVICE_MODULE: Final = _NoDeviceModule()


class Accelerator(ABC):
    """Everything the rest of the workspace needs to know about one kind of device."""

    #: The ``torch.device.type`` this accelerator answers for.
    device_type: ClassVar[str]

    #: Default ``torch.distributed`` backend, or ``None`` when the device has no
    #: distributed support.
    dist_backend: ClassVar[str | None] = None

    #: Whether ``torch.compile`` works here and pays for itself.
    supports_compile: ClassVar[bool] = False

    #: Whether the device can run FlexAttention, independently of model compilation.
    supports_flex_attention: ClassVar[bool] = False

    #: Whether the device's compiler can lower a compiled attention kernel that also
    #: returns its log-sum-exp, which is what the learned-sink path needs.
    supports_compiled_attention_lse: ClassVar[bool] = False

    #: Whether the platform ships a fused attention kernel that
    #: :mod:`lobotomy.modeling.nn.attention` exposes as a backend. It becomes the default
    #: there, because it is the implementation that handles a batch of packed documents.
    supports_fused_attention: ClassVar[bool] = False

    #: Whether the compiled path may capture CUDA-style graphs for this device.
    supports_graph_capture: ClassVar[bool] = False

    #: Whether the installed Triton has a backend for this device, so hand-written Triton
    #: kernels in :mod:`lobotomy.modeling.kernels` can run on it.
    supports_triton_kernels: ClassVar[bool] = False

    #: Whether the native RMS-norm reduction is slow enough on this device that the fused
    #: Triton kernel in :mod:`lobotomy.modeling.kernels.npu.rms_norm` should replace it. This is
    #: separate from ``supports_triton_kernels``: it turns on one measured kernel, not every
    #: hand-written kernel, some of which are tuned for a different architecture.
    prefers_fused_rms_norm: ClassVar[bool] = False

    #: Whether the native cross-entropy chain is slow enough on this device that the fused
    #: Triton kernel in :mod:`lobotomy.modeling.kernels.npu.cross_entropy` should replace it.
    #: The native ops make several passes over the full ``(tokens, vocab)`` logits in each
    #: direction (log softmax, NLL, and a separate log-sum-exp for z-loss). Like
    #: ``prefers_fused_rms_norm``, this turns on one measured kernel, not every hand-written
    #: kernel, some of which are tuned for a different architecture.
    prefers_fused_ce_loss: ClassVar[bool] = False

    #: Whether the cross-entropy loss should be computed in checkpointed token chunks rather
    #: than materialising the full ``(tokens, vocab)`` logits. The fp32 logits upcast is what
    #: exhausts memory at large microbatches on this device; chunking bounds it to one chunk.
    prefers_chunked_loss: ClassVar[bool] = False

    #: Whether the device's reduced-precision matrix units are fast enough that 16-bit
    #: training is the sensible default over full precision.
    supports_reduced_precision: ClassVar[bool] = False

    #: Whether host-to-device copies can overlap compute on a second stream.
    supports_streams: ClassVar[bool] = False

    #: Whether the device can check for unsynchronized accesses to its tensors.
    supports_sync_debug: ClassVar[bool] = False

    @property
    def module(self) -> Any:
        """The Torch device module, e.g. ``torch.cuda`` or ``torch.mps``.

        A device type contributed by an extension package has a module only after that
        package registers one. Until then this is a stand-in that implements nothing.
        """
        try:
            return torch.get_device_module(self.device_type)
        except RuntimeError:
            return _NO_DEVICE_MODULE

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    # Availability and enumeration

    @abstractmethod
    def is_available(self) -> bool:
        """Whether this device can be used in this process."""

    def default_device(self) -> torch.device:
        """The device an unqualified operation should use."""
        return torch.device(self.device_type)

    def device(self, index: int | None = None) -> torch.device:
        """One of this device type's devices, optionally by index.

        Going through :meth:`default_device` matters for a device type that an extension
        package contributes: Torch can only parse the name once that package has been
        loaded, and asking for the default device is what loads it.
        """
        base = self.default_device()
        return base if index is None else torch.device(base.type, index)

    def device_count(self) -> int:
        """How many devices of this type are present."""
        count = getattr(self.module, "device_count", None)
        if count is None:
            return 1
        return int(count())

    def device_name(self, device: torch.device | None = None) -> str:
        """A human-readable name for the device, for logs and lookup tables."""
        return torch.device(self.device_type if device is None else device).type

    def configure_compile(self) -> None:
        """Set any device-specific defaults before calling ``torch.compile``."""
        return

    def set_device(self, device: torch.device | str) -> None:
        """Make ``device`` the current one for this process."""
        setter = getattr(self.module, "set_device", None)
        if setter is not None:
            setter(device)

    # Execution control

    def synchronize(self, device: torch.device | None = None) -> None:
        """Block until work queued on ``device`` (or the current one) finishes."""
        del device
        synchronize = getattr(self.module, "synchronize", None)
        if synchronize is not None:
            synchronize()

    def device_guard(self, device: torch.device | str) -> AbstractContextManager:
        """A context manager that makes ``device`` current inside the block."""
        guard = getattr(self.module, "device", None)
        return nullcontext() if guard is None else guard(device)

    # Memory

    def empty_cache(self) -> None:
        """Return cached device memory blocks to the driver."""
        empty_cache = getattr(self.module, "empty_cache", None)
        if empty_cache is not None:
            empty_cache()

    def memory_stats(self, device: torch.device | None = None) -> MemoryStats:
        """Current and peak memory counters for ``device``."""
        del device
        return MemoryStats()

    def reset_peak_memory_stats(self, device: torch.device | None = None) -> None:
        """Reset the peak counters :meth:`memory_stats` reports."""
        del device

    def allocation_counters(self, device: torch.device | None = None) -> dict[str, float]:
        """Allocator counters that explain a memory problem, beyond the totals.

        These are reported alongside the counters in :meth:`memory_stats` and are specific
        to how the device's allocator behaves, so a device without one reports nothing.
        """
        del device
        return {}

    # Device properties

    def compute_capability(self, device: torch.device | None = None) -> tuple[int, int] | None:
        """The device's architecture version, for devices that have one.

        A device module may expose a getter that answers ``None``, which is how
        ``torch_npu`` reports that the device has no such version; the caller sees the same
        ``None`` it would see if the getter did not exist at all.
        """
        del device
        capability = getattr(self.module, "get_device_capability", None)
        if capability is None:
            return None
        version = capability()
        if version is None:
            return None
        major, minor = version
        return int(major), int(minor)

    def has_compute_capability(
        self, major: int, minor: int, device: torch.device | None = None
    ) -> bool:
        """Whether the device is at least as new as the given architecture version."""
        if not self.is_available():
            return False
        capability = self.compute_capability(device)
        return capability is not None and capability >= (major, minor)

    def shared_memory_per_block(self, device: torch.device | None = None) -> int | None:
        """Shared memory a kernel block may use, preferring the opt-in limit.

        Kernels that buffer several pipeline stages at once need this to choose a stage
        count that fits. ``None`` means the device does not report the limit.
        """
        del device
        properties = getattr(self.module, "get_device_properties", None)
        if properties is None:
            return None
        return _shared_memory_limit(properties())

    def peak_flops_per_second(
        self,
        device: torch.device | None = None,
        *,
        reduced_precision: bool,
        fp8: bool = False,
    ) -> int | None:
        """Dense matrix FLOPS for one device, or ``None`` when it is not known.

        :param reduced_precision: Whether the workload runs in a 16-bit format, which is
            what vendor figures usually quote. Vendors whose published numbers are the
            16-bit ones are a factor of two below at full precision.
        :param fp8: Whether 8-bit tensor-core throughput applies.
        """
        del device, reduced_precision, fp8
        return None

    # Random number generation

    def manual_seed_all(self, seed: int) -> None:
        """Seed every device of this type."""
        setter = getattr(self.module, "manual_seed_all", None)
        if setter is not None:
            setter(seed)

    def get_rng_state(self) -> Any:
        """Snapshot this device's random state, or ``None`` when it keeps none."""
        getter = getattr(self.module, "get_rng_state", None)
        return None if getter is None else getter()

    def set_rng_state(self, state: Any) -> None:
        """Restore a snapshot from :meth:`get_rng_state`."""
        setter = getattr(self.module, "set_rng_state", None)
        if setter is not None:
            setter(state)

    def rng_version(self) -> tuple[int, int] | None:
        """The library version that produced :meth:`get_rng_state`, for compatibility.

        A snapshot from a different version restores into a differently shaped generator
        stream, so the state is dropped instead of silently changing results.
        """
        return None

    def fork_rng_devices(self, device: torch.device | None = None) -> list[int]:
        """Device indices that :func:`torch.random.fork_rng` must cover."""
        del device
        return []

    # Streams and events

    def create_stream(self, device: torch.device | None = None, *, priority: int = 0) -> Any:
        """A new stream on ``device`` with the given priority."""
        return self.module.Stream(device=device, priority=priority)

    def current_stream(self, device: torch.device | None = None) -> Any:
        """The stream that work on ``device`` is currently queued to."""
        return self.module.current_stream(device)

    def stream_context(self, stream: Any) -> AbstractContextManager:
        """A context manager that makes ``stream`` current inside the block."""
        return self.module.stream(stream)

    def create_event(self) -> Any:
        """An event that can be recorded on a stream and waited on from another."""
        return self.module.Event()

    # Debugging

    def sync_debug_mode(self, mode: int | str) -> AbstractContextManager:
        """Set the synchronization debug mode for the duration of the block."""
        if not self.supports_sync_debug:
            return nullcontext()
        return self._sync_debug_mode(mode)

    def set_sync_debug_mode(self, mode: int | str) -> None:
        """Set the synchronization debug mode until it is set again."""
        if self.supports_sync_debug:
            self.module.set_sync_debug_mode(mode)

    @contextmanager
    def _sync_debug_mode(self, mode: int | str) -> Iterator[None]:
        module = self.module
        previous = module.get_sync_debug_mode()
        module.set_sync_debug_mode(mode)
        try:
            yield
        finally:
            module.set_sync_debug_mode(previous)


class GenericAccelerator(Accelerator):
    """Fallback for a device type that nothing has registered.

    Every optional capability stays off, so callers take their portable paths. Operations
    that forward to the device module still work, which is what lets eager training run on
    a device nobody has added here yet.
    """

    def __init__(self, device_type: str):
        self.device_type = device_type
        self.dist_backend = None

    def __repr__(self) -> str:
        return f"GenericAccelerator({self.device_type!r})"

    def is_available(self) -> bool:
        if not torch.accelerator.is_available():
            return False
        current = torch.accelerator.current_accelerator()
        return current is not None and torch.device(current).type == self.device_type


class CPUAccelerator(Accelerator):
    """The host processor, the one device that is always present."""

    device_type: ClassVar[str] = "cpu"
    dist_backend: ClassVar[str | None] = "gloo"
    supports_compile: ClassVar[bool] = False

    def is_available(self) -> bool:
        return True


class MPSAccelerator(Accelerator):
    """Apple's Metal backend.

    There are no streams, no graph capture, and no architecture version, so everything
    optional stays off. Two counters are reported and the peak counters are not.
    """

    device_type: ClassVar[str] = "mps"
    dist_backend: ClassVar[str | None] = "gloo"

    def is_available(self) -> bool:
        return torch.mps.is_available()

    def memory_stats(self, device: torch.device | None = None) -> MemoryStats:
        del device
        return MemoryStats(
            allocated_bytes=int(torch.mps.current_allocated_memory()),
            reserved_bytes=int(torch.mps.driver_allocated_memory()),
        )

    def get_rng_state(self) -> Any:
        return torch.mps.get_rng_state()

    def set_rng_state(self, state: Any) -> None:
        torch.mps.set_rng_state(state)


class CUDAAccelerator(Accelerator):
    """NVIDIA GPUs through CUDA."""

    device_type: ClassVar[str] = "cuda"
    dist_backend: ClassVar[str | None] = "nccl"
    supports_compile: ClassVar[bool] = True
    supports_flex_attention: ClassVar[bool] = True
    supports_compiled_attention_lse: ClassVar[bool] = True
    supports_graph_capture: ClassVar[bool] = True
    supports_streams: ClassVar[bool] = True
    supports_sync_debug: ClassVar[bool] = True
    supports_triton_kernels: ClassVar[bool] = True
    supports_reduced_precision: ClassVar[bool] = True

    def is_available(self) -> bool:
        return torch.cuda.is_available()

    def device_name(self, device: torch.device | None = None) -> str:
        return torch.cuda.get_device_name(device)

    def memory_stats(self, device: torch.device | None = None) -> MemoryStats:
        return MemoryStats(
            allocated_bytes=int(torch.cuda.memory_allocated(device)),
            reserved_bytes=int(torch.cuda.memory_reserved(device)),
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
        )

    def reset_peak_memory_stats(self, device: torch.device | None = None) -> None:
        torch.cuda.reset_peak_memory_stats(device)

    def allocation_counters(self, device: torch.device | None = None) -> dict[str, float]:
        stats = torch.cuda.memory_stats(device)
        return {
            "inactive split (GiB)": stats.get("inactive_split_bytes.all.current", 0) / 1024**3,
            "allocation retries": float(stats.get("num_alloc_retries", 0)),
            "OOMs": float(stats.get("num_ooms", 0)),
        }

    def compute_capability(self, device: torch.device | None = None) -> tuple[int, int] | None:
        major, minor = torch.cuda.get_device_capability(device)
        return int(major), int(minor)

    def get_rng_state(self) -> Any:
        """The CUDA random state, or ``None`` before any CUDA kernel has run."""
        if not torch.cuda.is_initialized():
            return None
        return torch.cuda.get_rng_state()

    def rng_version(self) -> tuple[int, int] | None:
        version = torch.version.cuda
        if version is None:
            return None
        major, _, minor = version.partition(".")
        return int(major), int(minor.split(".")[0])

    def fork_rng_devices(self, device: torch.device | None = None) -> list[int]:
        if device is not None and device.index is not None:
            return [device.index]
        return [torch.cuda.current_device()]

    def peak_flops_per_second(
        self,
        device: torch.device | None = None,
        *,
        reduced_precision: bool,
        fp8: bool = False,
    ) -> int | None:
        if not reduced_precision:
            return None
        peak = _nvidia_peak_bf16_flops(self.device_name(device))
        if peak is not None and fp8:
            # FP8 tensor cores run at twice the BF16 rate on Hopper and Blackwell.
            peak *= 2
        return peak


def _shared_memory_limit(properties: Any) -> int:
    optin = getattr(properties, "shared_memory_per_block_optin", None)
    return int(optin if optin is not None else properties.shared_memory_per_block)


class NPUAccelerator(Accelerator):
    """Ascend NPUs, through the ``torch_npu`` package.

    ``torch.npu`` exists only once ``torch_npu`` has been imported, and importing it binds
    the CANN runtime to the process. The import happens on first use so an installation
    that has the package but no working driver still runs on the CPU.

    The device has no equivalent of a compute capability or of per-block shared memory, so
    both stay ``None`` and every CUDA-specific kernel path stays off. Hand-written Triton
    kernels need a Triton built for Ascend, which this does not assume is installed.
    """

    device_type: ClassVar[str] = "npu"
    dist_backend: ClassVar[str | None] = "hccl"
    supports_streams: ClassVar[bool] = True
    supports_sync_debug: ClassVar[bool] = True
    supports_reduced_precision: ClassVar[bool] = True
    supports_fused_attention: ClassVar[bool] = True
    # The native rms_norm backward over a wide row runs at a small fraction of this
    # device's bandwidth; the fused Triton kernel is several times faster when the
    # Ascend Triton backend is available.
    prefers_fused_rms_norm: ClassVar[bool] = True
    # The native cross-entropy chain runs several passes over the multi-GiB fp32 logits
    # in each direction; the fused kernel computes both losses and their gradient in one
    # pass per direction and was measured several times faster here.
    prefers_fused_ce_loss: ClassVar[bool] = True
    # The full fp32 logits upcast is what OOMs at large microbatches here; chunk the loss.
    prefers_chunked_loss: ClassVar[bool] = True
    supports_compile: ClassVar[bool] = True

    def configure_compile(self) -> None:
        """Set process-wide torch-npu compiler defaults without replacing user settings."""
        # DVM avoids the default backend's expensive Triton tuning and uses its own
        # reduction lowering. Serial Triton precompilation avoids worker pool stalls.
        # torch-npu itself sets Inductor's compile thread count when DVM loads.
        os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "dvm")
        os.environ.setdefault("TORCHNPU_PRECOMPILE_THREADS", "1")
        # Let ACLNN ops keep internal formats end to end instead of converting every
        # result back to ND. Measured slightly faster on 50m-v3 without changing outputs.
        try:
            import torch_npu

            torch_npu.npu.config.allow_internal_format = True
        except (ImportError, AttributeError, RuntimeError):
            pass

    @property
    def module(self) -> Any:
        try:
            import torch_npu  # noqa: F401  (importing it is what creates torch.npu)
        except ImportError:
            return _NO_DEVICE_MODULE
        return torch.npu

    def is_available(self) -> bool:
        is_available = getattr(self.module, "is_available", None)
        return bool(is_available()) if is_available is not None else False

    def compute_capability(self, device: torch.device | None = None) -> tuple[int, int] | None:
        """Always ``None``: an Ascend device has no architecture version of this kind.

        ``torch.npu`` does expose ``get_device_capability``, but it is a compatibility shim
        that returns whatever ``TORCH_NPU_DEVICE_CAPABILITY`` says, and ``torch_npu``
        documents that the value does not describe the device. Reporting it would let a
        CUDA-specific kernel choose its tiling from a number about a different architecture.
        """
        del device
        return None

    def default_device(self) -> torch.device:
        # Torch parses a device string only for the device types it has been told about,
        # and ``torch_npu`` is what tells it about this one.
        _ = self.module
        return torch.device(self.device_type)

    def device_name(self, device: torch.device | None = None) -> str:
        get_name = getattr(self.module, "get_device_name", None)
        if get_name is None:
            return self.device_type
        return str(get_name(device))

    def memory_stats(self, device: torch.device | None = None) -> MemoryStats:
        # ``torch.npu`` mirrors the CUDA memory API, but not every version exposes every
        # counter, so each one is read only where it exists.
        def read(name: str) -> int | None:
            getter = getattr(self.module, name, None)
            return None if getter is None else int(getter(device))

        return MemoryStats(
            allocated_bytes=read("memory_allocated"),
            reserved_bytes=read("memory_reserved"),
            peak_allocated_bytes=read("max_memory_allocated"),
            peak_reserved_bytes=read("max_memory_reserved"),
        )

    def allocation_counters(self, device: torch.device | None = None) -> dict[str, float]:
        memory_stats = getattr(self.module, "memory_stats", None)
        if memory_stats is None:
            return {}
        stats = memory_stats(device)
        return {
            "inactive split (GiB)": stats.get("inactive_split_bytes.all.current", 0) / 1024**3,
            "allocation retries": float(stats.get("num_alloc_retries", 0)),
            "OOMs": float(stats.get("num_ooms", 0)),
        }

    def get_rng_state(self) -> Any:
        """The NPU random state, or ``None`` before any NPU kernel has run."""
        is_initialized = getattr(self.module, "is_initialized", None)
        if is_initialized is not None and not is_initialized():
            return None
        return super().get_rng_state()

    def rng_version(self) -> tuple[int, int] | None:
        """The ``torch_npu`` version, which owns the shape of the NPU generator stream."""
        try:
            import torch_npu
        except ImportError:
            return None
        major, _, minor = torch_npu.__version__.partition(".")
        return int(major), int(minor.split(".")[0].split("+")[0])

    def fork_rng_devices(self, device: torch.device | None = None) -> list[int]:
        if device is not None and device.index is not None:
            return [device.index]
        current_device = getattr(self.module, "current_device", None)
        return [] if current_device is None else [int(current_device())]

    def peak_flops_per_second(
        self,
        device: torch.device | None = None,
        *,
        reduced_precision: bool,
        fp8: bool = False,
    ) -> int | None:
        """Estimated dense BF16 peak for one unpartitioned logical NPU."""
        if not reduced_precision or fp8:
            return None
        return _ascend_peak_bf16_flops(self.device_name(device))


def _ascend_peak_bf16_flops(device_name: str) -> int | None:
    # CANN 9.2 data/platform_config/<soc>.ini: cube_core_cnt and cube_freq (MHz).
    # The 910C exposes each die separately. Do not sum them for a per-rank metric.
    match device_name:
        case "Ascend910B1" | "Ascend910_9391" | "Ascend910_9392":
            cores, mhz = 24, 1850
        case "Ascend910B2" | "Ascend910B2C" | "Ascend910_9381" | "Ascend910_9382":
            cores, mhz = 24, 1800
        case "Ascend910B3" | "Ascend910_9372":
            cores, mhz = 20, 1800
        case "Ascend910B4" | "Ascend910B4-1" | "Ascend910_9362" | "Ascend910_9363":
            cores, mhz = 20, 1500
        case _:
            return None
    # One 16x16x16 matrix multiply-accumulate per Cube core per cycle, two FLOPs per MAC.
    return cores * mhz * 1_000_000 * 16**3 * 2


def _nvidia_peak_bf16_flops(device_name: str) -> int | None:
    """Published dense BF16 FLOPS for NVIDIA parts, or ``None`` if unrecognised.

    Vendor figures usually quote throughput with 2:4 sparsity, which only applies to
    sparsity-aware kernels, so the dense numbers here are half of the marketing ones.
    """
    name = device_name.upper()
    if "H100" in name or "H200" in name:
        if "NVL" in name:
            return int(1671e12)
        if "PCIE" in name:
            return int(1513e12)
        return int(1979e12)
    if "B200" in name:
        return int(4.5e15)
    if "RTX PRO 6000" in name:
        if "MAX-Q" in name:
            return int(438.9e12)
        if "SERVER" in name:
            return int(500e12)
        return int(503.8e12)
    if "RTX 5090" in name:
        return int(209.6e12)
    return None


_ACCELERATORS: Final[dict[str, Accelerator]] = {}
for _cls in (CPUAccelerator, MPSAccelerator, CUDAAccelerator, NPUAccelerator):
    _ACCELERATORS[_cls.device_type] = _cls()


def register(cls: type[Accelerator]) -> type[Accelerator]:
    """Register ``cls`` as the implementation for its :attr:`Accelerator.device_type`."""
    if issubclass(cls, GenericAccelerator):
        raise TypeError("GenericAccelerator is the fallback, not a registration")
    _ACCELERATORS[cls.device_type] = cls()
    return cls


def registered() -> list[str]:
    """The device types that have a registered implementation."""
    return sorted(_ACCELERATORS)


def available() -> list[Accelerator]:
    """The registered accelerators usable in this process, most capable last."""
    return [acc for acc in _ACCELERATORS.values() if acc.is_available()]


def _device_type(device: torch.device | str) -> str:
    """The type of ``device``, for device types Torch does not recognise yet.

    ``torch.device()`` parses only the types Torch itself was built with, so a device type
    contributed by an extension package has to be read from the string.
    """
    if isinstance(device, torch.device):
        return device.type
    return str(device).split(":", 1)[0]


def resolve(device: torch.device | str | None = None) -> Accelerator:
    """The accelerator that owns ``device``, or the process default when it is ``None``.

    An unregistered device type resolves to a :class:`GenericAccelerator` rather than
    raising, so code that reaches a new device still runs and still reports honestly about
    what it can do.
    """
    if device is None:
        if torch.accelerator.is_available():
            current = torch.accelerator.current_accelerator()
            if current is not None:
                return _resolve_type(_device_type(current))
        # Torch reports nothing usable. A device contributed by an extension package that
        # this process already imported can still be present, so ask the implementations.
        # The module is checked first so that discovery never imports a backend package.
        for accelerator in _ACCELERATORS.values():
            if accelerator.device_type == "cpu":
                continue
            if getattr(torch, accelerator.device_type, None) is None:
                continue
            if accelerator.is_available():
                return accelerator
        return _ACCELERATORS["cpu"]
    return _resolve_type(_device_type(device))


def _resolve_type(device_type: str) -> Accelerator:
    if (registered_accelerator := _ACCELERATORS.get(device_type)) is not None:
        return registered_accelerator
    # An extension package that claims Torch's private-use device does not install itself
    # under the name "privateuseone": Torch's module for that type *is* the package's own
    # module. Answer with the accelerator that owns that module, because a generic one
    # would report that a working device can do nothing.
    try:
        module = torch.get_device_module(device_type)
    except RuntimeError:
        return GenericAccelerator(device_type)
    for accelerator in _ACCELERATORS.values():
        if accelerator.device_type != device_type and accelerator.module is module:
            return accelerator
    return GenericAccelerator(device_type)
