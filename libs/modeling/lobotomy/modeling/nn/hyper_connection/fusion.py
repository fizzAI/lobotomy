"""Fused kernel paths for :class:`..connection.HyperConnection`.

The Triton kernels in :mod:`lobotomy.modeling.kernels.cuda.hyper_mix` collapse
several hyperconnection steps into one launch. Each is only valid for a narrow
combination of module configuration, tensor layout and dtype, so every entry
point here is guarded by a readiness predicate. The predicates live next to the
launches they guard so a fused path cannot be added without its preconditions.

Two of the checks are easy to miss and are therefore centralised:

* Modules with attached hooks are rejected. A fused launch skips the per-module
  calls those hooks would otherwise observe.
* The identity-path checks compare gate configs against
  ``_IDENTITY_READ_GATE`` / ``_IDENTITY_WRITE_GATE`` and require exactly
  :class:`..gate.HyperGate` with no per-instance ``forward`` override, because
  the kernels hard-code the parameter layout those configs produce.

Kernels are imported inside each function (rather than at module import) so
tests can substitute them on the kernel module.
"""

import torch
from torch import nn

from ...kernels._triton import npu_triton_ready
from .config import _IDENTITY_READ_GATE, _IDENTITY_WRITE_GATE
from .gate import HyperGate


def gate_projection_fused_ready(connection, residual) -> bool:
    """Whether the full-state gate norm and projection can run as one kernel."""
    config = connection.config
    read, write = connection.read_gate, connection.write_gate
    if not combined_gate_ready(connection, residual):
        return False
    return (
        residual.device.type == "npu"
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and config.kernel_backend == "auto"
        and config.gate_norm == "full_state_rms"
        and config.read_norm == "none"
        and connection.stream_weight is None
        and config.mixer.kind == "identity"
        and connection.mixer_base is None
        and connection.mixer_projection is None
        and config.read.context == "all_streams"
        and config.write.context == "all_streams"
        and type(read) is HyperGate
        and type(write) is HyperGate
        and "forward" not in read.__dict__
        and "forward" not in write.__dict__
        and read.down is None
        and write.down is None
        and read.projection.weight.dtype == torch.bfloat16
        and write.projection.weight.dtype == torch.bfloat16
        and read.projection.weight.is_contiguous()
        and write.projection.weight.is_contiguous()
        and not torch.is_autocast_enabled(residual.device.type)
        and not _any_local_hooks(read, write, read.projection, write.projection)
        and not _global_hooks_installed()
        and npu_triton_ready("the fused hyperconnection gate projection")
    )


def run_gate_projection(connection, state):
    """Project the normalized full state through the combined read/write gates.

    Returns the concatenated gate logits shaped like ``state`` with the last two
    dimensions replaced by ``2 * streams``, or ``None`` when the fused path does
    not apply.
    """
    if not gate_projection_fused_ready(connection, state):
        return None
    try:
        from ...kernels.npu.gate_norm import fused_rms_norm_linear
    except ImportError:
        return None
    read, write = connection.read_gate, connection.write_gate
    weights = torch.cat((read.projection.weight, write.projection.weight), dim=0)
    width = state.shape[-2] * state.shape[-1]
    flat = state.reshape(-1, width)
    logits = fused_rms_norm_linear(flat, weights, connection.config.eps)
    return logits.reshape(*state.shape[:-2], weights.shape[0])


def combined_gate_ready(connection, residual) -> bool:
    """Whether the read and write gate projections can run as one matmul."""
    read, write = connection.read_gate, connection.write_gate
    read_projection = read.projection
    write_projection = write.projection if write is not None else None
    return (
        connection.config.combine_gate_projections
        and residual.is_contiguous()
        and isinstance(read_projection, nn.Linear)
        and isinstance(write_projection, nn.Linear)
        and read.down is None
        and (write is None or write.down is None)
        and read.config.context == write.config.context
        and read_projection.weight.dtype == write_projection.weight.dtype
        and not _any_local_hooks(read_projection, write_projection)
        and not _global_hooks_installed()
    )


def identity_ready(connection, residual) -> bool:
    """Whether the module reduces to the plain identity hyperconnection."""
    read, write = connection.read_gate, connection.write_gate
    config = connection.config
    device_type = residual.device.type
    ascendc_ready = False
    if device_type == "npu":
        from ...kernels.npu import ascendc

        ascendc_ready = ascendc.has_ascendc_kernels()
    kernel_ready = residual.is_cuda or (
        device_type == "npu"
        and (ascendc_ready or npu_triton_ready("the fused identity hyperconnection read"))
    )
    return (
        combined_gate_ready(connection, residual)
        and kernel_ready
        and config.kernel_backend == "auto"
        and type(read) is HyperGate
        and type(write) is HyperGate
        and "forward" not in read.__dict__
        and "forward" not in write.__dict__
        and read.config == _IDENTITY_READ_GATE
        and write.config == _IDENTITY_WRITE_GATE
        and config.mixer.kind == "identity"
        and config.read_norm == "none"
        and config.read_reduction == "sum"
        and connection.stream_weight is None
        and residual.dtype in (torch.float32, torch.bfloat16)
        and residual.dtype == read.base.dtype == write.base.dtype
        and residual.dtype == read.scale.dtype == write.scale.dtype
        and not _any_local_hooks(read, write)
    )


def run_identity_mix(connection, residual):
    """Read, and return the write gate, in a single launch.

    Returns ``(mixed, write, passthrough)`` or ``None`` when the fused path does not
    apply. ``passthrough`` is a zero-copy alias of ``residual``: the caller must
    pass it as the residual of the stream update that writes ``mixed`` back, so that
    update's residual gradient reaches the read backward and is folded into its ``DX``
    write.
    """
    if not identity_ready(connection, residual):
        return None
    read, write_gate = connection.read_gate, connection.write_gate
    read_projection = read.projection
    if residual.dtype != read_projection.weight.dtype:
        return None
    if residual.device.type == "npu":
        from ...kernels.npu import hyper_mix

        if not hyper_mix.ascendc_identity_ready(
            residual,
            read_projection.weight,
            write_gate.projection.weight,
            read.base,
            write_gate.base,
            read.scale,
            write_gate.scale,
        ):
            return None
        weights = torch.cat((read_projection.weight, write_gate.projection.weight), dim=0)
        return hyper_mix.identity_mix_ascend(
            residual,
            weights,
            read.base,
            write_gate.base,
            read.scale,
            write_gate.scale,
            connection.config.eps,
            passthrough=True,
        )
    if residual.device.type != "cuda":
        return None
    weights = torch.cat((read_projection.weight, write_gate.projection.weight), dim=0)
    try:
        from ...kernels.cuda.hyper_mix import identity_mix
    except ImportError:
        return None
    return identity_mix(
        residual,
        weights,
        read.base,
        write_gate.base,
        read.scale,
        write_gate.scale,
        connection.config.eps,
        passthrough=True,
    )


def run_identity_read(connection, residual, projections):
    """Apply the identity read to already-computed gate ``projections``.

    Returns ``(mixed, write)`` or ``None`` when the fused path does not apply.
    """
    if not identity_ready(connection, residual):
        return None
    if not projections.is_contiguous():
        return None
    if residual.is_cuda and torch.compiler.is_compiling():
        return None
    if not (
        projections.dtype == residual.dtype
        or (residual.dtype == torch.float32 and projections.dtype == torch.bfloat16)
    ):
        return None
    if residual.device.type == "npu":
        if not npu_triton_ready("the fused identity hyperconnection read"):
            return None
        streams = connection.read_gate.base.numel()
        width = residual.shape[-1] // streams
        if streams > 8 or width > 2048 or residual.numel() >= 2**31:
            return None
    try:
        if residual.is_cuda:
            from ...kernels.cuda.hyper_mix import identity_read
        else:
            from ...kernels.npu.hyper_mix import identity_read
    except ImportError:
        return None
    read, write_gate = connection.read_gate, connection.write_gate
    mixed, write = identity_read(
        residual, projections, read.base, write_gate.base, read.scale, write_gate.scale
    )
    return mixed, write


def read_streams(values, gate, *, streams, reduction, kernel_backend):
    """Reduce the gated streams to one residual-width tensor."""
    mixed = None
    if (
        kernel_backend == "auto"
        and (values.is_cuda or values.device.type == "npu")
        and not torch.compiler.is_compiling()
        and values.device == gate.device
        and values.is_contiguous()
        and gate.is_contiguous()
        and gate.shape == (*values.shape[:-1], 1)
    ):
        mixed = _run_scalar_read(values, gate)
    if mixed is None:
        mixed = (gate * values).sum(-2)
    if reduction == "mean":
        mixed = mixed / streams
    return mixed


def _run_scalar_read(values, gate):
    try:
        if values.is_cuda:
            if values.dtype != gate.dtype or values.dtype not in (torch.float32, torch.bfloat16):
                return None
            from ...kernels.cuda.hyper_mix import scalar_read
        else:
            if not _ascend_scalar_mix_ready(values, gate):
                return None
            # Ascend autocast promotes a BF16 sum to FP32.
            if gate.dtype == torch.bfloat16 and torch.is_autocast_enabled("npu"):
                return None
            from ...kernels.npu.hyper_mix import scalar_read
    except ImportError:
        return None
    return scalar_read(values, gate)


def _ascend_scalar_mix_ready(values, gate):
    width = values.shape[-1]
    return (
        values.shape[-2] == 4
        and 64 <= width <= 2048
        and 0 < values.numel() < 2**31
        and values.dtype in (torch.float32, torch.bfloat16)
        and (gate.dtype == torch.float32 or values.dtype == gate.dtype == torch.bfloat16)
        and npu_triton_ready("the fused hyperconnection mix")
    )


def update_streams(residual, output, write, matrix, *, streams, kernel_backend):
    """Write a branch output into every stream, optionally recombining first."""
    state = residual.unflatten(-1, (streams, -1))
    if (
        kernel_backend == "auto"
        and matrix is None
        and residual.is_cuda
        and residual.is_contiguous()
        and output.is_contiguous()
        and write.is_contiguous()
        and write.shape in ((*state.shape[:-1], 1), state.shape)
        and residual.dtype in (torch.float32, torch.bfloat16)
        and output.dtype in (torch.float32, torch.bfloat16)
        and write.dtype in (torch.float32, torch.bfloat16)
    ):
        try:
            from ...kernels.cuda.hyper_mix import stream_update
        except ImportError:
            stream_update = None
        if stream_update is not None:
            return stream_update(residual, output, write)
    if (
        kernel_backend == "auto"
        and matrix is None
        and residual.device.type == "npu"
        and (
            not torch.compiler.is_compiling()
            or (
                (state.shape[-1] == 1024 or (state.shape[-1] == 768 and _ascendc_available()))
                and residual.dtype == output.dtype == write.dtype == torch.bfloat16
                and not torch.is_autocast_enabled("npu")
            )
        )
        and residual.device == output.device == write.device
        and residual.is_contiguous()
        and output.is_contiguous()
        and write.is_contiguous()
        and output.shape == (*state.shape[:-2], state.shape[-1])
        and write.shape == (*state.shape[:-1], 1)
        and output.dtype in (torch.float32, torch.bfloat16)
        and (write.dtype == torch.float32 or output.dtype == torch.bfloat16)
        and _ascend_scalar_mix_ready(state, write)
    ):
        try:
            from ...kernels.npu.hyper_mix import stream_update
        except ImportError:
            stream_update = None
        if stream_update is not None:
            return stream_update(residual, output, write)
    if matrix is not None:
        state = torch.matmul(matrix.transpose(-1, -2).to(state.dtype), state).to(residual.dtype)
    return (state + (write * output.unsqueeze(-2)).to(state.dtype)).flatten(-2)


def _ascendc_available() -> bool:
    from ...kernels.npu import ascendc

    return ascendc.has_ascendc_kernels()


def _any_local_hooks(*modules) -> bool:
    return any(module is not None and _local_hooks(module) for module in modules)


def _local_hooks(module) -> bool:
    # torch keeps the hook registries private and offers no reader for them.
    return bool(
        module._forward_hooks  # noqa: SLF001
        or module._forward_pre_hooks  # noqa: SLF001
        or module._backward_hooks  # noqa: SLF001
        or module._backward_pre_hooks  # noqa: SLF001
    )


def _global_hooks_installed() -> bool:
    # As above, but the module-wide hooks live in the nn.modules.module namespace.
    module_namespace = nn.modules.module
    return bool(
        module_namespace._global_forward_hooks  # noqa: SLF001
        or module_namespace._global_forward_pre_hooks  # noqa: SLF001
        or module_namespace._global_backward_hooks  # noqa: SLF001
        or module_namespace._global_backward_pre_hooks  # noqa: SLF001
    )
