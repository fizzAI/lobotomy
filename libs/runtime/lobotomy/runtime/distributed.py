"""
Distributed helpers, most of which work in a non-distributed context as well for API unity.
"""

import logging
import math
import os
import socket
from collections.abc import Callable
from datetime import timedelta
from typing import TYPE_CHECKING, Final, TypeVar, cast

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, distribute_tensor

from lobotomy.runtime.accelerator import resolve
from lobotomy.runtime.environment import set_env_var
from lobotomy.runtime.logging import log_or_print
from lobotomy.runtime.tensor import move_to_device
from lobotomy.utils.exceptions import OLMoEnvironmentError

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

OLMO_SHARED_FS_ENV_VAR = "OLMO_SHARED_FS"
OLMO_FS_LOCAL_RANK_ENV_VAR = "FS_LOCAL_RANK"
OLMO_LOCAL_RANK_ENV_VAR = "LOCAL_RANK"
OLMO_NUM_NODES_ENV_VAR = "NUM_NODES"
OLMO_LOCAL_WORLD_SIZE_ENV_VAR = "LOCAL_WORLD_SIZE"
TORCH_RANK_ENV_VAR = "RANK"
TORCH_WORLD_SIZE_ENV_VAR = "WORLD_SIZE"
TORCH_MASTER_ADDR_ENV_VAR = "MASTER_ADDR"
TORCH_MASTER_PORT_ENV_VAR = "MASTER_PORT"

#: The device type each distributed backend exchanges tensors over.
BACKEND_DEVICE_TYPES: Final[dict[str, str]] = {
    "nccl": "cuda",
    "hccl": "npu",
    "ccl": "xpu",
    "gloo": "cpu",
    "mpi": "cpu",
    "ucc": "cpu",
    "xccl": "cpu",
}


log = logging.getLogger(__name__)

#: Ports handed to rendezvous coordination. Kept below the Linux ephemeral range so a
#: port the OS hands to an unrelated socket is unlikely to collide with one picked here.
PORT_RANGE = range(29500, 30001)

_handed_out_ports: set[int] = set()


def _find_free_local_port() -> int:
    """Ask the OS for a port by binding to zero.

    Used only for the single-process bootstrap below, where a bind is preferable: the
    socket that reports the port is the one that will listen on it. Rendezvous between
    separate processes cannot use this because the listening socket is created later,
    which is what :func:`find_free_port` is for.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) == 0


def find_free_port(host: str = "127.0.0.1") -> int:
    """Pick a port in :data:`PORT_RANGE` that nothing is listening on.

    Each port in the range is tried at most once, and a port this process already
    handed out is never returned again, so two callers in one process cannot select
    the same port. Raises :class:`RuntimeError` when the range is exhausted rather
    than returning a port that is known to collide.
    """
    candidates = list(PORT_RANGE)
    np.random.default_rng().shuffle(candidates)
    for port in candidates:
        if port in _handed_out_ports or _port_in_use(host, port):
            continue
        _handed_out_ports.add(port)
        return port
    raise RuntimeError(
        f"no free port in {PORT_RANGE.start}-{PORT_RANGE.stop - 1}; "
        "another process is using every candidate"
    )


def _bootstrap_single_process_distributed_env() -> None:
    """
    Fill in the minimal torchrun-style environment for direct single-process runs.
    """
    missing_rank_env = (
        TORCH_RANK_ENV_VAR not in os.environ and TORCH_WORLD_SIZE_ENV_VAR not in os.environ
    )
    explicit_singleton = (
        os.environ.get(TORCH_WORLD_SIZE_ENV_VAR) == "1"
        and os.environ.get(TORCH_RANK_ENV_VAR, "0") == "0"
    )

    if not missing_rank_env and not explicit_singleton:
        return

    if missing_rank_env:
        log_or_print(
            log,
            "Distributed launch env vars not found; bootstrapping a "
            "single-process distributed setup.",
        )

    set_env_var(TORCH_RANK_ENV_VAR, "0")
    set_env_var(TORCH_WORLD_SIZE_ENV_VAR, "1")
    set_env_var(OLMO_LOCAL_RANK_ENV_VAR, "0")
    set_env_var(OLMO_LOCAL_WORLD_SIZE_ENV_VAR, "1")
    set_env_var(OLMO_NUM_NODES_ENV_VAR, "1")
    set_env_var(TORCH_MASTER_ADDR_ENV_VAR, "127.0.0.1")
    if TORCH_MASTER_PORT_ENV_VAR not in os.environ:
        set_env_var(TORCH_MASTER_PORT_ENV_VAR, str(_find_free_local_port()))


def _backend_components(backend: str) -> list[tuple[str | None, str]]:
    """Split a backend string into ``(device type, backend name)`` pairs.

    A single backend is its name alone. A multi-backend string names the device in front
    of each backend, as in ``"cuda:nccl,cpu:gloo"``.
    """
    components: list[tuple[str | None, str]] = []
    for raw in backend.split(","):
        component = raw.strip()
        if not component:
            continue
        device_type, separator, name = component.partition(":")
        components.append((device_type, name) if separator else (None, component))
    return components


def backend_device_types(backend: str | None = None) -> list[str]:
    """The device types a backend exchanges tensors over, in the order declared.

    Empty when nothing is initialized and no backend was given. A backend that is not in
    :data:`BACKEND_DEVICE_TYPES` contributes no device type, which callers treat as
    "unknown" rather than guessing.
    """
    if backend is None:
        if not is_distributed():
            return []
        backend = dist.get_backend()
    device_types: list[str] = []
    for declared, name in _backend_components(backend):
        device_type = declared or BACKEND_DEVICE_TYPES.get(name)
        if device_type is not None and device_type not in device_types:
            device_types.append(device_type)
    return device_types


def dist_backend_device_type(backend: str | None = None) -> str | None:
    """The device type a backend prefers, or ``None`` when nothing is known about it.

    An accelerator outranks the CPU, so ``"cuda:nccl,cpu:gloo"`` reports ``cuda``.
    """
    device_types = backend_device_types(backend)
    for device_type in device_types:
        if device_type != "cpu":
            return device_type
    return "cpu" if device_types else None


def default_distributed_backend() -> str:
    """The backends to initialize for the current accelerator.

    A CPU backend is included next to the accelerator one whenever they differ, so that
    CPU-side collectives (checkpoint bookkeeping, metric reduction) can run without a
    second process group. A device whose only usable backend is itself CPU-only, such as
    MPS, gets the CPU backend alone.
    """
    accelerator = resolve()
    if accelerator.dist_backend is None:
        raise OLMoEnvironmentError(
            f"The accelerator {accelerator.device_type!r} has no distributed backend; "
            "pass backend= explicitly"
        )
    if accelerator.device_type == "cpu" or accelerator.dist_backend == "gloo":
        return accelerator.dist_backend
    return f"cpu:gloo,{accelerator.device_type}:{accelerator.dist_backend}"


def init_distributed(
    backend: str | None = None,
    timeout: timedelta = timedelta(minutes=30),
    shared_filesytem: bool | None = True,
    **kwargs,
):
    """
    Initialize the distributed process group with the given backend(s) and check/set the
    relevant environment variables.
    This also sets the current device of whatever the backend exchanges tensors over.

    If the process group is already initialized, this function will skip the initialization
    but still set the environment variables and device. This allows callers to
    pre-initialize torch.distributed (e.g., without device_id to avoid NCCL hangs when
    multiple process groups exist) before calling this function.

    :param backend: The distributed backend. Defaults to the one
        :func:`default_distributed_backend` derives from the current accelerator, which is
        ``nccl`` on CUDA, ``hccl`` on an Ascend NPU, and ``gloo`` on a CPU.
    """
    backend = backend or default_distributed_backend()

    if any(name == "nccl" for _, name in _backend_components(backend)):
        # To mitigate the memory issue that collectives using async_op=True hold memory
        # longer than they should such as those in tensor parallelism.
        set_env_var("TORCH_NCCL_AVOID_RECORD_STREAMS", "1")

    # Force processes to synchronize at init process group.
    set_env_var("TORCH_DIST_INIT_BARRIER", "1")

    _bootstrap_single_process_distributed_env()

    if shared_filesytem:
        set_env_var(OLMO_SHARED_FS_ENV_VAR, "1")

    device_type = dist_backend_device_type(backend)
    if device_type is not None and device_type != "cpu":
        # Set the device.
        # NOTE: important to do this *before* initializing the process group to avoid
        # other ranks initializing it on device 0.
        local_rank = int(os.environ[OLMO_LOCAL_RANK_ENV_VAR])
        resolve(device_type).set_device(torch.device(device_type, local_rank))

    if dist.is_initialized():
        existing_backend = dist.get_backend()
        if existing_backend != backend:
            raise OLMoEnvironmentError(
                f"Process group already initialized with backend '{existing_backend}', "
                f"but init_distributed() was called with backend='{backend}'. "
                f"Either use the same backend or do not pre-initialize the process group."
            )
        log_or_print(log, "Process group already initialized, skipping init_process_group")
    else:
        log_or_print(log, f"Initializing process group with {timeout=}...")
        dist.init_process_group(backend, timeout=timeout, **kwargs)

    validate_env_vars()

    log_or_print(
        log,
        f"Global rank {get_rank()} "
        f"= local rank {get_local_rank()} "
        f"= file system local rank {get_fs_local_rank()}",
    )


def validate_env_vars():
    """
    Validate distributed environment variables. This is called internally by
    :func:`init_distributed()`.
    """
    if not is_distributed():
        return

    if OLMO_LOCAL_RANK_ENV_VAR not in os.environ:
        raise OLMoEnvironmentError(f"Missing env var '{OLMO_LOCAL_RANK_ENV_VAR}'")

    if os.environ.get(OLMO_SHARED_FS_ENV_VAR) != "1" and (
        os.environ.get(OLMO_FS_LOCAL_RANK_ENV_VAR) is None
        and os.environ.get(OLMO_LOCAL_RANK_ENV_VAR) is None
    ):
        raise OLMoEnvironmentError(
            f"Missing env var '{OLMO_FS_LOCAL_RANK_ENV_VAR}'/'{OLMO_LOCAL_RANK_ENV_VAR}' "
            f"for non-shared filesystem. If this is a shared filesystem you can set "
            f"'{OLMO_SHARED_FS_ENV_VAR}=1' instead."
        )

    if OLMO_NUM_NODES_ENV_VAR not in os.environ and OLMO_LOCAL_WORLD_SIZE_ENV_VAR not in os.environ:
        raise OLMoEnvironmentError(
            f"Missing either '{OLMO_NUM_NODES_ENV_VAR}' or "
            f"'{OLMO_LOCAL_WORLD_SIZE_ENV_VAR}' env vars"
        )


def get_node_hostname() -> str:
    """Get the hostname of the node."""
    import socket

    return socket.gethostname()


def is_distributed() -> bool:
    """
    Check if in a distributed context.
    """
    return dist.is_available() and dist.is_initialized()


def barrier(group: dist.ProcessGroup | None = None) -> None:
    """
    Wait for all ranks in the group.
    """
    if is_distributed():
        dist.barrier(group)


def get_rank(group: dist.ProcessGroup | None = None) -> int:
    """
    Get the rank within the process group.
    """
    if is_distributed():
        return dist.get_rank(group)
    return 0


def get_global_rank(group_rank: int, group: dist.ProcessGroup | None = None) -> int:
    """
    Translate a rank within a group into it's global rank.
    """
    if group is None or not is_distributed():
        return group_rank
    return dist.get_global_rank(group, group_rank)


def get_local_rank() -> int:
    """
    Get the local rank within the current node.

    .. warning::
        This relies on the environment variable ``LOCAL_RANK`` being set correctly, but
        will always return 0 if a distributed process group has not been initialized.

    :returns: The rank.
    """
    if is_distributed():
        return int(os.environ.get(OLMO_LOCAL_RANK_ENV_VAR) or 0)
    return 0


def get_fs_local_rank(group: dist.ProcessGroup | None = None) -> int:
    """
    Get the local rank per filesystem, meaning that, regardless of the number of nodes,
    if all ranks share the same filesystem then :func:`get_fs_local_rank()` will be equivalent
    to :func:`get_rank()`, but if nodes do not share the same filesystem then
    :func:`get_fs_local_rank()` will be equivalent to :func:`get_local_rank()`.

    .. warning::
        This relies on some environment variables to determine the correct rank.
        If you are using a shared filesystem across nodes, you can simply set the environment
        variable ``OLMO_SHARED_FS=1``. Otherwise you can set ``FS_LOCAL_RANK`` for each process.

        This will always return 0 if a distributed process group has not been initialized.

    :returns: The rank.
    """
    if not is_distributed():
        return 0
    if os.environ.get(OLMO_SHARED_FS_ENV_VAR) == "1":
        return int(os.environ.get(OLMO_FS_LOCAL_RANK_ENV_VAR) or get_rank(group))
    return int(os.environ.get(OLMO_FS_LOCAL_RANK_ENV_VAR) or get_local_rank())


def get_world_size(group: dist.ProcessGroup | None = None) -> int:
    """
    Get the world size of the default distributed process group.

    .. warning::
        This will always return 1 if a distributed group has not been initialized.
    """
    if is_distributed():
        return dist.get_world_size(group)
    return 1


def get_local_world_size() -> int:
    """
    Get the local world size within the default distributed process group.

    .. warning::
        This relies on the 'LOCAL_WORLD_SIZE' env var but will always return 1 if a distributed
        process group has not been initialized.

    :returns: The local world size.
    """
    if not is_distributed():
        return 1
    return int(os.environ[OLMO_LOCAL_WORLD_SIZE_ENV_VAR])


def get_num_nodes() -> int:
    """
    Get the number of nodes in the default distributed process group.

    .. warning::
        This relies on either the 'NUM_NODES' or 'LOCAL_WORLD_SIZE' env var, but will always
        return 1 if a distributed process group has not been initialized.

    :returns: The number of nodes.
    """
    if not is_distributed():
        return 1
    if OLMO_NUM_NODES_ENV_VAR in os.environ:
        return int(os.environ[OLMO_NUM_NODES_ENV_VAR])
    return get_world_size() // get_local_world_size()


V = TypeVar("V", bool, int, float, torch.Tensor)


def synchronize_value[V: (bool, int, float, torch.Tensor)](
    value: V, device: torch.device, src: int = 0, group: dist.ProcessGroup | None = None
) -> V:
    """
    Synchronize a value across the distributed process group.
    """
    if dist.is_available() and dist.is_initialized():
        is_tensor = isinstance(value, torch.Tensor)
        value_tensor = (
            move_to_device(value, device)
            if is_tensor
            else move_to_device(torch.tensor(value), device)
        )
        dist.broadcast(value_tensor, src, group=group)
        return value_tensor if is_tensor else value_tensor.item()  # type: ignore[bad-return]
    return value


def synchronize_flag(
    flag: bool, device: torch.device, group: dist.ProcessGroup | None = None
) -> bool:
    """
    Synchronize a boolean across the distributed process group.
    """
    return synchronize_value(flag, device, group=group)


def all_reduce_value[V: (bool, int, float, torch.Tensor)](
    value: V, device: torch.device, op=dist.ReduceOp.SUM, group: dist.ProcessGroup | None = None
) -> V:
    """
    All reduce a value across the distributed process group.
    """
    if dist.is_available() and dist.is_initialized():
        is_tensor = isinstance(value, torch.Tensor)
        value_tensor = (
            move_to_device(value, device)
            if is_tensor
            else move_to_device(torch.tensor(value), device)
        )
        dist.all_reduce(value_tensor, op=op, group=group)
        return value_tensor if is_tensor else value_tensor.item()  # type: ignore[bad-return]
    return value


T = TypeVar("T")


def broadcast_object[T](obj: T, src: int = 0, group: dist.ProcessGroup | None = None) -> T:
    """
    Broadcast an object using pickle to all ranks in the process group.
    """
    if not is_distributed():
        return obj

    object_list = [obj]
    dist.broadcast_object_list(object_list, src=src, group=group)
    return object_list[0]


def all_gather(tensor: torch.Tensor, group: dist.ProcessGroup | None = None) -> list[torch.Tensor]:
    """
    All-gather tensors from the whole group into a list.
    """
    if not is_distributed():
        return [tensor]

    shapes = all_gather_object(tensor.shape, group=group)
    output_list = [
        move_to_device(torch.zeros(shape, dtype=tensor.dtype), tensor.device) for shape in shapes
    ]
    dist.all_gather(output_list, tensor, group=group)
    return output_list


def all_gather_object[T](obj: T, group: dist.ProcessGroup | None = None) -> list[T]:
    """
    All-gather an object using pickle to all ranks in a process group.
    """
    if not is_distributed():
        return [obj]

    output_list = [obj] * get_world_size(group)
    dist.all_gather_object(output_list, obj, group=group)
    return output_list


def get_mesh_coordinates(mesh: "DeviceMesh", rank: int | None = None) -> list[int] | None:
    """
    Calculate the coordinates of a global rank on a device mesh.

    :param mesh: The device mesh.
    :param rank: The global rank. If ``None``, the current global rank is used.

    :return: The coordinates or ``None`` if the rank is not part of the mesh.
    """
    rank = rank if rank is not None else get_rank()
    rank_coords = (mesh.mesh == rank).nonzero()
    assert rank_coords.size(0) in (0, 1)
    return rank_coords[0].tolist() if rank_coords.size(0) > 0 else None


def backend_supports_cuda(backend: str | None = None) -> bool:
    """
    Check if a distributed backend supports CUDA tensors.
    """
    if backend is None and not is_distributed():
        return resolve("cuda").is_available()
    return "cuda" in backend_device_types(backend)


def backend_supports_cpu(backend: str | None = None) -> bool:
    """
    Check if a distributed backend supports CPU tensors.
    """
    if backend is None and not is_distributed():
        return True
    return "cpu" in backend_device_types(backend)


def get_reduce_divide_factor(world_size: int) -> float:
    factor: int = 1
    while world_size % factor == 0 and world_size / factor > factor:
        factor *= 2
    return float(factor)


def get_local_tensor(x: torch.Tensor) -> torch.Tensor:
    if isinstance(x, DTensor):
        x = x.to_local()
        # An `AsyncCollectiveTensor` might be returned, which means the local tensor is not ready
        # yet (i.e. communication is not finished). In this case we need to call `.wait()`
        # to wait the local tensor to be ready.
        if hasattr(x, "wait"):
            return x.wait()
        return x
    return x


def get_full_tensor(x: torch.Tensor) -> torch.Tensor:
    if isinstance(x, DTensor):
        return x.full_tensor()
    return x


def distribute_like(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if not isinstance(source, DTensor):
        return get_full_tensor(target)

    if isinstance(target, DTensor):
        if target.device_mesh == source.device_mesh and target.placements == source.placements:
            return target
        return target.redistribute(device_mesh=source.device_mesh, placements=source.placements)

    return distribute_tensor(target, device_mesh=source.device_mesh, placements=source.placements)


def do_n_at_a_time[T](
    f: Callable[[], T],
    *,
    n: int | None = None,
    process_group: dist.ProcessGroup | None = None,
    world_size: int | None = None,
    local_rank: int | None = None,
) -> T:
    """
    Call a function ``f`` in a distributed context from at most ``n`` ranks at a time.

    All ranks will eventually call the given function exactly once, at which point this function
    will return.

    :param f: The function to call from each rank.
    :param n: The level of concurrency, i.e. how many ranks are allowed to call ``f`` at once.
        This defaults to the number of nodes, in which case one rank from each node will
        call ``f`` at a time.
    :param process_group: The process group to use.
    """
    world_size = world_size if world_size is not None else get_world_size(process_group)
    local_rank = local_rank if local_rank is not None else get_rank(process_group)
    n = n if n is not None else get_num_nodes()
    group_count = math.ceil(world_size / n)
    group_rank = local_rank % group_count
    result: T | None = None
    for active_group in range(group_count):
        if group_rank == active_group:
            result = f()
        barrier(process_group)
    return cast("T", result)


class _HiddenTensor:
    def __init__(self, x: torch.Tensor):
        self.x = x

    @property
    def device(self) -> torch.device:
        return self.x.device

    def to(self, *args, **kwargs) -> "_HiddenTensor":
        return _HiddenTensor(self.x.to(*args, **kwargs))


def hide_from_torch(x: torch.Tensor) -> _HiddenTensor:
    return _HiddenTensor(x)


def unhide_from_torch(x: torch.Tensor | _HiddenTensor) -> torch.Tensor:
    if isinstance(x, _HiddenTensor):
        return x.x
    return x
