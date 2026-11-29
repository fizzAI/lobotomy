import logging

from torch.distributed import DeviceMesh, ProcessGroup, init_device_mesh

from lobotomy.config import StrEnum
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.distributed import get_world_size

from .data_parallel import DataParallelConfig, DataParallelType, DPMeshDimName

__all__ = [
    "DPMeshDimName",
    "DataParallelConfig",
    "DataParallelType",
    "MeshDimName",
    "build_world_mesh",
    "get_device_mesh_info",
    "get_dp_mesh",
    "get_dp_model_mesh",
    "get_dp_process_group",
    "get_dp_shard_mesh",
    "get_world_mesh",
]

log = logging.getLogger(__name__)


class MeshDimName(StrEnum):
    """
    ``DeviceMesh`` dimension names for data parallelism.

    These are the dimension names you will find in the mesh created by
    :func:`build_world_mesh`.
    """

    dp = "dp"
    """
    Data parallel (DP).
    """

    dp_replicate = DPMeshDimName.replicate
    """
    The DP dimension over which the model is replicated.
    """

    dp_shard = DPMeshDimName.shard
    """
    The DP dimension over which the model is sharded.
    """


class _WorldMeshState:
    """
    The process-wide world mesh, built once by :func:`build_world_mesh()`.
    """

    mesh: DeviceMesh | None = None


_world_mesh = _WorldMeshState()


def get_world_mesh() -> DeviceMesh | None:
    """
    Get the global world mesh built with :meth:`build_world_mesh()`.
    """
    return _world_mesh.mesh


def build_world_mesh(
    *,
    dp: DataParallelConfig | None = None,
    device_type: str | None = None,
) -> DeviceMesh:
    """
    Build a :class:`~torch.distributed.device_mesh.DeviceMesh` for data parallelism.

    .. seealso::
        Pass the mesh created by this function to any of the ``get_*_mesh()`` functions in
        this module to get the right sub-mesh.

        - :func:`get_dp_model_mesh()` gives you the 1 or 2D sub-mesh suitable for data parallel
          *model* wrappers like FSDP(2) or DDP.
        - :func:`get_dp_mesh()` gives you the 1D sub-mesh suitable for configuring *data loaders*.

    :param dp: Data parallel config. Omit for a plain 1D data parallel mesh.
    :param device_type: The device type.

    :returns: The world mesh.
    """
    if _world_mesh.mesh is not None:
        raise RuntimeError("world mesh already exists! You can only call 'build_world_mesh' once!")

    device_type = device_type or get_default_device().type
    world_size = get_world_size()

    if dp is None or dp.name != DataParallelType.hsdp:
        mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=(MeshDimName.dp,))
    else:
        num_replicas, shard_degree = dp.get_replicate_and_shard_degree(world_size)
        mesh = init_device_mesh(
            device_type,
            (num_replicas, shard_degree),
            mesh_dim_names=(MeshDimName.dp_replicate, MeshDimName.dp_shard),
        )

    log.info("Built %s", get_device_mesh_info(mesh))

    # Ensure data parallel process group is created here.
    get_dp_process_group(mesh)

    _world_mesh.mesh = mesh

    return mesh


def get_device_mesh_info(device_mesh: DeviceMesh) -> str:
    """
    Get a human-readable string representation of a ``DeviceMesh``.

    :param device_mesh: The device mesh to get info for.
    """
    shape: str
    if device_mesh.mesh_dim_names is not None:
        shape = ", ".join(
            f"{dim_name}={d}"
            for dim_name, d in zip(device_mesh.mesh_dim_names, device_mesh.shape, strict=False)
        )
    else:
        shape = ", ".join(f"{d}" for d in device_mesh.shape)
    if device_mesh.ndim == 1:
        shape += ","
    return f"{device_mesh.ndim}D device mesh with shape ({shape})"


def _dp_dim_names(device_mesh: DeviceMesh) -> tuple[str, ...]:
    if (dim_names := device_mesh.mesh_dim_names) is None:
        raise RuntimeError("could not determine DP sub-mesh without dimension names")
    return tuple(name for name in dim_names if name.startswith("dp"))


def get_dp_model_mesh(device_mesh: DeviceMesh) -> DeviceMesh:
    """
    Get the right sub-mesh for a data parallel model wrapper like FSDP or DDP from a
    ``DeviceMesh`` created by :func:`build_world_mesh()`.

    .. important::
        You should use :func:`get_dp_mesh()` instead for getting the sub-mesh to assign ranks
        to data loading workers. In many cases these two functions will return the same result,
        but there are cases where they could be different.

    :param device_mesh: The world mesh created by :func:`build_world_mesh()`.
    """
    return device_mesh[_dp_dim_names(device_mesh)]


def get_dp_mesh(device_mesh: DeviceMesh) -> DeviceMesh:
    """
    Get the data parallel sub-mesh from a ``DeviceMesh`` created by :func:`build_world_mesh()`.

    .. important::
        This is the mesh that should be used to assign ranks to data loading workers,
        however you should use :func:`get_dp_model_mesh()` to get the mesh for DDP/FSDP.

    :param device_mesh: The world mesh created by :func:`build_world_mesh()`.
    """
    return device_mesh[_dp_dim_names(device_mesh)]


def get_dp_process_group(device_mesh: DeviceMesh) -> ProcessGroup:
    """
    Get the data parallel process group associated with a ``DeviceMesh``
    created from :func:`build_world_mesh()`.

    Like :func:`get_dp_mesh()`, this should be used for data loading, but not necessarily for
    data parallel model wrappers.

    :param device_mesh: The world mesh created by :func:`build_world_mesh()`.
    """
    dp_mesh = get_dp_mesh(device_mesh)
    if len(dp_mesh.shape) > 1:
        # DeviceMesh has no public flatten, and this is the only way to get 1D from the 2D mesh.
        return dp_mesh._flatten(mesh_dim_name=MeshDimName.dp).get_group()  # noqa: SLF001
    return dp_mesh.get_group()


def get_dp_shard_mesh(device_mesh: DeviceMesh) -> DeviceMesh:
    """
    Get the data parallel shard sub-mesh associated with a ``DeviceMesh``
    created from :func:`build_world_mesh()`.

    :param device_mesh: The world mesh created by :func:`build_world_mesh()`.
    """
    if (dim_names := device_mesh.mesh_dim_names) is None:
        raise RuntimeError(
            "could not determine data parallel shard sub-mesh without dimension names"
        )
    if MeshDimName.dp_shard in dim_names:
        return device_mesh[MeshDimName.dp_shard]
    raise RuntimeError(
        f"could not determine data parallel shard sub-mesh from mesh with dimensions {dim_names}"
    )
