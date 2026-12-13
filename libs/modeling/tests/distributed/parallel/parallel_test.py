import math

import pytest
import torch

from lobotomy.modeling.distributed.parallel import (
    build_world_mesh,
    get_dp_mesh,
    get_dp_model_mesh,
    get_world_mesh,
)
from lobotomy.modeling.distributed.parallel.data_parallel import (
    DataParallelConfig,
    DataParallelType,
)
from lobotomy.modeling.testing import run_distributed_test
from lobotomy.modeling.testing.utils import requires_multi_gpu
from lobotomy.runtime.distributed import get_world_size

# Every test spawns one torch process per rank via run_distributed_test.
pytestmark = [pytest.mark.cpu_intensive, pytest.mark.memory_intensive]


def _build_and_check_world_mesh(dp_degree, dp_type):
    """Helper that is executed on each rank under ``run_distributed_test``."""

    dp_cfg = DataParallelConfig(name=dp_type) if dp_degree > 0 else None

    # Build the mesh
    mesh = build_world_mesh(dp=dp_cfg)
    assert get_world_mesh() is mesh

    expected_dp_world_size = get_world_size()

    assert mesh.mesh_dim_names is not None
    dims_map = dict(zip(mesh.mesh_dim_names, mesh.shape, strict=False))

    # Check root device_mesh dimensions exist and have correct values
    if dp_degree > 0:
        # HSDP splits DP into `dp_replicate` and `dp_shard` dimensions.
        if dp_cfg is not None and dp_cfg.name == DataParallelType.hsdp:
            # Expect the product of replicate and shard dims to equal the DP world size.
            assert dims_map["dp_replicate"] * dims_map["dp_shard"] == expected_dp_world_size
        else:
            assert dims_map["dp"] == expected_dp_world_size

    # Check sub-meshes can be accessed
    if dp_degree > 0:  # special case for DP mesh
        dp_mesh = get_dp_mesh(mesh)
        assert math.prod(dp_mesh.shape) == expected_dp_world_size

        dp_model_mesh = get_dp_model_mesh(mesh)
        assert math.prod(dp_model_mesh.shape) == expected_dp_world_size


PARALLEL_MESH_TESTCONFIGS = [
    pytest.param(2, 2, id="dp_only"),
]


@pytest.mark.parametrize("dp_type", [DataParallelType.fsdp, DataParallelType.hsdp])
@pytest.mark.parametrize(("dp", "world_size"), PARALLEL_MESH_TESTCONFIGS)
def test_build_world_mesh_cpu(dp_type: DataParallelType, dp: int, world_size: int):
    run_distributed_test(
        _build_and_check_world_mesh,
        backend="gloo",
        world_size=world_size,
        func_args=(dp, dp_type),
        start_method="spawn",
    )


@requires_multi_gpu
@pytest.mark.parametrize("dp_type", [DataParallelType.fsdp, DataParallelType.hsdp])
@pytest.mark.parametrize(("dp", "world_size"), PARALLEL_MESH_TESTCONFIGS)
def test_build_world_mesh_gpu(dp_type: DataParallelType, dp: int, world_size: int):
    if torch.cuda.device_count() < world_size:
        available = torch.cuda.device_count()
        pytest.skip(
            f"Not enough GPUs available for this test (req: {world_size}, avail: {available})"
        )

    run_distributed_test(
        _build_and_check_world_mesh,
        backend="nccl",
        world_size=world_size,
        func_args=(dp, dp_type),
    )
