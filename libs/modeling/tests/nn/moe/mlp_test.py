import pytest
import torch
import torch.distributed as dist

from lobotomy.modeling.distributed.parallel import (
    ExpertParallelConfig,
    build_expert_parallel_mesh,
    get_ep_mesh,
)
from lobotomy.modeling.nn.moe.mlp import DroplessMoEMLP, MoEMLP
from lobotomy.modeling.testing import (
    requires_gpu,
    requires_grouped_gemm,
    requires_multi_gpu,
    run_distributed_test,
)
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.distributed import get_local_tensor


@requires_gpu
def test_mlp():
    mlp = MoEMLP(
        d_model=128, hidden_size=256, num_experts=2, init_device="cuda", dtype=torch.bfloat16
    )
    x = torch.randn(2, 3, 128, device="cuda", dtype=torch.bfloat16)
    out = mlp(x)
    assert out.shape == (2, 3, 128)


@requires_gpu
@requires_grouped_gemm
def test_dropless_mlp():
    mlp = DroplessMoEMLP(
        d_model=128, hidden_size=256, num_experts=2, init_device="cuda", dtype=torch.bfloat16
    )
    x = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16)
    tokens_per_expert = torch.tensor([3, 2], device="cuda")
    out = mlp(x, tokens_per_expert)
    assert out.shape == (5, 128)


def run_mlp_with_expert_parallelism():
    world_mesh = build_expert_parallel_mesh(ExpertParallelConfig(degree=dist.get_world_size()))
    ep_mesh = get_ep_mesh(world_mesh)

    mlp = MoEMLP(
        d_model=128,
        hidden_size=256,
        num_experts=dist.get_world_size() * 2,
        init_device="meta",
        dtype=torch.bfloat16,
    )
    mlp.apply_ep(ep_mesh)
    mlp.to_empty(device=get_default_device())
    assert get_local_tensor(mlp.w1).shape == (2 * 128, 256)

    x = torch.randn(2, 3, 128, device="cuda", dtype=torch.bfloat16)
    out = mlp(x)

    assert out.shape == (2, 3, 128)


@requires_multi_gpu
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_mlp_with_expert_parallelism():
    run_distributed_test(run_mlp_with_expert_parallelism, backend="nccl", start_method="spawn")


def run_dropless_mlp_with_expert_parallelism():
    world_mesh = build_expert_parallel_mesh(ExpertParallelConfig(degree=dist.get_world_size()))
    ep_mesh = get_ep_mesh(world_mesh)

    mlp = DroplessMoEMLP(
        d_model=128,
        hidden_size=256,
        num_experts=dist.get_world_size() * 2,
        init_device="meta",
        dtype=torch.bfloat16,
    )
    mlp.apply_ep(ep_mesh)
    mlp.to_empty(device=get_default_device())
    assert get_local_tensor(mlp.w1).shape == (2 * 256, 128)

    x = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16)
    tokens_per_expert = torch.tensor([2, 3], device="cuda")
    out = mlp(x, tokens_per_expert)

    assert out.shape == (5, 128)


@requires_multi_gpu
@requires_grouped_gemm
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_dropless_mlp_with_expert_parallelism():
    run_distributed_test(
        run_dropless_mlp_with_expert_parallelism, backend="nccl", start_method="spawn"
    )
