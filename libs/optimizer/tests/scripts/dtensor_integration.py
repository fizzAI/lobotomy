"""Two-rank DTensor integration check.

Run with::

    torchrun --standalone --nproc-per-node=2 tests/dtensor_integration.py
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from lobotomy.optimizer import Muon, SkipStepMuon
from lobotomy.optimizer.algorithms.newton_schulz import zeropower_via_newtonschulz5
from lobotomy.optimizer.algorithms.orthogonalization import orthogonalize
from lobotomy.optimizer.runtime.distributed import global_abs_sum, global_dot


def _distributed_parameter(value: torch.Tensor, mesh) -> torch.nn.Parameter:
    return torch.nn.Parameter(distribute_tensor(value, mesh, [Shard(0)]))


def _set_distributed_gradient(parameter, gradient: torch.Tensor, mesh) -> None:
    parameter.grad = distribute_tensor(gradient.detach().clone(), mesh, [Shard(0)])


def _assert_matches_local(distributed_parameter, local_parameter) -> None:
    torch.testing.assert_close(
        distributed_parameter.full_tensor(), local_parameter.detach(), rtol=2e-5, atol=2e-5
    )


def main() -> None:
    use_cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if use_cuda else "gloo")
    local_rank = int(os.environ["LOCAL_RANK"])
    if use_cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))

    try:
        value = torch.arange(24, device=device, dtype=torch.float32).reshape(4, 6)
        distributed = distribute_tensor(value, mesh, [Shard(0)])
        local = distributed.to_local()
        torch.testing.assert_close(
            global_dot(local, local, reference=distributed), (value * value).sum()
        )
        torch.testing.assert_close(global_abs_sum(local, reference=distributed), value.abs().sum())
        distributed_orthogonal = orthogonalize(
            local,
            zeropower_via_newtonschulz5,
            reference=distributed,
            device_mesh=mesh,
        )
        expected_orthogonal = zeropower_via_newtonschulz5(value)
        torch.testing.assert_close(
            distributed_orthogonal, expected_orthogonal.chunk(dist.get_world_size())[local_rank]
        )

        initial = torch.linspace(-0.5, 0.5, 24, device=device).reshape(4, 6)
        gradient = torch.arange(1, 25, device=device, dtype=torch.float32).reshape(4, 6)

        muon_distributed = _distributed_parameter(initial.clone(), mesh)
        muon_local = torch.nn.Parameter(initial.clone())
        muon_dt_optimizer = Muon(
            [muon_distributed],
            lr=0.02,
            mu=0.0,
            adjust_lr=None,
            weight_decay=0.0,
            distributed_mesh=mesh,
        )
        muon_local_optimizer = Muon([muon_local], lr=0.02, mu=0.0, adjust_lr=None, weight_decay=0.0)
        _set_distributed_gradient(muon_distributed, gradient, mesh)
        muon_local.grad = gradient.clone()
        muon_dt_optimizer.step()
        muon_local_optimizer.step()
        _assert_matches_local(muon_distributed, muon_local)

        skip_muon_distributed = _distributed_parameter(initial.clone(), mesh)
        skip_muon_local = torch.nn.Parameter(initial.clone())
        skip_muon_dt_optimizer = SkipStepMuon(
            [skip_muon_distributed],
            mu=0.95,
            nesterov=True,
            adjust_lr=None,
            weight_decay=0.0,
            distributed_mesh=mesh,
        )
        skip_muon_local_optimizer = SkipStepMuon(
            [skip_muon_local],
            mu=0.95,
            nesterov=True,
            adjust_lr=None,
            weight_decay=0.0,
        )
        for _ in range(8):
            skip_muon_gradient = skip_muon_distributed.full_tensor()
            _set_distributed_gradient(skip_muon_distributed, skip_muon_gradient, mesh)
            skip_muon_local.grad = skip_muon_local.detach().clone()
            skip_muon_dt_optimizer.step()
            skip_muon_local_optimizer.step()
            _assert_matches_local(skip_muon_distributed, skip_muon_local)

        if dist.get_rank() == 0:
            print("two-rank DTensor optimizer integration passed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
