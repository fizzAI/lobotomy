"""Run with torchrun --standalone --nproc-per-node=2 tests/mechanic_dtensor_integration.py."""

import copy
import math
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from lobotomy.optimizer import MechanicAdamW, MechanicMuon


def check_ddp(device, *, hyperball=False):
    """Synchronized gradients produce identical tuner states on every rank."""
    torch.manual_seed(7)
    model = torch.nn.Linear(6, 4).to(device)
    ddp_kwargs = {"device_ids": [device.index]} if device.type == "cuda" else {}
    model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)
    options = {"weight_decay_mode": "hyperball"} if hyperball else {}
    optimizer = MechanicAdamW(model.parameters(), s_init=0.01, **options)
    radius = model.module.weight.detach().norm()
    inputs = torch.ones(3, 6, device=device) * (dist.get_rank() + 1)
    for _ in range(5):
        optimizer.zero_grad()
        model(inputs).square().mean().backward()
        optimizer.step()
        scales = [torch.empty_like(optimizer.scale_factors) for _ in range(dist.get_world_size())]
        dist.all_gather(scales, optimizer.scale_factors)
        for scale in scales:
            torch.testing.assert_close(scale, optimizer.scale_factors, rtol=0, atol=0)
        if hyperball:
            torch.testing.assert_close(model.module.weight.detach().norm(), radius)


def main():
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if use_cuda else "gloo")
    device = (
        torch.device("cuda", int(os.environ["LOCAL_RANK"])) if use_cuda else torch.device("cpu")
    )
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    try:
        for optimizer_type in (MechanicAdamW, MechanicMuon):
            for store_delta in (True, False):
                for weight_decay_mode in ("adamw", "hyperball"):
                    initial = torch.linspace(-0.5, 0.5, 24, device=device).reshape(4, 6)
                    p = torch.nn.Parameter(distribute_tensor(initial.clone(), mesh, [Shard(0)]))
                    q = torch.nn.Parameter(initial.clone())
                    kwargs = {"ns_method": "standard"} if optimizer_type is MechanicMuon else {}
                    options = dict(
                        s_init=0.01,
                        store_delta=store_delta,
                        weight_decay_mode=weight_decay_mode,
                        **kwargs,
                    )
                    distributed = optimizer_type([p], **options)
                    local = optimizer_type([q], **options)
                    for step in range(12):
                        gradient = torch.sin(initial + step / 10)
                        p.grad = distribute_tensor(gradient.clone(), mesh, [Shard(0)])
                        q.grad = gradient.clone()
                        distributed.step()
                        local.step()
                        if step == 0 and weight_decay_mode == "hyperball":
                            # Matrix DTensors must not be rejected; every rank
                            # stores the full matrix's Frobenius norm as radius.
                            assert math.isclose(
                                distributed.base_optimizer.state[p]["hyperball_radius"],
                                initial.float().norm().item(),
                                rel_tol=2e-6,
                            )
                        torch.testing.assert_close(
                            p.full_tensor(), q.detach(), rtol=2e-5, atol=2e-5
                        )
                        torch.testing.assert_close(
                            distributed.scale_factors, local.scale_factors, rtol=2e-5, atol=2e-7
                        )
                        if weight_decay_mode == "hyperball":
                            torch.testing.assert_close(
                                p.full_tensor().norm(), initial.float().norm(), rtol=2e-5, atol=2e-5
                            )
                        if step == 5:
                            distributed.load_state_dict(copy.deepcopy(distributed.state_dict()))
                            local.load_state_dict(copy.deepcopy(local.state_dict()))
        check_ddp(device)
        check_ddp(device, hyperball=True)
        if dist.get_rank() == 0:
            print("Mechanic two-rank DTensor and DDP integration passed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
