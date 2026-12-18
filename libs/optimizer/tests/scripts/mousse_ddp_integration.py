"""DDP parity and real DTensor rejection.

Run: torchrun --standalone --nproc-per-node=2 tests/mousse_ddp_integration.py
"""

import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.nn.parallel import DistributedDataParallel

from lobotomy.optimizer import Mousse


def main():
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = (
        torch.device("cuda", int(os.environ["LOCAL_RANK"])) if use_cuda else torch.device("cpu")
    )
    dist.init_process_group("nccl" if use_cuda else "gloo")
    try:
        torch.manual_seed(42)
        model = torch.nn.Linear(4, 3).to(device)
        reference = torch.nn.Linear(4, 3).to(device)
        reference.load_state_dict(model.state_dict())
        ddp = DistributedDataParallel(model, device_ids=[device.index] if use_cuda else None)
        optimizer = Mousse(ddp.parameters(), precondition_frequency=2)
        expected = Mousse(reference.parameters(), precondition_frequency=2)
        for step in range(5):
            optimizer.zero_grad()
            expected.zero_grad()
            inputs = torch.arange(8, device=device, dtype=torch.float32).reshape(2, 4) / 8
            local_inputs = inputs + dist.get_rank() * 0.3 + step * 0.01
            ddp(local_inputs).square().mean().backward()
            # The single-process baseline computes the mean of every rank's loss.
            loss = (
                sum(
                    reference(inputs + rank * 0.3 + step * 0.01).square().mean()
                    for rank in range(dist.get_world_size())
                )
                / dist.get_world_size()
            )
            loss.backward()
            optimizer.step()
            expected.step()
            for p, q in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-5)
                replicas = [torch.empty_like(p) for _ in range(dist.get_world_size())]
                dist.all_gather(replicas, p.detach())
                for replica in replicas:
                    torch.testing.assert_close(replica, p, rtol=0, atol=0)
                for value in optimizer.state[p].values():
                    if isinstance(value, torch.Tensor):
                        replicas = [torch.empty_like(value) for _ in range(dist.get_world_size())]
                        dist.all_gather(replicas, value)
                        for replica in replicas:
                            torch.testing.assert_close(replica, value, rtol=0, atol=0)

        mesh = init_device_mesh(device.type, (dist.get_world_size(),))
        for placement in (Replicate(), Shard(0)):
            dt = distribute_tensor(torch.ones(4, 4, device=device), mesh, [placement])
            assert isinstance(dt, DTensor)
            dt_param = torch.nn.Parameter(dt)
            try:
                Mousse([dt_param])
            except ValueError as error:
                assert "DTensor" in str(error)
            else:
                raise AssertionError("DTensor construction should fail")
            ordinary = torch.nn.Parameter(torch.ones(4, 4, device=device))
            opt = Mousse([ordinary])
            if isinstance(placement, Replicate):
                ordinary.grad = dt
                try:
                    opt.step()
                except ValueError as error:
                    assert "DTensor" in str(error)
                else:
                    raise AssertionError("DTensor gradient should fail")
                assert not opt.state
                ordinary.grad = None
            try:
                opt.add_param_group({"params": [dt_param], "algorithm": "adamw"})
            except ValueError as error:
                assert "DTensor" in str(error)
            else:
                raise AssertionError("DTensor add_param_group should fail")
            assert len(opt.param_groups) == 1
            # Also exercise preflight when a caller changes a group manually.
            ordinary.grad = torch.ones_like(ordinary)
            opt.param_groups[0]["params"].append(dt_param)
            try:
                opt.step()
            except ValueError as error:
                assert "DTensor" in str(error)
            else:
                raise AssertionError("DTensor step should fail")
            assert not opt.state
            torch.testing.assert_close(ordinary, torch.ones_like(ordinary))
        if dist.get_rank() == 0:
            print("Mousse two-rank DDP parity and DTensor rejection passed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
