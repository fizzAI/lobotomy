"""Two-rank Hyperball DDP, DTensor, and FSDP2 checks.

Run: torchrun --standalone --nproc-per-node=2 tests/hyperball_integration.py
"""

import copy
import math
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.nn.parallel import DistributedDataParallel

from lobotomy.optimizer import (
    AdamW,
    Lion,
    MechanicAdamW,
    MechanicMuon,
    Muon,
    ScheduleFreeAdamW,
    ScheduleFreePlusAdamW,
    SkipStepMuon,
)
from lobotomy.optimizer.runtime.distributed import is_dtensor

# Per-optimizer parameter-state tensors that must stay replica/shard-consistent.
_OPTIMIZER_STATE_KEYS = {
    AdamW: ("moment1_ema", "moment2_ema"),
    Lion: ("moment1_ema",),
    Muon: ("momentum_buffer",),
    ScheduleFreeAdamW: ("x", "z", "moment1_ema", "moment2_ema"),
    ScheduleFreePlusAdamW: ("x", "z", "moment1_ema", "moment2_ema"),
    MechanicAdamW: ("reference", "delta"),
    MechanicMuon: ("reference", "delta"),
}

_SCHEDULER_FREE = (ScheduleFreeAdamW, ScheduleFreePlusAdamW)


class MatrixModel(torch.nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.weight = torch.nn.Parameter(initial.clone())

    def forward(self):
        return self.weight


def _make_optimizer(optimizer_type, params):
    kwargs = dict(lr=0.02, betas=(0.9, 0.999), weight_decay_mode="hyperball")
    if optimizer_type in (MechanicAdamW, MechanicMuon):
        kwargs["s_init"] = 0.05
    return optimizer_type(params, **kwargs)


def _base_state(optimizer, parameter):
    """Return the state that owns ``hyperball_radius`` for this optimizer."""
    base = getattr(optimizer, "base_optimizer", optimizer)
    return base.state.get(parameter, {})


def check_ddp(device, optimizer_type):
    initial = torch.arange(1, 13, device=device).reshape(3, 4).to(torch.bfloat16) / 8
    model = DistributedDataParallel(MatrixModel(initial))
    optimizer = _make_optimizer(optimizer_type, model.parameters())
    target = torch.full_like(initial, -0.25 * dist.get_rank())
    keys = _OPTIMIZER_STATE_KEYS[optimizer_type]
    for _ in range(4):
        optimizer.zero_grad()
        loss = (model().float() - target.float()).square().mean()
        loss.backward()
        optimizer.latest_loss = loss.detach()
        optimizer.step()
        weight = model.module.weight.detach()
        state = optimizer.state[model.module.weight]
        base = _base_state(optimizer, model.module.weight)
        for tensor in (
            [weight]
            + [state[key] for key in keys]
            + [
                value
                for value in list(state.values()) + list(base.values())
                if isinstance(value, torch.Tensor) and value.numel() > 1
            ]
        ):
            replicas = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
            dist.all_gather(replicas, tensor)
            for replica in replicas[1:]:
                torch.testing.assert_close(replica, replicas[0], rtol=0, atol=0)
        radius = base["hyperball_radius"]
        if optimizer_type in _SCHEDULER_FREE:
            # Only Schedule-Free's base iterate is projected; it stays FP32.
            assert math.isclose(state["z"].norm().item(), radius, rel_tol=2e-6)
        else:
            # BF16 parameters round the projection; the norm stays at the
            # radius up to one BF16 rounding of each element.
            assert math.isclose(weight.float().norm().item(), radius, rel_tol=2e-2)


def check_dtensor(device, mesh, optimizer_type):
    initial = torch.arange(1, 25, device=device).reshape(4, 6).to(torch.bfloat16) / 8
    parameter = torch.nn.Parameter(distribute_tensor(initial.clone(), mesh, [Shard(0)]))
    reference_parameter = torch.nn.Parameter(initial.clone())
    optimizer = _make_optimizer(optimizer_type, [parameter])
    reference = _make_optimizer(optimizer_type, [reference_parameter])
    keys = _OPTIMIZER_STATE_KEYS[optimizer_type]
    for step in range(8):
        gradient = torch.arange(1, 25, device=device).reshape(4, 6).to(torch.bfloat16)
        # Unequal shard norms expose accidental normalization of local shards.
        gradient[2:] *= 3
        gradient *= -1 if step % 3 == 0 else 1
        parameter.grad = distribute_tensor(gradient.clone(), mesh, [Shard(0)])
        reference_parameter.grad = gradient.clone()
        optimizer.latest_loss = reference.latest_loss = 10.0
        optimizer.step()
        reference.step()
        torch.testing.assert_close(parameter.full_tensor(), reference_parameter, rtol=0, atol=0)
        state = optimizer.state[parameter]
        for key in keys:
            value = state[key]
            assert value.dtype == torch.float32 or value.dtype == parameter.dtype
            assert value.placements == parameter.placements
            torch.testing.assert_close(
                value.full_tensor(),
                reference.state[reference_parameter][key],
                rtol=2e-6,
                atol=1e-7,
            )
        assert math.isclose(
            _base_state(optimizer, parameter)["hyperball_radius"],
            initial.float().norm().item(),
            rel_tol=2e-6,
        )
        if optimizer_type is ScheduleFreePlusAdamW:
            assert math.isclose(optimizer.polyak_eta, reference.polyak_eta, rel_tol=2e-6), (
                step,
                optimizer.polyak_eta,
                reference.polyak_eta,
            )

    saved = copy.deepcopy(optimizer.state_dict())
    restored_parameter = torch.nn.Parameter(distribute_tensor(initial.clone(), mesh, [Shard(0)]))
    restored = _make_optimizer(optimizer_type, [restored_parameter])
    restored.load_state_dict(saved)
    if hasattr(restored, "train"):
        # Schedule-Free's train/eval swap restores the trained query iterate.
        restored.train()
    else:
        # Optimizer checkpoints exclude parameters; reload the trained weights
        # as a model reload would.
        with torch.no_grad():
            restored_parameter.copy_(parameter.detach())
    torch.testing.assert_close(
        restored_parameter.full_tensor(), parameter.full_tensor(), rtol=0, atol=0
    )
    restored_parameter.grad = distribute_tensor(gradient.clone(), mesh, [Shard(0)])
    parameter.grad = distribute_tensor(gradient.clone(), mesh, [Shard(0)])
    optimizer.latest_loss = restored.latest_loss = 10.0
    optimizer.step()
    restored.step()
    torch.testing.assert_close(
        restored_parameter.full_tensor(), parameter.full_tensor(), rtol=0, atol=0
    )


def check_muon_adamw_dtensor(device, mesh, optimizer_type):
    """Explicit AdamW groups project whole matrices, including mixed batches."""
    for dtype in (torch.float32, torch.bfloat16):
        shapes = ((4, 6), (6,), (4, 6), (3, 6))
        initial = [
            torch.arange(1, math.prod(shape) + 1, device=device).reshape(shape).to(dtype) / 8
            for shape in shapes
        ]
        # Keep one matrix local and interleave a vector to exercise filtering
        # references alongside radii and updates in the Hyperball wrapper.
        parameters = [
            torch.nn.Parameter(
                value.clone() if index == 2 else distribute_tensor(value.clone(), mesh, [Shard(0)])
            )
            for index, value in enumerate(initial)
        ]
        references = [torch.nn.Parameter(value.clone()) for value in initial]
        optimizer = _make_optimizer(optimizer_type, [{"params": parameters, "algorithm": "adamw"}])
        reference = _make_optimizer(optimizer_type, [{"params": references, "algorithm": "adamw"}])
        for step in range(4):
            for parameter, local_parameter, value in zip(parameters, references, initial):
                gradient = torch.cos(value.float() + step).to(dtype)
                parameter.grad = (
                    distribute_tensor(gradient.clone(), mesh, [Shard(0)])
                    if is_dtensor(parameter)
                    else gradient.clone()
                )
                local_parameter.grad = gradient.clone()
            optimizer.latest_loss = reference.latest_loss = 10.0
            optimizer.step()
            reference.step()
            for parameter, local_parameter, value in zip(parameters, references, initial):
                result = parameter.full_tensor() if is_dtensor(parameter) else parameter
                torch.testing.assert_close(result, local_parameter, rtol=2e-6, atol=1e-7)
                for key in ("moment1_ema", "moment2_ema"):
                    state = optimizer.state[parameter][key]
                    actual = state.full_tensor() if is_dtensor(state) else state
                    torch.testing.assert_close(actual, reference.state[local_parameter][key])
                if parameter.ndim == 2:
                    radius = optimizer.state[parameter]["hyperball_radius"]
                    assert math.isclose(radius, value.float().norm().item(), rel_tol=2e-6)
                    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-6
                    assert math.isclose(result.float().norm().item(), radius, rel_tol=tolerance)


def check_fsdp2(device, mesh, optimizer_type, *, adamw_group=False):
    """Hyperball under real FSDP2 ``fully_shard`` parameters and gradients."""
    from torch.distributed.fsdp import fully_shard

    initial = torch.arange(1, 25, device=device).reshape(4, 6).to(torch.bfloat16) / 8
    model = MatrixModel(initial.clone())
    fully_shard(model, mesh=mesh)
    parameter = model.weight
    assert is_dtensor(parameter)
    reference_parameter = torch.nn.Parameter(initial.clone())
    parameters = model.parameters()
    reference_parameters = [reference_parameter]
    if adamw_group:
        parameters = [{"params": list(parameters), "algorithm": "adamw"}]
        reference_parameters = [{"params": reference_parameters, "algorithm": "adamw"}]
    optimizer = _make_optimizer(optimizer_type, parameters)
    reference = _make_optimizer(optimizer_type, reference_parameters)
    for _ in range(6):
        model.zero_grad()
        reference.zero_grad()
        # The loss value is reported identically on both runs; the per-element
        # gradient of square().mean() is exact regardless of its reduction.
        loss = model().float().square().mean()
        reference_loss = reference_parameter.float().square().mean()
        optimizer.latest_loss = reference.latest_loss = 10.0
        loss.backward()
        reference_loss.backward()
        optimizer.step()
        reference.step()
        torch.testing.assert_close(parameter.full_tensor(), reference_parameter, rtol=0, atol=0)
        assert math.isclose(
            _base_state(optimizer, parameter)["hyperball_radius"],
            initial.float().norm().item(),
            rel_tol=2e-6,
        )


def main():
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = (
        torch.device("cuda", int(os.environ["LOCAL_RANK"])) if use_cuda else torch.device("cpu")
    )
    dist.init_process_group("nccl" if use_cuda else "gloo")
    try:
        mesh = init_device_mesh(device.type, (dist.get_world_size(),))
        optimizer_types = (
            AdamW,
            Lion,
            Muon,
            ScheduleFreeAdamW,
            ScheduleFreePlusAdamW,
            MechanicAdamW,
            MechanicMuon,
        )
        for optimizer_type in optimizer_types:
            check_ddp(device, optimizer_type)
            check_dtensor(device, mesh, optimizer_type)
            check_fsdp2(device, mesh, optimizer_type)
        for optimizer_type in (Muon, SkipStepMuon):
            check_muon_adamw_dtensor(device, mesh, optimizer_type)
            check_fsdp2(device, mesh, optimizer_type, adamw_group=True)
        if dist.get_rank() == 0:
            print("two-rank Hyperball DDP/DTensor/FSDP2 integration passed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
