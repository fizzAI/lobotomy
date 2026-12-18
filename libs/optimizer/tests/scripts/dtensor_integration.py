"""Two-rank DTensor integration check.

Run with::

    torchrun --standalone --nproc-per-node=2 tests/dtensor_integration.py
"""

from __future__ import annotations

import math
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from lobotomy.optimizer import (
    Muon,
    ScheduleFreeAdamW,
    ScheduleFreePlusAdamW,
    SkipStepMuon,
)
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


def _rank_local_report(global_loss: torch.Tensor) -> torch.Tensor:
    """Return distinct rank-local values whose mesh average is global_loss."""
    centered_rank = dist.get_rank() - (dist.get_world_size() - 1) / 2
    return global_loss + 0.2 * centered_rank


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

        adam_distributed = _distributed_parameter(initial.clone(), mesh)
        adam_local = torch.nn.Parameter(initial.clone())
        adam_dt_optimizer = ScheduleFreePlusAdamW(
            [adam_distributed], sf_beta=0.0, polyak_beta=0.0, weight_decay=0.0
        )
        adam_local_optimizer = ScheduleFreePlusAdamW(
            [adam_local], sf_beta=0.0, polyak_beta=0.0, weight_decay=0.0
        )
        for _ in range(8):
            adam_gradient = adam_distributed.full_tensor()
            _set_distributed_gradient(adam_distributed, adam_gradient, mesh)
            adam_local.grad = adam_local.detach().clone()
            expected_loss = 0.5 * adam_local.square().sum()
            adam_dt_optimizer.latest_loss = _rank_local_report(expected_loss)
            adam_local_optimizer.latest_loss = expected_loss
            torch.testing.assert_close(
                adam_dt_optimizer.latest_loss, adam_local_optimizer.latest_loss
            )
            adam_dt_optimizer.step()
            adam_local_optimizer.step()
            _assert_matches_local(adam_distributed, adam_local)
        assert math.isclose(
            adam_dt_optimizer.polyak_eta,
            adam_local_optimizer.polyak_eta,
            rel_tol=1e-6,
        )

        # Low-precision parameters must retain FP32 sharded optimizer state,
        # including across checkpoint loading and train/eval swaps.
        for optimizer_type in (ScheduleFreeAdamW, ScheduleFreePlusAdamW):
            bf16_initial = initial.to(torch.bfloat16)
            dt_parameter = _distributed_parameter(bf16_initial.clone(), mesh)
            reference_parameter = torch.nn.Parameter(bf16_initial.float())
            kwargs = dict(lr=0.0025, betas=(0.9, 0.999), weight_decay=5)
            dt_optimizer = optimizer_type([dt_parameter], **kwargs)
            reference_optimizer = optimizer_type([reference_parameter], **kwargs)
            dt_optimizer.train()
            reference_optimizer.train()
            for _ in range(8):
                bf16_gradient = gradient.to(torch.bfloat16)
                _set_distributed_gradient(dt_parameter, bf16_gradient, mesh)
                reference_parameter.grad = bf16_gradient.float()
                with torch.no_grad():
                    reference_parameter.copy_(dt_parameter.full_tensor().float())
                dt_optimizer.latest_loss = 1.0
                reference_optimizer.latest_loss = 1.0
                dt_optimizer.step()
                reference_optimizer.step()
                torch.testing.assert_close(
                    dt_parameter.full_tensor(),
                    reference_parameter.to(torch.bfloat16),
                    rtol=0,
                    atol=0,
                )
                for key in ("x", "z", "moment1_ema", "moment2_ema"):
                    state = dt_optimizer.state[dt_parameter][key]
                    assert state.dtype == torch.float32
                    assert state.placements == dt_parameter.placements
                    torch.testing.assert_close(
                        state.full_tensor(),
                        reference_optimizer.state[reference_parameter][key],
                        rtol=2e-6,
                        atol=1e-7,
                    )

            saved_state = dt_optimizer.state_dict()
            restored_parameter = _distributed_parameter(bf16_initial.clone(), mesh)
            restored_optimizer = optimizer_type([restored_parameter], **kwargs)
            restored_optimizer.load_state_dict(saved_state)
            for key in ("x", "z", "moment1_ema", "moment2_ema"):
                torch.testing.assert_close(
                    restored_optimizer.state[restored_parameter][key].full_tensor(),
                    dt_optimizer.state[dt_parameter][key].full_tensor(),
                    rtol=0,
                    atol=0,
                )
            restored_optimizer.train()
            torch.testing.assert_close(
                restored_parameter.full_tensor(),
                dt_parameter.full_tensor(),
                rtol=0,
                atol=0,
            )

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
