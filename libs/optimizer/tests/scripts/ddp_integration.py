"""Two-rank DDP integration check for ScheduleFree+ global loss reduction.

Run with::

    torchrun --standalone --nproc-per-node=2 tests/ddp_integration.py
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from lobotomy.optimizer import ScheduleFreeAdamW, ScheduleFreePlusAdamW


class _ScalarModel(torch.nn.Module):
    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.tensor([1.0], device=device, dtype=dtype))

    def forward(self) -> torch.Tensor:
        return self.parameter


def _check_optimizer(device: torch.device, dtype: torch.dtype, optimizer_type) -> None:
    model = DistributedDataParallel(_ScalarModel(device, dtype))
    optimizer = optimizer_type(
        model.parameters(),
        sf_beta=0.0,
        weight_decay=0.0,
        rolling_interval_length=10_000,
    )
    optimizer.set_train_mode()

    # The local losses differ, while DDP gives both ranks the gradient of their
    # mean. Algorithm 1 requires the loss in the Polyak quotient to be the same
    # mean, otherwise the replicated optimizer states immediately diverge.
    target = torch.tensor([0.0 if dist.get_rank() == 0 else -1.0], device=device)
    loss = 0.5 * (model() - target).square().sum()
    loss.backward()
    optimizer.latest_loss = loss.detach()

    expected_loss = (
        torch.tensor(1.25, device=device)
        if optimizer_type is ScheduleFreePlusAdamW
        else loss.detach()
    )
    expected_gradient = torch.tensor([1.5], device=device)
    torch.testing.assert_close(optimizer.latest_loss.to(device), expected_loss)
    torch.testing.assert_close(model.module.parameter.grad, expected_gradient.to(dtype))

    optimizer.step()
    gathered = [torch.empty_like(model.module.parameter) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, model.module.parameter.detach())
    for replica in gathered[1:]:
        torch.testing.assert_close(replica, gathered[0])
    for key in ("x", "z", "moment1_ema", "moment2_ema"):
        state = optimizer.state[model.module.parameter][key]
        assert state.dtype == torch.float32
        states = [torch.empty_like(state) for _ in range(dist.get_world_size())]
        dist.all_gather(states, state)
        for replica in states[1:]:
            torch.testing.assert_close(replica, states[0], rtol=0, atol=0)


def main() -> None:
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    dist.init_process_group(backend)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    try:
        for dtype in (torch.float32, torch.bfloat16):
            for optimizer_type in (ScheduleFreeAdamW, ScheduleFreePlusAdamW):
                _check_optimizer(device, dtype, optimizer_type)
        if dist.get_rank() == 0:
            print("two-rank DDP ScheduleFree+ integration passed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
