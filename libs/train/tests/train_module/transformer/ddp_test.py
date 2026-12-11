import torch
import torch.distributed as dist
from torch.distributed._composable.replicate import DDP, replicate
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

from lobotomy.modeling.testing import run_distributed_test
from lobotomy.train.train_module.transformer import TransformerTrainModule


def _count_allreduce(calls, bucket):
    calls.append(bucket.index())
    return default_hooks.allreduce_hook(None, bucket)


def _accumulate_with_ddp():
    module = object.__new__(TransformerTrainModule)
    model = replicate(torch.nn.Linear(1, 1, bias=False))
    module.model = model
    assert isinstance(model, DDP)
    calls = []
    model.register_comm_hook(calls, _count_allreduce)

    x = torch.tensor([[float(dist.get_rank() + 1)]])
    with module._train_microbatch_context(0, 2):
        model(x).sum().backward()
    assert calls == []
    torch.testing.assert_close(model.weight.grad, x)

    with module._train_microbatch_context(1, 2):
        model(2 * x).sum().backward()
    assert calls == [0]
    torch.testing.assert_close(model.weight.grad, torch.tensor([[4.5]]))


def test_ddp_syncs_the_accumulated_gradient_once():
    run_distributed_test(_accumulate_with_ddp, world_size=2, backend="gloo", start_method="spawn")
