from functools import partial

import pytest
import torch
import torch.distributed as dist

import lobotomy.runtime.distributed as dist_utils
from lobotomy.runtime.testing import run_distributed_test

_MULTI_GPU_MARKS = (
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.cuda.device_count() > 1),
        reason="Requires multiple GPUs",
    ),
)

BACKENDS = [
    pytest.param("gloo", id="backend=GLOO"),
    pytest.param("cuda:nccl,cpu:gloo", id="backend=NCCL", marks=_MULTI_GPU_MARKS),
]


def broadcast_object():
    x = ("abc", "def") if dist.get_rank() == 0 else ("abc", "abc")
    x = dist_utils.broadcast_object(x)
    assert x == ("abc", "def")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_broadcast_object(backend: str):
    run_distributed_test(broadcast_object, backend=backend)


@pytest.mark.parametrize(("n", "world_size"), [(2, 1), (8, 64)])
def test_do_n_at_a_time(n: int, world_size: int):
    times_called = 0
    calling_ranks = set()

    def func(rank: int):
        nonlocal times_called
        times_called += 1
        calling_ranks.add(rank)

    for rank in range(world_size):
        dist_utils.do_n_at_a_time(partial(func, rank), n=n, world_size=world_size, local_rank=rank)

    assert times_called == world_size
    assert calling_ranks == set(range(world_size))


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("nccl", ["cuda"]),
        ("gloo", ["cpu"]),
        ("hccl", ["npu"]),
        ("cuda:nccl,cpu:gloo", ["cuda", "cpu"]),
        ("mystery", []),
    ],
)
def test_backend_device_types_reads_the_declared_tensors(backend, expected):
    assert dist_utils.backend_device_types(backend) == expected


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("nccl", "cuda"), ("gloo", "cpu"), ("hccl", "npu"), ("mystery", None)],
)
def test_dist_backend_device_type_prefers_the_accelerator(backend, expected):
    assert dist_utils.dist_backend_device_type(backend) == expected


def test_backend_support_questions_follow_the_device_types():
    assert dist_utils.backend_supports_cuda("cuda:nccl,cpu:gloo") is True
    assert dist_utils.backend_supports_cpu("cuda:nccl,cpu:gloo") is True
    assert dist_utils.backend_supports_cuda("nccl") is True
    assert dist_utils.backend_supports_cpu("nccl") is False
    assert dist_utils.backend_supports_cpu("gloo") is True
