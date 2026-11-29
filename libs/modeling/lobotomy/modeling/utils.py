import math
import uuid
from itertools import cycle, islice
from typing import Any

import torch
from torch.utils.flop_counter import FlopCounterMode


def generate_uuid() -> str:
    """
    Generate a unique ID.
    """
    return str(uuid.uuid4())


def roundrobin(*iterables):
    """
    Call the given iterables in a round-robin fashion. For example:
    ``roundrobin('ABC', 'D', 'EF') --> A D E B F C``
    """
    # Adapted from https://docs.python.org/3/library/itertools.html#itertools-recipes
    num_active = len(iterables)
    nexts = cycle(iter(it).__next__ for it in iterables)
    while num_active:
        try:
            for take_next in nexts:
                yield take_next()
        except StopIteration:
            # Remove the iterator we just exhausted from the cycle.
            num_active -= 1
            nexts = cycle(islice(nexts, num_active))


def powers_of_2(x: int) -> list[int]:
    powers: list[int] = []
    i = 1
    while i <= x:
        if i & x:
            powers.insert(0, i)
        i <<= 1
    return powers


def capped_powers_of_2(x: int, cap: int) -> list[int]:
    powers: list[int] = []
    for i in powers_of_2(x):
        if i > cap:
            assert i % cap == 0
            powers.extend([cap] * (i // cap))
        else:
            powers.append(i)
    return powers


def flatten_dict(d: dict[str, Any]) -> dict[str, Any]:
    """
    Flatten a nested dictionary with strings keys using dot notation.
    """
    out = {}

    def add_sub_dict(prefix: str, sub_dict: dict[str, Any]):
        for k, v in sub_dict.items():
            if isinstance(v, dict):
                add_sub_dict(f"{prefix}.{k}", v)
            else:
                out[f"{prefix}.{k}"] = v

    for k, v in d.items():
        if isinstance(v, dict):
            add_sub_dict(k, v)
        else:
            out[k] = v

    return out


def ensure_multiple_of(x: int, of: int) -> int:
    return of * math.ceil(x / of)


def record_flops(
    model: torch.nn.Module,
    inp: torch.Tensor | tuple,
    with_backward: bool = False,
    display: bool = False,
) -> int:
    # Source: https://alessiodevoto.github.io/Compute-Flops-with-Pytorch-built-in-flops-counter/
    istrain = model.training
    model.eval()

    inp = inp if isinstance(inp, torch.Tensor) else torch.randn(inp)

    # FlopCounterMode has some limitations, for example if activation recomputation is used, it
    # will count the flops for the recomputation as well. This applies to SDPA kernels as well,
    # since they use recomputation internally (a la flash attention). Additionally, if custom
    # kernels are used, it will not count the flops for them unless a custom flop formula is
    # registered.
    # https://github.com/pytorch/pytorch/issues/123800
    flop_counter = FlopCounterMode(display=display, depth=999999)
    with flop_counter:
        if with_backward:
            model(inp).sum().backward()
        else:
            model(inp)
    total_flops = flop_counter.get_total_flops()
    if istrain:
        model.train()
    return total_flops
