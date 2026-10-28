import math
import uuid
from itertools import cycle, islice
from typing import Any, Dict, List, Union

import torch
from torch.utils.flop_counter import FlopCounterMode


def generate_uuid() -> str:
    """
    Generate a unique ID.
    """
    return str(uuid.uuid4())


def has_flash_attn() -> bool:
    """
    Check if flash-attn is available.
    """
    try:
        import flash_attn  # type: ignore

        del flash_attn
        return True
    except ModuleNotFoundError:
        return False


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
            for next in nexts:
                yield next()
        except StopIteration:
            # Remove the iterator we just exhausted from the cycle.
            num_active -= 1
            nexts = cycle(islice(nexts, num_active))


def powers_of_2(x: int) -> List[int]:
    powers: List[int] = []
    i = 1
    while i <= x:
        if i & x:
            powers.insert(0, i)
        i <<= 1
    return powers


def capped_powers_of_2(x: int, cap: int) -> List[int]:
    powers = []
    for i in powers_of_2(x):
        if i > cap:
            assert i % cap == 0
            for _ in range(i // cap):
                powers.append(cap)
        else:
            powers.append(i)
    return powers


def flatten_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten a nested dictionary with strings keys using dot notation.
    """
    out = {}

    def add_sub_dict(prefix: str, sub_dict: Dict[str, Any]):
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
    inp: Union[torch.Tensor, tuple],
    with_backward: bool = False,
    display: bool = False,
) -> int:
    # Source: https://alessiodevoto.github.io/Compute-Flops-with-Pytorch-built-in-flops-counter/
    istrain = model.training
    model.eval()

    inp = inp if isinstance(inp, torch.Tensor) else torch.randn(inp)

    # FlopCounterMode has some limitations, for example if activation recomputation is used,
    # it will count the flops for the recomputation as well. This applies to SDPA kernels as well,
    # since they use recomputation internally (a la flash attention). Additionally, if custom kernels
    # are used, it will not count the flops for them unless a custom flop formula is registered.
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
