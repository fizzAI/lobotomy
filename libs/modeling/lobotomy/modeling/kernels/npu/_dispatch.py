"""Registration for functional Ascend kernels with fresh, non-aliasing outputs."""

from collections.abc import Callable

import torch


def npu_op(name: str):
    """Keep Triton launches opaque to compilation without a custom_op wrapper per call.

    Register only for the PrivateUse1 dispatch key used by torch-npu. Unlike
    custom_op, this does not check output aliasing on every invocation. Kernel
    tests must check the functional schema with torch.library.opcheck instead.
    """
    qualname = f"lobotomy::{name}"

    def register(fn: Callable):
        torch.library.define(qualname, torch.library.infer_schema(fn, mutates_args=()))
        torch.library.impl(qualname, "PrivateUse1", fn)
        return getattr(torch.ops.lobotomy, name).default

    return register
