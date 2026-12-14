"""Hand-written Triton kernels, grouped by the accelerator each one is written for.

``cuda`` holds the kernels tuned for NVIDIA GPUs and ``npu`` the ones tuned for Ascend
NPUs. A kernel lives in exactly one of them; which device may run it is decided at the
call site, from :mod:`lobotomy.runtime.accelerator` capabilities.
"""
