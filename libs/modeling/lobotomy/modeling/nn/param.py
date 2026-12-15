"""Parameter declarations that optimizer configuration reads."""

from torch import nn

HYPERBALL_EXEMPT_PARAMS_ATTR = "_hyperball_exempt_params"
"""Modules store the names of their zero-initialized matrices under this attribute."""


def mark_hyperball_exempt(module: nn.Module, *names: str) -> None:
    """Declare parameters that Hyperball must not constrain.

    Hyperball keeps a matrix's Frobenius norm at its initial value. A matrix that
    starts at zero therefore cannot leave zero. Modules that deliberately initialize
    a branch to zero and expect it to grow declare its parameter names with this
    function.

    The declaration lives on the module rather than the parameter because sharding
    replaces parameter objects with ``DTensor`` wrappers, which do not preserve
    custom attributes. Optimizer config can override the exemption by parameter name,
    for example when continuing from a checkpoint where the matrix is no longer zero.
    """
    declared = set(getattr(module, HYPERBALL_EXEMPT_PARAMS_ATTR, ()))
    declared.update(names)
    setattr(module, HYPERBALL_EXEMPT_PARAMS_ATTR, frozenset(declared))


def hyperball_exempt_parameter_names(model: nn.Module) -> set[str]:
    """Return the fully qualified names of parameters declared Hyperball-exempt."""
    names: set[str] = set()
    for module_name, module in model.named_modules():
        for parameter_name in getattr(module, HYPERBALL_EXEMPT_PARAMS_ATTR, ()):
            names.add(f"{module_name}.{parameter_name}" if module_name else parameter_name)
    return names
