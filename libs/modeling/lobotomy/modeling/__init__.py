"""Modeling primitives: nn, distributed, generation, and shared infrastructure.

Each submodule is imported lazily so that importing one, such as
:mod:`lobotomy.modeling.nn.rope`, does not load the rest of the package.
"""

import importlib

__all__ = [
    "batch",
    "distributed",
    "doc_utils",
    "exceptions",
    "float8",
    "generate",
    "kernels",
    "metrics",
    "nn",
    "ops",
    "tokenizer",
    "utils",
    "version",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f".{name}", __name__)
    globals()[name] = module
    return module
