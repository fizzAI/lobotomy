"""Re-export of the process-group harness, which lives in :mod:`lobotomy.runtime.testing`.

The implementation belongs one layer down because it only needs
:func:`lobotomy.runtime.distributed.init_distributed`. It used to be duplicated here and
in a ``libs/runtime`` test helper, and the two copies had drifted apart in their defaults.
"""

from lobotomy.runtime.testing import run_distributed_test

__all__ = ["run_distributed_test"]
