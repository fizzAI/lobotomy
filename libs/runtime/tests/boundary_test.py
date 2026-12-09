import subprocess
import sys


def test_runtime_imports_without_modeling_data_train_or_cli():
    script = """
import sys

import lobotomy.runtime
import lobotomy.runtime.accelerator
import lobotomy.runtime.concurrency
import lobotomy.runtime.device
import lobotomy.runtime.distributed
import lobotomy.runtime.dtypes
import lobotomy.runtime.environment
import lobotomy.runtime.exceptions
import lobotomy.runtime.logging
import lobotomy.runtime.random
import lobotomy.runtime.tensor

forbidden = (
    "lobotomy.modeling", "lobotomy.data", "lobotomy.train", "lobotomy.cli",
    "lobotomy.tokenize", "lobotomy.experiments", "lobotomy.pretrain",
)
loaded = [
    name for name in sys.modules
    if any(name == f or name.startswith(f + ".") for f in forbidden)
]
assert not loaded, f"unexpected modules loaded: {sorted(loaded)}"
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
