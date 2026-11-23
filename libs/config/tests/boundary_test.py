import subprocess
import sys


def test_config_imports_without_torch_modeling_or_runtime():
    script = """
import sys

import lobotomy.config
import lobotomy.config.exceptions

forbidden = (
    "torch", "lobotomy.modeling", "lobotomy.runtime", "lobotomy.data", "lobotomy.train",
    "lobotomy.cli", "lobotomy.experiments", "lobotomy.pretrain",
)
loaded = [
    name
    for name in sys.modules
    if any(name == f or name.startswith(f + ".") for f in forbidden)
]
assert not loaded, f"unexpected modules loaded: {sorted(loaded)}"
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
