import subprocess
import sys

from lobotomy import modeling


def test_import():
    assert modeling


def test_import_does_not_require_the_testing_extra():
    """Importing the package must not pull in the optional pytest dependency."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['pytest'] = None; import lobotomy.modeling",
        ],
        check=True,
    )
