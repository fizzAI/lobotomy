"""Configuration shared by every workspace test suite.

Each package's tests run in their own pytest process (see ``tools/run_tests.py``).
The suites define same-named helper modules and conftests (``tests.conftest`` exists in
five packages), so they cannot be collected into one session. This file holds the few
things that must apply to all of them.
"""

from __future__ import annotations

import gc

import pytest

#: Fixtures that reach an external service (S3, GCS, or a Hugging Face bucket).
#:
#: A test that asks for one of these needs network credentials whether or not whoever
#: wrote it remembered a marker, so the ``network`` marker is derived from the request
#: instead of being maintained by hand alongside it.
NETWORK_FIXTURES = frozenset(
    {
        "bucket_name",
        "gcs_bucket_name",
        "gcs_checkpoint_dir",
        "hf_bucket_name",
        "hf_checkpoint_dir",
        "s3_checkpoint_dir",
    }
)


def pytest_collection_modifyitems(config, items):
    for item in items:
        if set(getattr(item, "fixturenames", ())) & NETWORK_FIXTURES:
            item.add_marker(pytest.mark.network)


def pytest_addoption(parser):
    parser.addoption(
        "--empty-cache-after-test",
        action="store_true",
        default=False,
        help=(
            "After each test, return cached device memory to the driver with "
            "torch.cuda.empty_cache()/torch.mps.empty_cache(). Slower, but it is the only "
            "way to keep peak device use bounded across a long suite."
        ),
    )


@pytest.fixture(autouse=True)
def _release_test_memory(request):
    """Drop memory held by the test that just finished.

    Pytest removed ``--collect-garbage`` in 9.0. These suites build models in hundreds of
    tests inside one process, so without this the reference cycles from every test stay
    reachable in one heap for the whole session.

    The caching allocator keeps freed blocks for reuse, so ``gc.collect()`` alone does not
    lower peak device memory. ``--empty-cache-after-test`` releases those blocks too, at
    the cost of re-allocating them for the next test.
    """
    yield
    gc.collect()
    if request.config.getoption("--empty-cache-after-test"):
        _empty_device_caches()


def _empty_device_caches():
    import torch

    for backend in (torch.cuda, getattr(torch, "mps", None)):
        if backend is None:
            continue
        # A failure to release caches is not a test failure; leave the memory to the
        # next collection pass rather than reporting an unrelated error.
        try:
            if backend.is_available():
                backend.empty_cache()
        except Exception:  # noqa: BLE001
            pass
