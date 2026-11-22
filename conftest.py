"""Configuration shared by every workspace test suite.

Each package's tests run in their own pytest process (see ``tools/run_tests.py``).
Several suites define same-named helper modules and conftests, so they cannot be
collected into one session. This file holds the fixtures and hooks that must apply
to all of them.
"""

from __future__ import annotations

import contextlib
import gc
import os
import uuid
from functools import partial
from typing import TYPE_CHECKING

import pytest
import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Generator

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


# Cloud test locations. The cleanup after each fixture needs ``lobotomy.io``, so the
# import stays local and a suite that never asks for one of these does not need it.


@pytest.fixture
def bucket_name() -> str:
    return "ai2-olmo-testing"


@pytest.fixture
def gcs_bucket_name() -> str:
    return "ai2-olmo-testing"


@pytest.fixture
def hf_bucket_name() -> str:
    return os.environ.get("OLMO_TEST_HF_BUCKET", "ml-intern-explorers/jobs-artifacts")


@pytest.fixture
def unique_name() -> str:
    return uuid.uuid4().hex


@pytest.fixture
def s3_checkpoint_dir(bucket_name, unique_name) -> Generator[str, None, None]:
    from botocore.exceptions import NoCredentialsError

    from lobotomy.io import clear_directory

    folder = f"s3://{bucket_name}/checkpoints/{unique_name}"
    yield folder

    with contextlib.suppress(NoCredentialsError):
        clear_directory(folder, force=True)


@pytest.fixture
def gcs_checkpoint_dir(gcs_bucket_name, unique_name) -> Generator[str, None, None]:
    from google.auth.exceptions import DefaultCredentialsError

    from lobotomy.io import clear_directory

    folder = f"gs://{gcs_bucket_name}/checkpoints/{unique_name}"
    yield folder

    with contextlib.suppress(DefaultCredentialsError):
        clear_directory(folder, force=True)


@pytest.fixture
def hf_checkpoint_dir(hf_bucket_name, unique_name) -> Generator[str, None, None]:
    from lobotomy.io import clear_directory

    folder = f"hf://buckets/{hf_bucket_name}/checkpoints/{unique_name}"
    yield folder

    with contextlib.suppress(Exception):
        clear_directory(folder, force=True)


@pytest.fixture
def tiny_model_factory():
    return TinyModel


class TinyModel(nn.Module):
    """Small module for checkpoint and distributed tests.

    Defined at module scope so a spawned process can unpickle it; a class created
    inside the fixture would not be importable by reference.
    """

    def __init__(self, dim: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return self.fc(x)


@pytest.fixture
def tiny_model(tiny_model_factory):
    return tiny_model_factory()


@pytest.fixture
def tiny_model_data_factory():
    return partial(torch.rand, 2, 8)


@pytest.fixture
def tiny_model_data(tiny_model_data_factory):
    return tiny_model_data_factory()
