import os
import uuid
from typing import Generator

import pytest

from lobotomy.io import clear_directory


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

    folder = f"s3://{bucket_name}/checkpoints/{unique_name}"
    yield folder

    try:
        clear_directory(folder, force=True)
    except NoCredentialsError:
        pass


@pytest.fixture
def gcs_checkpoint_dir(gcs_bucket_name, unique_name) -> Generator[str, None, None]:
    from google.auth.exceptions import DefaultCredentialsError

    folder = f"gs://{gcs_bucket_name}/checkpoints/{unique_name}"
    yield folder

    try:
        clear_directory(folder, force=True)
    except DefaultCredentialsError:
        pass


@pytest.fixture
def hf_checkpoint_dir(hf_bucket_name, unique_name) -> Generator[str, None, None]:
    folder = f"hf://buckets/{hf_bucket_name}/checkpoints/{unique_name}"
    yield folder

    try:
        clear_directory(folder, force=True)
    except Exception:
        pass
