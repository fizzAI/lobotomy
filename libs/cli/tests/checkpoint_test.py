import os
import time

import pytest
import torch
import torch.distributed as dist

from lobotomy.cli.checkpoint import Checkpointer
from lobotomy.io import dir_is_empty, file_exists, is_url, normalize_path
from lobotomy.modeling.testing import run_distributed_test
from lobotomy.runtime.distributed import barrier, get_rank
from lobotomy.train.train_module import BasicTrainModule

# Every test spawns one torch process per rank via run_distributed_test.
pytestmark = [pytest.mark.cpu_intensive, pytest.mark.memory_intensive]


def run_checkpointer(base_dir, work_dir, model_factory):
    directory = f"{normalize_path(base_dir)}/{Checkpointer.checkpoint_dirname(10)}"

    if not is_url(directory):
        os.environ["OLMO_SHARED_FS"] = "1"

    checkpointer = Checkpointer(work_dir=work_dir)
    model = model_factory()
    optim = torch.optim.AdamW(model.parameters())
    train_module = BasicTrainModule(model, optim, 128)

    # Save checkpoint.
    checkpointer.save(directory, train_module, {"rank": get_rank()})
    barrier()

    assert file_exists(f"{directory}/train/rank0.pt")
    assert file_exists(f"{directory}/train/rank1.pt")
    assert not dir_is_empty(f"{directory}/model_and_optim")
    assert checkpointer.dir_is_checkpoint(directory)
    assert list(checkpointer.find_checkpoints(base_dir)) == [(10, directory)]
    assert checkpointer.latest_checkpoint(base_dir) == directory

    # Load checkpoint.
    train_state = checkpointer.load(directory, train_module)
    assert train_state is not None
    assert train_state["rank"] == get_rank()


def test_checkpointer_with_local_dir(tmp_path, tiny_model_factory):
    run_distributed_test(
        run_checkpointer,
        func_args=(tmp_path / "checkpoint", tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def test_checkpointer_with_remote_s3_dir(s3_checkpoint_dir, tmp_path, tiny_model_factory):
    from botocore.exceptions import NoCredentialsError

    try:
        dir_is_empty(s3_checkpoint_dir)
    except NoCredentialsError:
        pytest.skip("Requires AWS credentials")

    run_distributed_test(
        run_checkpointer,
        func_args=(s3_checkpoint_dir, tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def test_checkpointer_with_remote_gcs_dir(gcs_checkpoint_dir, tmp_path, tiny_model_factory):
    from google.auth.exceptions import DefaultCredentialsError

    try:
        dir_is_empty(gcs_checkpoint_dir)
    except DefaultCredentialsError:
        pytest.skip("Requires authentication with Google Cloud")

    run_distributed_test(
        run_checkpointer,
        func_args=(gcs_checkpoint_dir, tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def run_async_checkpointer(directory, work_dir, model_factory):
    directory = normalize_path(directory)

    if not is_url(directory):
        os.environ["OLMO_SHARED_FS"] = "1"

    checkpointer = Checkpointer(work_dir=work_dir, process_group=dist.new_group())
    model = model_factory()
    optim = torch.optim.AdamW(model.parameters())
    train_module = BasicTrainModule(model, optim, 128)

    # Save checkpoint.
    future = checkpointer.save_async(directory, train_module, {"rank": get_rank()})
    future.result()
    time.sleep(0.1)  # allow done callback to run.
    barrier()

    assert file_exists(f"{directory}/train/rank0.pt")
    assert file_exists(f"{directory}/train/rank1.pt")
    assert not dir_is_empty(f"{directory}/model_and_optim")
    assert checkpointer.dir_is_checkpoint(directory)

    # Load checkpoint.
    train_state = checkpointer.load(directory, train_module)
    assert train_state is not None
    assert train_state["rank"] == get_rank()


def test_async_checkpointer_with_local_dir(tmp_path, tiny_model_factory):
    run_distributed_test(
        run_async_checkpointer,
        func_args=(tmp_path / "checkpoint", tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def test_async_checkpointer_with_remote_s3_dir(s3_checkpoint_dir, tmp_path, tiny_model_factory):
    from botocore.exceptions import NoCredentialsError

    try:
        dir_is_empty(s3_checkpoint_dir)
    except NoCredentialsError:
        pytest.skip("Requires AWS credentials")

    run_distributed_test(
        run_async_checkpointer,
        func_args=(s3_checkpoint_dir, tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def test_async_checkpointer_with_remote_gcs_dir(gcs_checkpoint_dir, tmp_path, tiny_model_factory):
    from google.auth.exceptions import DefaultCredentialsError

    try:
        dir_is_empty(gcs_checkpoint_dir)
    except DefaultCredentialsError:
        pytest.skip("Requires authentication with Google Cloud")

    run_distributed_test(
        run_async_checkpointer,
        func_args=(gcs_checkpoint_dir, tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )
