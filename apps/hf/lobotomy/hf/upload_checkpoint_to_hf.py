import contextlib
import math
import os
from pathlib import Path

import click
from huggingface_hub import HfApi, login
from tqdm import tqdm


def upload_to_branch(local_checkpoint_dir: str, repo_id: str, step: int, token: str):
    login(token=token)
    api = HfApi()
    total_tokens = step * 2048 * 4096
    tokens_b = math.ceil(total_tokens / 1_000_000_000)
    branch = f"stage2-ingredient3-step{step}-tokens{tokens_b}B"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    with contextlib.suppress(Exception):
        api.create_branch(repo_id=repo_id, branch=branch, token=token)
    files_to_upload = []
    for root, _, files in os.walk(local_checkpoint_dir):
        for file in files:
            local_path = str(Path(root) / file)
            repo_path = os.path.relpath(local_path, local_checkpoint_dir)
            files_to_upload.append((local_path, repo_path))

    for local_path, repo_path in tqdm(files_to_upload, desc="Uploading files"):
        with contextlib.suppress(Exception):
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=repo_path,
                repo_id=repo_id,
                token=token,
                revision=branch,
            )


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--local_checkpoint_dir",
    "--local-checkpoint-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Local directory containing checkpoint files.",
)
@click.option(
    "--repo_id",
    "--repo-id",
    required=True,
    help='Hugging Face repo ID (e.g., "allenai/OLMo-2-0325-32B").',
)
@click.option("--step", type=int, required=True, help="Step number.")
@click.option("--token", required=True, envvar="HF_TOKEN", help="Hugging Face API token.")
def main(local_checkpoint_dir: str, repo_id: str, step: int, token: str):
    """Upload a checkpoint directory to a Hugging Face Hub branch."""
    upload_to_branch(
        local_checkpoint_dir=local_checkpoint_dir,
        repo_id=repo_id,
        step=step,
        token=token,
    )


if __name__ == "__main__":
    main()
