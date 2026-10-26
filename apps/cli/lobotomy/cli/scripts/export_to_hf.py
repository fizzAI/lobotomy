#!/usr/bin/env python3
"""
Script to convert an OLMo Core distributed checkpoint into Hugging Face format.

This handles loading the checkpoint config, unsharding, and converting to HF format
in one step. It uses the nn.hf conversion utilities.
"""

import logging
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import click
import torch

from lobotomy.modeling.config import DType
from lobotomy.modeling.io import file_exists, normalize_path
from lobotomy.modeling.nn.hf import convert_checkpoint_to_hf, load_config
from lobotomy.modeling.utils import prepare_cli_environment

log = logging.getLogger(__name__)


def _resolve_checkpoint_dir(checkpoint_dir: str) -> str:
    """
    Resolve the checkpoint directory, automatically appending '/model_and_optim' if needed.

    This handles the common case where users provide the step directory instead of the
    model_and_optim subdirectory.
    """
    checkpoint_dir = normalize_path(checkpoint_dir)

    metadata_path = checkpoint_dir.rstrip("/") + "/.metadata"

    if file_exists(metadata_path):
        return checkpoint_dir

    model_and_optim_dir = checkpoint_dir.rstrip("/") + "/model_and_optim"
    model_and_optim_metadata = model_and_optim_dir + "/.metadata"

    if file_exists(model_and_optim_metadata):
        log.info(f"Detected checkpoint in subdirectory, using: {model_and_optim_dir}")
        return model_and_optim_dir

    return checkpoint_dir


def _get_config_dir(checkpoint_dir: str) -> str:
    """
    Walk up from the checkpoint directory to find the experiment config.

    The config is typically saved at the run level, not inside model_and_optim.
    """
    normalized = checkpoint_dir.rstrip("/")
    # If we're inside model_and_optim, go up
    if normalized.endswith("/model_and_optim"):
        return normalized[: -len("/model_and_optim")]
    return normalized


@contextmanager
def _staged_output(output_path: Path, overwrite: bool) -> Iterator[Path]:
    """Publish a completed export, restoring the previous output if publication fails."""

    def check_destination() -> None:
        if output_path.is_symlink():
            raise click.ClickException(f"Output directory must not be a symlink: {output_path}")
        if output_path.exists():
            if not output_path.is_dir():
                raise click.ClickException(f"Output path is not a directory: {output_path}")
            if not overwrite and any(output_path.iterdir()):
                raise click.ClickException(
                    f"Output directory is not empty: {output_path}. Use --overwrite to replace it."
                )

    check_destination()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep staging and backup on the destination filesystem so publication uses renames.
    with TemporaryDirectory(prefix=f".{output_path.name}-export-", dir=output_path.parent) as tmp:
        work_dir = Path(tmp)
        staged = work_dir / "model"
        staged.mkdir()
        yield staged
        check_destination()
        backup = work_dir / "previous"
        if output_path.exists():
            output_path.rename(backup)
        try:
            staged.rename(output_path)
        except BaseException:
            if backup.exists():
                backup.rename(output_path)
            raise


@click.command()
@click.argument(
    "checkpoint_dir",
    type=str,
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(file_okay=False, dir_okay=True),
    required=True,
    help="Local directory where the Hugging Face model will be saved.",
)
@click.option(
    "--dtype",
    type=click.Choice(["float32", "float16", "bfloat16"]),
    default=None,
    help="Cast model weights to this dtype before saving.",
)
@click.option(
    "--tokenizer-id",
    type=str,
    default=None,
    help="Hugging Face tokenizer ID or path to use instead of auto-detecting.",
)
@click.option(
    "--max-sequence-length",
    type=int,
    default=None,
    help="Max sequence length to record in the HF config.",
)
@click.option(
    "--validate/--no-validate",
    default=True,
    help="Run a validation pass that compares HF output to the original checkpoint.",
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Save debug outputs (e.g. intermediate state dicts).",
)
@click.option(
    "--device",
    type=str,
    default=None,
    help="Device to use for conversion (e.g. 'cpu', 'cuda:0'). Defaults to CPU.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Overwrite existing files in output directory.",
)
@click.option(
    "--quiet",
    is_flag=True,
    default=False,
    help="Suppress progress messages.",
)
def main(
    checkpoint_dir: str,
    output_dir: str,
    dtype: str | None,
    tokenizer_id: str | None,
    max_sequence_length: int | None,
    validate: bool,
    debug: bool,
    device: str | None,
    overwrite: bool,
    quiet: bool,
):
    """
    Convert an OLMo Core distributed checkpoint into Hugging Face transformers format.

    CHECKPOINT_DIR is the path or URL to the sharded checkpoint directory.
    """
    checkpoint_dir = _resolve_checkpoint_dir(checkpoint_dir)
    config_dir = _get_config_dir(checkpoint_dir)

    # Load the experiment config to get transformer and tokenizer configs.
    try:
        config = load_config(config_dir)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc

    transformer_config_dict = config.get("model")
    tokenizer_config_dict = config.get("dataset", {}).get("tokenizer")

    if transformer_config_dict is None:
        raise click.ClickException(
            "Experiment config does not contain a 'model' key. "
            "Cannot determine transformer configuration."
        )

    if tokenizer_config_dict is None:
        raise click.ClickException(
            "Experiment config does not contain a 'tokenizer' key. "
            "Cannot determine tokenizer configuration."
        )

    target_dtype = DType(dtype) if dtype is not None else None

    torch_device = None
    if device is not None:
        torch_device = torch.device(device)

    if not quiet:
        log.info(f"Checkpoint: {checkpoint_dir}")
        log.info(f"Output directory: {output_dir}")
        if dtype is not None:
            log.info(f"Target dtype: {dtype}")
        if tokenizer_id is not None:
            log.info(f"Tokenizer ID: {tokenizer_id}")
        log.info(f"Validate: {validate}")

    output_path = Path(output_dir).absolute()
    with _staged_output(output_path, overwrite) as staged_path:
        convert_checkpoint_to_hf(
            original_checkpoint_path=checkpoint_dir,
            output_path=staged_path,
            transformer_config_dict=transformer_config_dict,
            tokenizer_config_dict=tokenizer_config_dict,
            dtype=target_dtype,
            tokenizer_id=tokenizer_id,
            max_sequence_length=max_sequence_length,
            validate=validate,
            debug=debug,
            device=torch_device,
        )

    if not quiet:
        log.info("Conversion complete!")
        if output_path.is_dir():
            files = [f for f in output_path.rglob("*") if f.is_file()]
            total_size = sum(f.stat().st_size for f in files)
            size_mb = total_size / (1024 * 1024)
            file_count = len(files)
            log.info(f"Saved {file_count} files, total size: {size_mb:.2f} MB")


if __name__ == "__main__":
    prepare_cli_environment()
    main()
