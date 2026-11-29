#!/usr/bin/env python3
"""
Download the exact training batch for a given checkpoint and step number.

This script reconstructs the dataset and data loader state from a training checkpoint,
then extracts the exact batch that we trained on at the specified step.
"""

import argparse
import logging
import pickle
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from cached_path import cached_path

from lobotomy.data import (
    DataCollator,
    NumpyFSLDataLoader,
    NumpyFSLDatasetBase,
    NumpyFSLDatasetConfig,
)
from lobotomy.data.mixes import DataMix
from lobotomy.io import normalize_path
from lobotomy.modeling.distributed.checkpoint import load_experiment_config_from_checkpoint
from lobotomy.modeling.tokenizer import TokenizerConfig

log = logging.getLogger(__name__)


def load_data_paths(checkpoint_dir: str) -> list[str]:
    """Load data_paths.txt from checkpoint directory."""
    data_paths_file = f"{checkpoint_dir}/data_paths.txt"
    with Path(cached_path(data_paths_file)).open() as f:
        return [line.strip() for line in f if line.strip()]


def load_trainer_state(checkpoint_dir: str) -> dict[str, Any]:
    """Load train/rank0.pt from checkpoint directory."""
    trainer_state_path = f"{checkpoint_dir}/train/rank0.pt"
    return torch.load(cached_path(trainer_state_path), weights_only=False)


def verify_paths_match_mix(
    data_paths: list[str], mix_name: str, tokenizer: TokenizerConfig, mix_base_dir: str
) -> bool:
    """Verify that data_paths.txt matches the paths from the mix in config.json."""
    mix = DataMix(mix_name)
    assert tokenizer.identifier is not None
    mix_paths, _ = mix.build(mix_base_dir, tokenizer.identifier)

    if len(data_paths) != len(mix_paths):
        log.error(
            "Path count mismatch: data_paths.txt has %d paths, mix has %d",
            len(data_paths),
            len(mix_paths),
        )
        return False

    for i, (actual, expected) in enumerate(zip(data_paths, mix_paths, strict=False)):
        if normalize_path(actual) != normalize_path(expected):
            log.error(
                "Path mismatch at index %d:\n  Actual:   %s\n  Expected: %s", i, actual, expected
            )
            return False
    return True


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Download exact training batch for a specific training step. The checkpoint is only "
            "used to get the dataset configuration (paths, tokenizer, seed, etc.)."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help=(
            "Path or URL to checkpoint directory (e.g., gs://ai2-llm/checkpoints/OLMo25-1B/step231200/)."
        ),
    )
    parser.add_argument(
        "--step",
        type=int,
        required=True,
        help="Step number to extract tokens for",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=False,
        help=(
            "Output path. Will write a pickle file. If not given, it writes the token ids to "
            "stdout."
        ),
        default=None,
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=str(Path(tempfile.gettempdir()) / "download_training_tokens"),
        help="Working directory for dataset cache",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    checkpoint_dir = normalize_path(args.checkpoint)

    # Load checkpoint files
    log.info("Loading checkpoint from %s", checkpoint_dir)
    config = load_experiment_config_from_checkpoint(checkpoint_dir)
    data_paths = load_data_paths(checkpoint_dir)
    trainer_state = load_trainer_state(checkpoint_dir)

    # Get data loader state
    data_loader_state = trainer_state["data_loader"]

    if args.step < trainer_state["global_step"]:
        log.warning(
            "Requested step %d is before checkpoint step %d. Make sure this checkpoint has the "
            "correct dataset configuration for that earlier step.",
            args.step,
            trainer_state["global_step"],
        )

    # Extract configuration
    dataset_config_dict = config["dataset"]
    data_loader_config_dict = config["data_loader"]

    # Verify FSL dataset
    if data_loader_state["dataset_type"] != "fsl":
        log.error("Only FSL datasets are supported, got: %s", data_loader_state["dataset_type"])
        sys.exit(1)

    # Verify that data_paths.txt matches the mix
    tokenizer_config_dict = {
        k: v for k, v in dataset_config_dict["tokenizer"].items() if k != "_CLASS_"
    }
    tokenizer_config = TokenizerConfig(**tokenizer_config_dict)

    if not verify_paths_match_mix(
        data_paths,
        dataset_config_dict["mix"],
        tokenizer_config,
        dataset_config_dict.get("mix_base_dir", "gs://ai2-llm"),
    ):
        log.error("Mix verification failed! data_paths.txt does not match the mix from config.json")
        sys.exit(1)

    # Reconstruct dataset
    dataset_class_name = dataset_config_dict["_CLASS_"]
    if dataset_class_name == "lobotomy.data.numpy_dataset.NumpyDatasetConfig":
        log.warning(
            "Dataset config class is 'NumpyDatasetConfig' (base class). "
            "Assuming 'NumpyFSLDatasetConfig'."
        )
        config_class = NumpyFSLDatasetConfig
    elif dataset_class_name == "lobotomy.data.numpy_dataset.NumpyFSLDatasetConfig":
        config_class = NumpyFSLDatasetConfig
    else:
        log.error("Unsupported dataset config class: %s", dataset_class_name)
        sys.exit(1)

    # Start with the full dataset config and only modify what we need
    config_fields = dict(dataset_config_dict)

    # Override work_dir with the one from command line args
    config_fields["work_dir"] = args.work_dir

    # Clean up tokenizer dict (remove _CLASS_ field)
    if "tokenizer" in config_fields and isinstance(config_fields["tokenizer"], dict):
        config_fields["tokenizer"] = {
            k: v for k, v in config_fields["tokenizer"].items() if k != "_CLASS_"
        }

    # Remove fields that shouldn't be passed to from_dict
    config_fields.pop("name", None)
    config_fields.pop("_CLASS_", None)  # Remove _CLASS_ field, we already determined the class
    # Keep mix and mix_base_dir - the dataset will build paths from the mix

    dataset_config = config_class.from_dict(config_fields)
    dataset = dataset_config.build()
    assert isinstance(dataset, NumpyFSLDatasetBase), f"Expected FSL dataset, got {type(dataset)}"

    # Prepare the dataset
    dataset.prepare()

    # Verify fingerprint
    if dataset.fingerprint != data_loader_state["dataset_fingerprint"]:
        log.error(
            "Dataset fingerprint mismatch!\n  Checkpoint: %s\n  Computed:   %s",
            data_loader_state["dataset_fingerprint"],
            dataset.fingerprint,
        )
        log.error(
            "This may indicate the dataset has changed in the code since the checkpoint was "
            "created."
        )
        sys.exit(1)

    collator = DataCollator(pad_token_id=dataset.pad_token_id)

    data_loader = NumpyFSLDataLoader(
        dataset,
        collator=collator,
        global_batch_size=data_loader_config_dict["global_batch_size"],
        work_dir=args.work_dir,
        seed=data_loader_state["seed"],
        shuffle=True,
        dp_world_size=1,  # We're extracting for a single "rank"
        dp_rank=0,
        num_threads=10,  # 10 is the default connection pool size
    )

    # Reshuffle to regenerate the same global indices as during training
    data_loader.reshuffle(epoch=data_loader_state["epoch"], in_memory=True)

    batch = data_loader[args.step]

    if args.output is not None:
        with Path(args.output).open("wb") as f:
            pickle.dump(batch, f)
    else:
        for _instance in batch["input_ids"]:
            pass


if __name__ == "__main__":
    main()
