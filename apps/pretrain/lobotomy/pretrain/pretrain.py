"""Train a Fizz experiment from typed recipe and native dotted overrides."""

from copy import deepcopy

import rich
import torch

from lobotomy.data.patch_data_loader import PatchDataLoader
from lobotomy.io import is_url
from lobotomy.cli import prepare_training_environment, teardown_training_environment
from lobotomy.cli.callbacks import ConfigSaverCallback
from lobotomy.cli.common import DurationUnit
from lobotomy.runtime.environment import prepare_cli_environment
from lobotomy.runtime.random import seed_all

from .cli import get_parser
from .config import build_config, prepare_data, resolve_patch_schedule


def main() -> None:
    """Resolve configuration, optionally stage data, and run the standard training lifecycle."""
    args = get_parser().parse_args()
    config = build_config(args)
    if args.dry_run:
        prepare_cli_environment()
        rich.print(config)
        rich.print(f"[b blue]Total parameters:[/] {config.model.num_params:,d}")
        rich.print(
            f"[b blue]Non-embedding parameters:[/] {config.model.num_non_embedding_params:,d}"
        )
        if (folded_params := config.model.num_params_with_vha_folded) is not None:
            rich.print(f"[b blue]Estimated parameters with VHA folded:[/] {folded_params:,d}")
            rich.print(
                f"[b blue]Estimated non-embedding parameters with VHA folded:[/] "
                f"{folded_params - config.model.d_model * config.model.vocab_size:,d}"
            )
        if config.model.mtp is not None:
            rich.print(f"[b blue]MTP parameters:[/] {config.model.num_mtp_params:,d}")
            rich.print(
                f"[b blue]Parameters without MTP:[/] "
                f"{config.model.num_params - config.model.num_mtp_params:,d}"
            )
            folded_without_mtp = config.model.num_params_with_vha_folded_without_mtp
            if folded_without_mtp is not None:
                rich.print(
                    f"[b blue]Estimated parameters with VHA folded, without MTP:[/] "
                    f"{folded_without_mtp:,d}"
                )
        if (
            config.train_module.patch is not None
            and config.trainer.max_duration.unit == DurationUnit.epochs
        ):
            rich.print(
                f"[b blue]Patch budget:[/] determined from the loaded datamix at startup "
                f"({config.trainer.max_duration.value} epoch(s), K={config.recipe.patch.size}, "
                f"raw-token fraction={config.recipe.patch.frac:g})"
            )
        elif (patch := config.train_module.patch) is not None:
            rich.print(
                f"[b blue]Patch phase:[/] {patch.patch_steps:,} steps, {patch.patch_tokens:,} raw tokens, K={patch.size}"
            )
            rich.print(
                f"[b blue]Token phase:[/] {patch.token_steps:,} steps, {patch.total_tokens - patch.patch_tokens:,} raw tokens"
            )
            rich.print(
                f"[b blue]Total:[/] {patch.total_tokens:,} raw tokens, {patch.total_steps * patch.batch_size:,} transformer positions"
            )
        return
    prepare_data(config)
    backend = "cpu:gloo,cuda:nccl" if torch.cuda.is_available() else None
    try:
        prepare_training_environment(
            shared_filesystem=not is_url(config.trainer.save_folder), backend=backend
        )
        seed_all(config.init_seed)
        model = config.model.build(init_device="meta")
        train_module = config.train_module.build(model)
        dataset_config = deepcopy(config.dataset)
        loader_config = deepcopy(config.data_loader)
        patch = config.train_module.patch
        if patch is not None:
            dataset_config.sequence_length *= patch.size
            if hasattr(dataset_config, "document_length_multiple"):
                dataset_config.document_length_multiple = patch.size
            if hasattr(dataset_config, "max_target_sequence_length"):
                dataset_config.max_target_sequence_length = dataset_config.sequence_length
            loader_config.global_batch_size *= patch.size
        dataset = dataset_config.build()
        data_loader = loader_config.build(dataset, dp_process_group=train_module.dp_process_group)
        if patch is not None:
            resolve_patch_schedule(config, data_loader)
            patch = config.train_module.patch
            train_module.patch = patch
            data_loader = PatchDataLoader(
                data_loader, patch_size=patch.size, patch_steps=patch.patch_steps
            )
        trainer = config.trainer.build(train_module, data_loader)
        for callback in trainer.callbacks.values():
            if isinstance(callback, ConfigSaverCallback):
                callback.config = config.as_config_dict()
        trainer.fit()
    finally:
        teardown_training_environment()


if __name__ == "__main__":
    main()
