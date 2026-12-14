"""Train a Fizz experiment from typed recipe and native dotted overrides."""

from copy import deepcopy

from lobotomy.cli import prepare_training_environment, teardown_training_environment
from lobotomy.cli.callbacks import ConfigSaverCallback
from lobotomy.data.patch_data_loader import PatchDataLoader
from lobotomy.io import is_url
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.distributed import default_distributed_backend
from lobotomy.runtime.environment import prepare_cli_environment
from lobotomy.runtime.random import seed_all

from .cli import get_parser
from .config import (
    build_config,
    configure_patch_dataset,
    prepare_data,
    resolve_patch_schedule,
)
from .distill import load_teacher_model
from .reporting import report_dry_run


def main() -> None:
    """Resolve configuration, optionally stage data, and run the standard training lifecycle."""
    args = get_parser().parse_args()
    config = build_config(args)
    if args.dry_run:
        prepare_cli_environment()
        report_dry_run(config)
        return
    prepare_data(config)
    try:
        prepare_training_environment(
            shared_filesystem=not is_url(config.trainer.save_folder),
            backend=default_distributed_backend(),
        )
        seed_all(config.init_seed)
        teacher_model = (
            load_teacher_model(config, get_default_device())
            if config.train_module.distillation is not None
            else None
        )
        model = config.model.build(init_device="meta")
        train_module = config.train_module.build(model, teacher_model=teacher_model)
        dataset_config = deepcopy(config.dataset)
        loader_config = deepcopy(config.data_loader)
        configure_patch_dataset(config, dataset_config, loader_config)
        dataset = dataset_config.build()
        data_loader = loader_config.build(dataset, dp_process_group=train_module.dp_process_group)
        if config.train_module.patch is not None:
            # The epoch-based patch budget needs the batch count of the built loader.
            resolve_patch_schedule(config, data_loader)
            patch = config.train_module.patch
            assert patch is not None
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
