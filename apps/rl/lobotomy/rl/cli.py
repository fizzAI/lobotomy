"""Dotted configuration CLI for outcome-reward RL."""

from lobotomy.config.command_line import DottedParser, config_help

from .envs import EnvConfig
from .recipe import Recipe


def get_parser() -> DottedParser:
    """Describe environment choices and native experiment overrides."""
    return DottedParser(
        "RL fine-tuning: --env.type=addition --trainer.save_folder=PATH. "  # noqa: S608 - help text, not SQL
        "Native roots: model, env, train_module, trainer. "
        f"Environments: {', '.join(EnvConfig.get_registered_names())}. "
        "Select --train_module.algorithm=grpo (default), gspo, or dapo, "
        "and --train_module.optim.type=adamw. "
        "Warm-start from a pretrain checkpoint with --trainer.load_path=PATH "
        "and --recipe.load_mode=continue, resume, or weights. "
        "Use --dry-run to inspect the complete resolved experiment.",
        epilog=config_help(Recipe(), "recipe"),
    )
