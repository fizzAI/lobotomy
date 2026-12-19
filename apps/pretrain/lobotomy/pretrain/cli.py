"""Dotted configuration CLI for Fizz pretraining."""

from lobotomy.config.command_line import DottedParser, config_help

from .recipe import Recipe


def get_parser() -> DottedParser:
    """Describe recipe choices and native experiment overrides."""
    return DottedParser(
        "Fizz pretraining: --recipe.model_shape=10m --trainer.save_folder=PATH. "
        "Native roots: model, dataset, data_loader, train_module, trainer. "
        "Select --train_module.optim.type=muon and "
        "--train_module.scheduler.type=linear_with_warmup. "
        "Select --recipe.data.mode=chunk (default), truncate, or pack. "
        "Enable hyperconnections with --model.hyper_connection.preset=identity_hc. "
        "Enable Full/Block AttnRes with --model.attention_residual.block_size=1 (or larger). "
        "Enable multi-token prediction with --model.mtp.num_layers=1 "
        "and --model.mtp.loss_weight=0.3. "
        "Enable off-policy KL distillation with --recipe.distill.teacher=PATH "
        "and --recipe.distill.loss=full_kl or topk_kl. "
        "Enable GEM alignment regularization with --recipe.gem.top_k=64 "
        "and --recipe.gem.coef=0.1. "
        "Clamp SwiGLU branches with --model.block.feed_forward.swiglu_limit=10. "
        "Use --dry-run to inspect the complete resolved experiment.",
        epilog=config_help(Recipe(), "recipe"),
    )
