"""Print the resolved run before training, without allocating models or prompts."""

import rich

from .config import RLConfig
from .envs import EnvConfig


def report_dry_run(config: RLConfig) -> None:
    """Describe the resolved experiment; prompt tokenization happens at startup."""
    rich.print(config)
    model = config.model
    rich.print(f"[b blue]Total parameters:[/] {model.num_params:,d}")
    rich.print(f"[b blue]Non-embedding parameters:[/] {model.num_non_embedding_params:,d}")
    env_name = EnvConfig.get_registered_name(type(config.env))
    formatting = "chat template" if config.env.chat else "raw text"
    rich.print(
        f"[b blue]Environment:[/] {env_name}, {formatting} "
        f"({config.env.num_prompts} train prompts, {config.env.num_eval_prompts} eval prompts)"
    )
    tm = config.train_module
    rich.print(f"[b blue]Algorithm:[/] {tm.algorithm}, group size {tm.group_size}")
    rich.print(
        f"[b blue]Context:[/] {tm.max_sequence_length} tokens, "
        f"up to {tm.generation.max_new_tokens} new tokens per completion"
    )
    trainer = config.trainer
    rich.print(
        f"[b blue]Duration:[/] {trainer.max_duration.value} optimizer steps, "
        f"{trainer.rollout_prompt_batch_size} prompt groups per rollout, "
        f"{trainer.updates_per_rollout} update(s) per rollout"
    )
    rich.print("Prompt token lengths are validated against the context budget at startup.")
