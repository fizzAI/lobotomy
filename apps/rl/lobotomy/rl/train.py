"""Train a policy on an inline environment from typed recipe and dotted overrides."""

import logging

import torch

from lobotomy.cli import prepare_training_environment, teardown_training_environment
from lobotomy.cli.callbacks import ConfigSaverCallback
from lobotomy.cli.standalone import build_tokenizer
from lobotomy.experiments.rl import RLPromptDataLoader
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.environment import prepare_cli_environment
from lobotomy.runtime.random import seed_all

from .cli import get_parser
from .config import RLConfig, build_config
from .envs import Environment
from .evaluation import attach_eval_prompts
from .prompts import chat_stop_tokens, filter_to_budget, tokenize_environment
from .reporting import report_dry_run

log = logging.getLogger(__name__)


def apply_prompt_budget(config: RLConfig, env: Environment) -> Environment:
    """Drop prompts that leave no room for the completion budget inside the context."""
    tm = config.train_module
    assert tm.generation.max_new_tokens is not None
    budget = tm.max_sequence_length - tm.generation.max_new_tokens
    env, dropped_train, dropped_eval = filter_to_budget(env, budget)
    if dropped_train or dropped_eval:
        log.warning(
            "Dropped %d train and %d eval prompts over the %d-token context budget",
            dropped_train,
            dropped_eval,
            budget,
        )
    if not env.train_prompts:
        raise ValueError(
            f"all training prompts exceed the {budget}-token context budget "
            "(train_module.max_sequence_length minus generation.max_new_tokens); "
            "raise the budget or choose shorter prompts"
        )
    return env


def main() -> None:
    """Resolve configuration, build the environment, and run the standard RL lifecycle."""
    args = get_parser().parse_args()
    config = build_config(args)
    if args.dry_run:
        prepare_cli_environment()
        report_dry_run(config)
        return
    try:
        prepare_training_environment(backend=None)
        seed_all(config.init_seed)
        tokenizer = build_tokenizer(config.tokenizer)
        if config.env.chat:
            # Chat templates often end turns with a marker that is not the tokenizer's
            # EOS; derive it so completions stop at the turn boundary.
            generation = config.train_module.generation
            stops = chat_stop_tokens(tokenizer, generation.eos_token_id)
            if stops:
                generation.stop_token_ids = list(
                    dict.fromkeys([*stops, *(generation.stop_token_ids or [])])
                )
        env = tokenize_environment(config.env.build(), tokenizer, chat=config.env.chat)
        env = apply_prompt_budget(config, env)
        device = (
            torch.device(config.trainer.device) if config.trainer.device else get_default_device()
        )
        model = config.model.build(init_device="meta")
        train_module = config.train_module.build(
            model, device=device, tokenizer=tokenizer, rewards=env.rewards
        )
        work_dir = config.trainer.work_dir
        assert work_dir is not None  # build_config always derives one.
        data_loader = RLPromptDataLoader(
            env.train_prompts,
            work_dir=work_dir,
            global_batch_size=config.trainer.rollout_prompt_batch_size,
            seed=config.init_seed,
        )
        trainer = config.trainer.build(train_module, data_loader)
        attach_eval_prompts(trainer.callbacks, env)
        for callback in trainer.callbacks.values():
            if isinstance(callback, ConfigSaverCallback):
                # "model" and "dataset.tokenizer" let later runs recover the architecture
                # and tokenizer from this run's checkpoints via trainer.load_path.
                callback.config = {
                    **config.as_config_dict(),
                    "dataset": {"tokenizer": config.tokenizer.as_config_dict()},
                }
        trainer.fit()
    finally:
        teardown_training_environment()


if __name__ == "__main__":
    main()
