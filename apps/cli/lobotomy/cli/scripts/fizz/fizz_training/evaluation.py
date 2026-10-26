"""Evaluation configuration for Fizz pretraining."""

from lobotomy.data import TokenizerConfig
from lobotomy.cli import Duration, LoadStrategy, TrainerConfig
from lobotomy.cli.callbacks import (
    CheckpointerCallback,
    CometCallback,
    ConfigSaverCallback,
    DownstreamEvaluatorCallbackConfig,
    LMEvaluatorCallbackConfig,
    ProfilerCallback,
    WandBCallback,
)

from .data import build_eval_dataset, lm_eval_enabled
from .defaults import DEFAULT_EVAL_INTERVAL
from .recipe import Recipe

DOWNSTREAM_TASKS = sorted(
    [
        # Subset of OLMES
        "arc_challenge_test_bpb_5shot",
        "arc_challenge_test_mc_5shot_fast",
        "arc_easy_test_bpb_5shot",
        "arc_easy_test_mc_5shot_fast",
        "hellaswag_bpb_5shot",
        "mmlu_humanities_test_bpb_5shot",
        "mmlu_humanities_test_mc_5shot_fast",
        "mmlu_other_test_bpb_5shot",
        "mmlu_other_test_mc_5shot_fast",
        "mmlu_social_sciences_test_bpb_5shot",
        "mmlu_social_sciences_test_mc_5shot_fast",
        "mmlu_stem_test_bpb_5shot",
        "mmlu_stem_test_mc_5shot_fast",
        # Basic Skills
        "basic_skills_arithmetic_rc_5shot",
        "basic_skills_coding_rc_5shot",
        "basic_skills_common_knowledge_rc_5shot",
        "basic_skills_logical_reasoning_rc_5shot",
        "basic_skills_pattern_rc_5shot",
        "basic_skills_string_operations_rc_5shot",
        # Gen tasks BPB
        "codex_humaneval_gold_bpb_3shot",
        "codex_mbpp_gold_bpb_3shot",
        "minerva_math_500_gold_bpb_0shot",
        "mt_mbpp_cpp_gold_bpb_3shot",
        "mt_mbpp_java_gold_bpb_3shot",
        "mt_mbpp_rust_gold_bpb_3shot",
        # Sanity check for MCQA ability
        "copycolors_10way_fast",
    ]
)


def build_trainer(
    recipe: Recipe,
    tokenizer_config: TokenizerConfig,
    eval_data_root: str,
    sequence_length: int,
    save_folder: str,
    work_dir: str,
) -> TrainerConfig:
    """Build the trainer and its checkpointing, logging, and evaluation callbacks."""
    trainer_config = TrainerConfig(
        save_folder=save_folder,
        save_overwrite=True,
        metrics_collect_interval=10,
        cancel_check_interval=10,
        max_duration=Duration.epochs(1),
        work_dir=work_dir,
        load_strategy=LoadStrategy.never,
    )
    trainer_config = (
        trainer_config.with_callback("config_saver", ConfigSaverCallback())
        .with_callback(
            "profiler",
            ProfilerCallback(
                skip_first=30,
                wait=1,
                warmup=2,
                active=3,
                repeat=1,
                with_stack=False,
                profile_memory=False,
            ),
        )
        .with_callback(
            "checkpointer",
            CheckpointerCallback(
                save_interval=1000,
                ephemeral_save_interval=None,
                save_async=True,
                pre_train_checkpoint=False,
            ),
        )
        .with_callback(
            "comet",
            CometCallback(
                name=None,
                cancel_check_interval=10,
                enabled=False,
            ),
        )
        .with_callback(
            "wandb",
            WandBCallback(
                name=None,
                cancel_check_interval=10,
                enabled=True,
            ),
        )
    )

    if lm_eval_enabled(recipe):
        trainer_config = trainer_config.with_callback(
            "lm_evaluator",
            LMEvaluatorCallbackConfig(
                eval_dataset=build_eval_dataset(
                    recipe, tokenizer_config, eval_data_root, sequence_length, work_dir
                ),
                eval_interval=DEFAULT_EVAL_INTERVAL,
            ),
        )

    if recipe.eval.downstream:
        trainer_config = trainer_config.with_callback(
            "downstream_evaluator",
            DownstreamEvaluatorCallbackConfig(
                tasks=DOWNSTREAM_TASKS,
                tokenizer=tokenizer_config,
                eval_interval=DEFAULT_EVAL_INTERVAL,
            ),
        )

    return trainer_config
