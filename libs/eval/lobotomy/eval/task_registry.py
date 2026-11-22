"""Task label registries for downstream evaluation.

Each registry maps an evaluation label (the name used in eval configs) to a task
class, or to a ``(class, kwargs)`` pair for tasks parameterized by dataset name,
split, or metric type. :data:`LABEL_TO_TASK_MAP` merges the three registries and is
what :func:`lobotomy.eval.tasks.build_task` looks up.

The maps live in their own module because they are pure data that references every
task class; :mod:`lobotomy.eval.tasks` imports them lazily so the class definitions
stay importable on their own.
"""

from typing import Any, Dict

from .c4 import C4English
from .paloma import PALOMA_SOURCES, Paloma
from .tasks import (
    ArcChallenge,
    ArcEasy,
    ArcEasyCELoss,
    BABILONG_CONTEXT_LENGTHS,
    Babilong,
    BasicArithmetic,
    BoolQ,
    CommitmentBank,
    COPA,
    CommonsenseQA,
    HellaSwag,
    MRPC,
    MMLU,
    NaturalQuestionsCELoss,
    OEEvalTask,
    OpenBookQA,
    PIQA,
    Phonebook,
    RTE,
    SST2,
    SciQ,
    SocialIQa,
    TriviaQACELoss,
    WinoGrande,
)


# This is a backwards-compatible task map to previous OLMo in-loop configurations
LABEL_TO_TASK_MAP_ORIG = {
    "piqa": PIQA,
    "hellaswag": HellaSwag,
    "winogrande": WinoGrande,
    "openbook_qa": OpenBookQA,
    "boolq": BoolQ,
    "sciq": SciQ,
    "arc_easy": ArcEasy,
    "arc_easy_ppl": ArcEasyCELoss,
    "arc_challenge": ArcChallenge,
    "basic_arithmetic": BasicArithmetic,
    "copa": COPA,
    "rte": RTE,
    "commitment_bank": CommitmentBank,
    "mrpc": MRPC,
    "sst2": SST2,
    "commonsense_qa": CommonsenseQA,
    "social_iqa": SocialIQa,
    "trivia_qa_wiki_ppl": TriviaQACELoss,
    "natural_qs_open_ppl": NaturalQuestionsCELoss,
    "mmlu_stem_test": (MMLU, {"dataset_name": "stem", "split": "test"}),
    "mmlu_humanities_test": (MMLU, {"dataset_name": "humanities", "split": "test"}),
    "mmlu_social_sciences_test": (MMLU, {"dataset_name": "social_sciences", "split": "test"}),
    "mmlu_other_test": (MMLU, {"dataset_name": "other", "split": "test"}),
    "mmlu_stem": (MMLU, {"dataset_name": "stem"}),
    "mmlu_humanities": (MMLU, {"dataset_name": "humanities"}),
    "mmlu_social_sciences": (MMLU, {"dataset_name": "social_sciences"}),
    "mmlu_other": (MMLU, {"dataset_name": "other"}),
    "mmlu_stem_bpb": (MMLU, {"dataset_name": "stem", "metric_type": "bpb"}),
    "mmlu_humanities_bpb": (MMLU, {"dataset_name": "humanities", "metric_type": "bpb"}),
    "mmlu_social_sciences_bpb": (MMLU, {"dataset_name": "social_sciences", "metric_type": "bpb"}),
    "mmlu_other_bpb": (MMLU, {"dataset_name": "other", "metric_type": "bpb"}),
    "mmlu_stem_var": (MMLU, {"dataset_name": "stem", "prompt_variations": 1}),
    "mmlu_humanities_var": (MMLU, {"dataset_name": "humanities", "prompt_variations": 1}),
    "mmlu_social_sciences_var": (MMLU, {"dataset_name": "social_sciences", "prompt_variations": 1}),
    "mmlu_other_var": (MMLU, {"dataset_name": "other", "prompt_variations": 1}),
    "mmlu_stem_mc_5shot": (
        MMLU,
        {"dataset_name": "stem", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_humanities_mc_5shot": (
        MMLU,
        {"dataset_name": "humanities", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_social_sciences_mc_5shot": (
        MMLU,
        {"dataset_name": "social_sciences", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_other_mc_5shot": (
        MMLU,
        {"dataset_name": "other", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_stem_mc_5shot_test": (
        MMLU,
        {"dataset_name": "stem", "split": "test", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_humanities_mc_5shot_test": (
        MMLU,
        {"dataset_name": "humanities", "split": "test", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_social_sciences_mc_5shot_test": (
        MMLU,
        {
            "dataset_name": "social_sciences",
            "split": "test",
            "prompt_variations": 2,
            "mc_labels": True,
        },
    ),
    "mmlu_other_mc_5shot_test": (
        MMLU,
        {"dataset_name": "other", "split": "test", "prompt_variations": 2, "mc_labels": True},
    ),
    # Paste in all oe-eval tasks from output of scripts/list_evals_from_oe_eval.py
    "arc_challenge_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_challenge", "dataset_name": "mc_5shot", "metric_type": "acc"},
    ),
    "arc_challenge_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "arc_challenge", "dataset_name": "rc_0shot", "metric_type": "len_norm"},
    ),
    "arc_challenge_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_challenge", "dataset_name": "rc_5shot", "metric_type": "len_norm"},
    ),
    "arc_easy_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "mc_5shot", "metric_type": "acc"},
    ),
    "arc_easy_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "rc_0shot", "metric_type": "acc"},
    ),
    "arc_easy_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "rc_5shot", "metric_type": "acc"},
    ),
    "basic_skills_arithmetic_rc_5shot": (
        OEEvalTask,
        {
            "dataset_path": "basic_skills_arithmetic",
            "dataset_name": "rc_5shot",
            "metric_type": "acc",
        },
    ),
    "basic_skills_coding_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "basic_skills_coding", "dataset_name": "rc_5shot", "metric_type": "acc"},
    ),
    "basic_skills_common_knowledge_rc_5shot": (
        OEEvalTask,
        {
            "dataset_path": "basic_skills_common_knowledge",
            "dataset_name": "rc_5shot",
            "metric_type": "acc",
        },
    ),
    "basic_skills_logical_reasoning_rc_5shot": (
        OEEvalTask,
        {
            "dataset_path": "basic_skills_logical_reasoning",
            "dataset_name": "rc_5shot",
            "metric_type": "acc",
        },
    ),
    "basic_skills_pattern_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "basic_skills_pattern", "dataset_name": "rc_5shot", "metric_type": "acc"},
    ),
    "basic_skills_string_operations_rc_5shot": (
        OEEvalTask,
        {
            "dataset_path": "basic_skills_string_operations",
            "dataset_name": "rc_5shot",
            "metric_type": "acc",
        },
    ),
    "boolq_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "boolq", "dataset_name": "mc_5shot", "metric_type": "acc"},
    ),
    "boolq_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "boolq", "dataset_name": "rc_0shot", "metric_type": "acc"},
    ),
    "boolq_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "boolq", "dataset_name": "rc_5shot", "metric_type": "acc"},
    ),
    "copycolors_10way": (
        OEEvalTask,
        {"dataset_path": "copycolors", "dataset_name": "10way", "metric_type": "acc"},
    ),
    "copycolors_xl_10way": (
        OEEvalTask,
        {"dataset_path": "copycolors", "dataset_name": "xl_10way", "metric_type": "acc"},
    ),
    "copycolors_10way_fast": (
        OEEvalTask,
        {
            "dataset_path": "copycolors",
            "dataset_name": "10way",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "copycolors_xl_10way_fast": (
        OEEvalTask,
        {
            "dataset_path": "copycolors",
            "dataset_name": "xl_10way",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "csqa_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "csqa", "dataset_name": "mc_5shot", "metric_type": "acc"},
    ),
    "csqa_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "csqa", "dataset_name": "rc_0shot", "metric_type": "len_norm"},
    ),
    "csqa_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "csqa", "dataset_name": "rc_5shot", "metric_type": "len_norm"},
    ),
    "hellaswag_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "mc_5shot", "metric_type": "acc"},
    ),
    "hellaswag_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "rc_0shot", "metric_type": "len_norm"},
    ),
    "hellaswag_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "rc_5shot", "metric_type": "len_norm"},
    ),
    "hellaswag_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
    "openbookqa_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "mc_5shot", "metric_type": "acc"},
    ),
    "openbookqa_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "rc_0shot", "metric_type": "len_norm"},
    ),
    "openbookqa_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "rc_5shot", "metric_type": "len_norm"},
    ),
    "piqa_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "piqa", "dataset_name": "mc_5shot", "metric_type": "acc"},
    ),
    "piqa_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "piqa", "dataset_name": "rc_0shot", "metric_type": "len_norm"},
    ),
    "piqa_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "piqa", "dataset_name": "rc_5shot", "metric_type": "len_norm"},
    ),
    "sciq_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "sciq", "dataset_name": "rc_0shot", "metric_type": "acc"},
    ),
    "socialiqa_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "socialiqa", "dataset_name": "mc_5shot", "metric_type": "acc"},
    ),
    "socialiqa_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "socialiqa", "dataset_name": "rc_0shot", "metric_type": "len_norm"},
    ),
    "socialiqa_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "socialiqa", "dataset_name": "rc_5shot", "metric_type": "len_norm"},
    ),
    "winogrande_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "winogrande", "dataset_name": "mc_5shot", "metric_type": "acc"},
    ),
    "winogrande_rc_0shot": (
        OEEvalTask,
        {"dataset_path": "winogrande", "dataset_name": "rc_0shot", "metric_type": "acc"},
    ),
    "winogrande_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "winogrande", "dataset_name": "rc_5shot", "metric_type": "acc"},
    ),
    # (DEPRICATED) BPB-only versions of the above tasks. By default, in-loop evals will calculate
    # the BPB and accuracy metrics, so there is no need to use these keys. We keep them for
    # backwards compatibility.
    "mmlu_stem_var_bpb": (
        MMLU,
        {"dataset_name": "stem", "prompt_variations": 1, "metric_type": "bpb"},
    ),
    "mmlu_humanities_var_bpb": (
        MMLU,
        {"dataset_name": "humanities", "prompt_variations": 1, "metric_type": "bpb"},
    ),
    "mmlu_social_sciences_var_bpb": (
        MMLU,
        {"dataset_name": "social_sciences", "prompt_variations": 1, "metric_type": "bpb"},
    ),
    "mmlu_other_var_bpb": (
        MMLU,
        {"dataset_name": "other", "prompt_variations": 1, "metric_type": "bpb"},
    ),
    "arc_challenge_mc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "arc_challenge", "dataset_name": "mc_5shot", "metric_type": "bpb"},
    ),
    "arc_challenge_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "arc_challenge", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "arc_challenge_rc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "arc_challenge", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
    "arc_easy_mc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "mc_5shot", "metric_type": "bpb"},
    ),
    "arc_easy_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "arc_easy_rc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
    "boolq_mc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "boolq", "dataset_name": "mc_5shot", "metric_type": "bpb"},
    ),
    "boolq_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "boolq", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "boolq_rc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "boolq", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
    "copycolors_10way_bpb": (
        OEEvalTask,
        {"dataset_path": "copycolors", "dataset_name": "10way", "metric_type": "bpb"},
    ),
    "copycolors_xl_10way_bpb": (
        OEEvalTask,
        {"dataset_path": "copycolors", "dataset_name": "xl_10way", "metric_type": "bpb"},
    ),
    "csqa_mc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "csqa", "dataset_name": "mc_5shot", "metric_type": "bpb"},
    ),
    "csqa_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "csqa", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "csqa_rc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "csqa", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
    "hellaswag_mc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "mc_5shot", "metric_type": "bpb"},
    ),
    "hellaswag_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "hellaswag_rc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
    "openbookqa_mc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "mc_5shot", "metric_type": "bpb"},
    ),
    "openbookqa_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "openbookqa_rc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
    "piqa_mc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "piqa", "dataset_name": "mc_5shot", "metric_type": "bpb"},
    ),
    "piqa_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "piqa", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "piqa_rc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "piqa", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
    "sciq_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "sciq", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "socialiqa_mc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "socialiqa", "dataset_name": "mc_5shot", "metric_type": "bpb"},
    ),
    "socialiqa_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "socialiqa", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "socialiqa_rc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "socialiqa", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
    "winogrande_mc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "winogrande", "dataset_name": "mc_5shot", "metric_type": "bpb"},
    ),
    "winogrande_rc_0shot_bpb": (
        OEEvalTask,
        {"dataset_path": "winogrande", "dataset_name": "rc_0shot", "metric_type": "bpb"},
    ),
    "winogrande_rc_5shot_bpb": (
        OEEvalTask,
        {"dataset_path": "winogrande", "dataset_name": "rc_5shot", "metric_type": "bpb"},
    ),
}

# This standardizes the metrics we should eval for the ladder.
# Train and test sets are added when applicable.
# No subsampling happens in these sets.
LABEL_TO_TASK_MAP_LADDER = {
    "arc_challenge_val_rc_5shot": (
        OEEvalTask,
        {
            "dataset_path": "arc_challenge",
            "dataset_name": "val_rc_5shot",
            "metric_type": "len_norm",
        },
    ),
    "arc_challenge_val_bpb_5shot": (
        OEEvalTask,
        {
            "dataset_path": "arc_challenge",
            "dataset_name": "val_rc_5shot",
            "metric_type": "bpb",
        },
    ),
    "arc_challenge_val_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_challenge", "dataset_name": "val_mc_5shot", "metric_type": "acc"},
    ),
    "arc_challenge_test_rc_5shot": (
        OEEvalTask,
        {
            "dataset_path": "arc_challenge",
            "dataset_name": "test_rc_5shot",
            "metric_type": "len_norm",
        },
    ),
    "arc_challenge_test_bpb_5shot": (
        OEEvalTask,
        {
            "dataset_path": "arc_challenge",
            "dataset_name": "test_rc_5shot",
            "metric_type": "bpb",
        },
    ),
    "arc_challenge_test_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_challenge", "dataset_name": "test_mc_5shot", "metric_type": "acc"},
    ),
    "arc_challenge_test_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "arc_challenge",
            "dataset_name": "test_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "arc_easy_val_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "val_rc_5shot", "metric_type": "len_norm"},
    ),
    "arc_easy_val_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "val_rc_5shot", "metric_type": "bpb"},
    ),
    "arc_easy_val_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "val_mc_5shot", "metric_type": "acc"},
    ),
    "arc_easy_val_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "arc_easy",
            "dataset_name": "val_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "arc_easy_test_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "test_rc_5shot", "metric_type": "len_norm"},
    ),
    "arc_easy_test_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "test_rc_5shot", "metric_type": "bpb"},
    ),
    "arc_easy_test_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "arc_easy", "dataset_name": "test_mc_5shot", "metric_type": "acc"},
    ),
    "arc_easy_test_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "arc_easy",
            "dataset_name": "test_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "boolq_val_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "boolq", "dataset_name": "val_rc_5shot", "metric_type": "acc"},
    ),
    "boolq_val_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "boolq", "dataset_name": "val_rc_5shot", "metric_type": "bpb"},
    ),
    "boolq_val_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "boolq", "dataset_name": "val_mc_5shot", "metric_type": "acc"},
    ),
    "boolq_val_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "boolq",
            "dataset_name": "val_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "csqa_val_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "csqa", "dataset_name": "val_rc_5shot", "metric_type": "len_norm"},
    ),
    "csqa_val_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "csqa", "dataset_name": "val_rc_5shot", "metric_type": "bpb"},
    ),
    "csqa_val_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "csqa", "dataset_name": "val_mc_5shot", "metric_type": "acc"},
    ),
    "csqa_val_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "csqa",
            "dataset_name": "val_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "hellaswag_val_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "val_rc_5shot", "metric_type": "len_norm"},
    ),
    "hellaswag_val_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "val_rc_5shot", "metric_type": "bpb"},
    ),
    "hellaswag_val_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "hellaswag", "dataset_name": "val_mc_5shot", "metric_type": "acc"},
    ),
    "hellaswag_val_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "hellaswag",
            "dataset_name": "val_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "openbookqa_val_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "val_rc_5shot", "metric_type": "len_norm"},
    ),
    "openbookqa_val_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "val_rc_5shot", "metric_type": "bpb"},
    ),
    "openbookqa_val_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "val_mc_5shot", "metric_type": "acc"},
    ),
    "openbookqa_val_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "openbookqa",
            "dataset_name": "val_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "openbookqa_test_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "test_rc_5shot", "metric_type": "len_norm"},
    ),
    "openbookqa_test_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "test_rc_5shot", "metric_type": "bpb"},
    ),
    "openbookqa_test_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "openbookqa", "dataset_name": "test_mc_5shot", "metric_type": "acc"},
    ),
    "openbookqa_test_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "openbookqa",
            "dataset_name": "test_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "piqa_val_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "piqa", "dataset_name": "val_rc_5shot", "metric_type": "len_norm"},
    ),
    "piqa_val_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "piqa", "dataset_name": "val_rc_5shot", "metric_type": "bpb"},
    ),
    "piqa_val_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "piqa", "dataset_name": "val_mc_5shot", "metric_type": "acc"},
    ),
    "piqa_val_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "piqa",
            "dataset_name": "val_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "socialiqa_val_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "socialiqa", "dataset_name": "val_rc_5shot", "metric_type": "len_norm"},
    ),
    "socialiqa_val_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "socialiqa", "dataset_name": "val_rc_5shot", "metric_type": "bpb"},
    ),
    "socialiqa_val_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "socialiqa", "dataset_name": "val_mc_5shot", "metric_type": "acc"},
    ),
    "socialiqa_val_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "socialiqa",
            "dataset_name": "val_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "winogrande_val_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "winogrande", "dataset_name": "val_rc_5shot", "metric_type": "len_norm"},
    ),
    "winogrande_val_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "winogrande", "dataset_name": "val_rc_5shot", "metric_type": "bpb"},
    ),
    "winogrande_val_mc_5shot": (
        OEEvalTask,
        {"dataset_path": "winogrande", "dataset_name": "val_mc_5shot", "metric_type": "acc"},
    ),
    "winogrande_val_mc_5shot_fast": (
        OEEvalTask,
        {
            "dataset_path": "winogrande",
            "dataset_name": "val_mc_5shot",
            "metric_type": "acc",
            "fast_mc": True,
        },
    ),
    "mmlu_stem_val_rc_var": (MMLU, {"dataset_name": "stem", "prompt_variations": 1}),
    "mmlu_stem_val_rc_5shot": (MMLU, {"dataset_name": "stem", "prompt_variations": 2}),
    "mmlu_stem_val_bpb_5shot": (
        MMLU,
        {"dataset_name": "stem", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_stem_val_mc_5shot": (
        MMLU,
        {"dataset_name": "stem", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_stem_val_mc_5shot_fast": (
        MMLU,
        {"dataset_name": "stem", "prompt_variations": 2, "mc_labels": True, "fast_mc": True},
    ),
    "mmlu_stem_test_rc_var": (
        MMLU,
        {"dataset_name": "stem", "split": "test", "prompt_variations": 1},
    ),
    "mmlu_stem_test_bpb_var": (
        MMLU,
        {"dataset_name": "stem", "split": "test", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_stem_test_rc_5shot": (
        MMLU,
        {"dataset_name": "stem", "split": "test", "prompt_variations": 2},
    ),
    "mmlu_stem_test_bpb_5shot": (
        MMLU,
        {"dataset_name": "stem", "split": "test", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_stem_test_mc_5shot": (
        MMLU,
        {"dataset_name": "stem", "split": "test", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_stem_test_mc_5shot_fast": (
        MMLU,
        {
            "dataset_name": "stem",
            "split": "test",
            "prompt_variations": 2,
            "mc_labels": True,
            "fast_mc": True,
        },
    ),
    "mmlu_humanities_val_rc_var": (MMLU, {"dataset_name": "humanities", "prompt_variations": 1}),
    "mmlu_humanities_val_rc_5shot": (MMLU, {"dataset_name": "humanities", "prompt_variations": 2}),
    "mmlu_humanities_val_bpb_var": (
        MMLU,
        {"dataset_name": "humanities", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_humanities_val_bpb_5shot": (
        MMLU,
        {"dataset_name": "humanities", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_humanities_val_mc_5shot": (
        MMLU,
        {"dataset_name": "humanities", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_humanities_val_mc_5shot_fast": (
        MMLU,
        {"dataset_name": "humanities", "prompt_variations": 2, "mc_labels": True, "fast_mc": True},
    ),
    "mmlu_humanities_test_rc_var": (
        MMLU,
        {"dataset_name": "humanities", "split": "test", "prompt_variations": 1},
    ),
    "mmlu_humanities_test_rc_5shot": (
        MMLU,
        {"dataset_name": "humanities", "split": "test", "prompt_variations": 2},
    ),
    "mmlu_humanities_test_bpb_var": (
        MMLU,
        {
            "dataset_name": "humanities",
            "split": "test",
            "prompt_variations": 2,
            "metric_type": "bpb",
        },
    ),
    "mmlu_humanities_test_bpb_5shot": (
        MMLU,
        {
            "dataset_name": "humanities",
            "split": "test",
            "prompt_variations": 2,
            "metric_type": "bpb",
        },
    ),
    "mmlu_humanities_test_mc_5shot": (
        MMLU,
        {"dataset_name": "humanities", "split": "test", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_humanities_test_mc_5shot_fast": (
        MMLU,
        {
            "dataset_name": "humanities",
            "split": "test",
            "prompt_variations": 2,
            "mc_labels": True,
            "fast_mc": True,
        },
    ),
    "mmlu_social_sciences_val_rc_var": (
        MMLU,
        {"dataset_name": "social_sciences", "prompt_variations": 1},
    ),
    "mmlu_social_sciences_val_rc_5shot": (
        MMLU,
        {"dataset_name": "social_sciences", "prompt_variations": 2},
    ),
    "mmlu_social_sciences_val_bpb_var": (
        MMLU,
        {"dataset_name": "social_sciences", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_social_sciences_val_bpb_5shot": (
        MMLU,
        {"dataset_name": "social_sciences", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_social_sciences_val_mc_5shot": (
        MMLU,
        {"dataset_name": "social_sciences", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_social_sciences_val_mc_5shot_fast": (
        MMLU,
        {
            "dataset_name": "social_sciences",
            "prompt_variations": 2,
            "mc_labels": True,
            "fast_mc": True,
        },
    ),
    "mmlu_social_sciences_test_rc_var": (
        MMLU,
        {"dataset_name": "social_sciences", "split": "test", "prompt_variations": 1},
    ),
    "mmlu_social_sciences_test_rc_5shot": (
        MMLU,
        {"dataset_name": "social_sciences", "split": "test", "prompt_variations": 2},
    ),
    "mmlu_social_sciences_test_bpb_var": (
        MMLU,
        {
            "dataset_name": "social_sciences",
            "split": "test",
            "prompt_variations": 2,
            "metric_type": "bpb",
        },
    ),
    "mmlu_social_sciences_test_bpb_5shot": (
        MMLU,
        {
            "dataset_name": "social_sciences",
            "split": "test",
            "prompt_variations": 2,
            "metric_type": "bpb",
        },
    ),
    "mmlu_social_sciences_test_mc_5shot": (
        MMLU,
        {
            "dataset_name": "social_sciences",
            "split": "test",
            "prompt_variations": 2,
            "mc_labels": True,
        },
    ),
    "mmlu_social_sciences_test_mc_5shot_fast": (
        MMLU,
        {
            "dataset_name": "social_sciences",
            "split": "test",
            "prompt_variations": 2,
            "mc_labels": True,
            "fast_mc": True,
        },
    ),
    "mmlu_other_val_rc_var": (MMLU, {"dataset_name": "other", "prompt_variations": 1}),
    "mmlu_other_val_rc_5shot": (MMLU, {"dataset_name": "other", "prompt_variations": 2}),
    "mmlu_other_val_bpb_var": (
        MMLU,
        {"dataset_name": "other", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_other_val_bpb_5shot": (
        MMLU,
        {"dataset_name": "other", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_other_val_mc_5shot": (
        MMLU,
        {"dataset_name": "other", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_other_val_mc_5shot_fast": (
        MMLU,
        {"dataset_name": "other", "prompt_variations": 2, "mc_labels": True, "fast_mc": True},
    ),
    "mmlu_other_test_rc_var": (
        MMLU,
        {"dataset_name": "other", "split": "test", "prompt_variations": 1},
    ),
    "mmlu_other_test_rc_5shot": (
        MMLU,
        {"dataset_name": "other", "split": "test", "prompt_variations": 2},
    ),
    "mmlu_other_test_bpb_var": (
        MMLU,
        {"dataset_name": "other", "split": "test", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_other_test_bpb_5shot": (
        MMLU,
        {"dataset_name": "other", "split": "test", "prompt_variations": 2, "metric_type": "bpb"},
    ),
    "mmlu_other_test_mc_5shot": (
        MMLU,
        {"dataset_name": "other", "split": "test", "prompt_variations": 2, "mc_labels": True},
    ),
    "mmlu_other_test_mc_5shot_fast": (
        MMLU,
        {
            "dataset_name": "other",
            "split": "test",
            "prompt_variations": 2,
            "mc_labels": True,
            "fast_mc": True,
        },
    ),
}

# Expanded tasks for BPB on some generative tasks
LABEL_TO_TASK_MAP_EXPANDED = {
    "gsm8k_gold_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "gsm8k", "dataset_name": "gold_bpb_5shot", "metric_type": "bpb"},
    ),
    "codex_humaneval_gold_bpb_0shot": (
        OEEvalTask,
        {"dataset_path": "codex_humaneval", "dataset_name": "gold_bpb_0shot", "metric_type": "bpb"},
    ),
    "codex_humaneval_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "codex_humaneval", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "codex_mbpp_gold_bpb_0shot": (
        OEEvalTask,
        {"dataset_path": "codex_mbpp", "dataset_name": "gold_bpb_0shot", "metric_type": "bpb"},
    ),
    "codex_mbpp_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "codex_mbpp", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "minerva_math_algebra_gold_bpb_0shot": (
        OEEvalTask,
        {
            "dataset_path": "minerva_math_algebra",
            "dataset_name": "gold_bpb_0shot",
            "metric_type": "bpb",
        },
    ),
    "minerva_math_counting_and_probability_gold_bpb_0shot": (
        OEEvalTask,
        {
            "dataset_path": "minerva_math_counting_and_probability",
            "dataset_name": "gold_bpb_0shot",
            "metric_type": "bpb",
        },
    ),
    "minerva_math_geometry_gold_bpb_0shot": (
        OEEvalTask,
        {
            "dataset_path": "minerva_math_geometry",
            "dataset_name": "gold_bpb_0shot",
            "metric_type": "bpb",
        },
    ),
    "minerva_math_intermediate_algebra_gold_bpb_0shot": (
        OEEvalTask,
        {
            "dataset_path": "minerva_math_intermediate_algebra",
            "dataset_name": "gold_bpb_0shot",
            "metric_type": "bpb",
        },
    ),
    "minerva_math_number_theory_gold_bpb_0shot": (
        OEEvalTask,
        {
            "dataset_path": "minerva_math_number_theory",
            "dataset_name": "gold_bpb_0shot",
            "metric_type": "bpb",
        },
    ),
    "minerva_math_prealgebra_gold_bpb_0shot": (
        OEEvalTask,
        {
            "dataset_path": "minerva_math_prealgebra",
            "dataset_name": "gold_bpb_0shot",
            "metric_type": "bpb",
        },
    ),
    "minerva_math_precalculus_gold_bpb_0shot": (
        OEEvalTask,
        {
            "dataset_path": "minerva_math_precalculus",
            "dataset_name": "gold_bpb_0shot",
            "metric_type": "bpb",
        },
    ),
    "minerva_math_500_gold_bpb_0shot": (
        OEEvalTask,
        {
            "dataset_path": "minerva_math_500",
            "dataset_name": "gold_bpb_0shot",
            "metric_type": "bpb",
        },
    ),
    "mt_mbpp_haskell_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_haskell", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_go_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_go", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_python_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_python", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_cpp_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_cpp", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_javascript_gold_bpb_3shot": (
        OEEvalTask,
        {
            "dataset_path": "mt_mbpp_javascript",
            "dataset_name": "gold_bpb_3shot",
            "metric_type": "bpb",
        },
    ),
    "mt_mbpp_swift_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_swift", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_scala_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_scala", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_bash_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_bash", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_typescript_gold_bpb_3shot": (
        OEEvalTask,
        {
            "dataset_path": "mt_mbpp_typescript",
            "dataset_name": "gold_bpb_3shot",
            "metric_type": "bpb",
        },
    ),
    "mt_mbpp_c_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_c", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_php_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_php", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_rust_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_rust", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_csharp_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_csharp", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_r_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_r", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_ruby_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_ruby", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_java_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_java", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    "mt_mbpp_matlab_gold_bpb_3shot": (
        OEEvalTask,
        {"dataset_path": "mt_mbpp_matlab", "dataset_name": "gold_bpb_3shot", "metric_type": "bpb"},
    ),
    # Gen tasks BPB (5 tasks)
    "coqa_bpb_0shot": (
        OEEvalTask,
        {"dataset_path": "coqa", "dataset_name": "bpb_0shot", "metric_type": "bpb"},
    ),
    "drop_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "drop", "dataset_name": "bpb_5shot", "metric_type": "bpb"},
    ),
    "jeopardy_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "jeopardy", "dataset_name": "bpb_5shot", "metric_type": "bpb"},
    ),
    "naturalqs_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "naturalqs_open", "dataset_name": "bpb_5shot", "metric_type": "bpb"},
    ),
    "squad_bpb_5shot": (
        OEEvalTask,
        {"dataset_path": "squad", "dataset_name": "bpb_5shot", "metric_type": "bpb"},
    ),
    # Science/medical RC (6 tasks)
    "lab_bench_dbqa_rc_3shot": (
        OEEvalTask,
        {"dataset_path": "lab_bench_dbqa", "dataset_name": "rc_3shot", "metric_type": "acc"},
    ),
    "lab_bench_protocolqa_rc_3shot": (
        OEEvalTask,
        {"dataset_path": "lab_bench_protocolqa", "dataset_name": "rc_3shot", "metric_type": "acc"},
    ),
    "medmcqa_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "medmcqa", "dataset_name": "rc_5shot", "metric_type": "acc"},
    ),
    "medqa_en_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "medqa_en", "dataset_name": "rc_5shot", "metric_type": "acc"},
    ),
    "qasper_yesno_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "qasper_yesno", "dataset_name": "rc_5shot", "metric_type": "acc"},
    ),
    "sciriff_yesno_rc_5shot": (
        OEEvalTask,
        {"dataset_path": "sciriff_yesno", "dataset_name": "rc_5shot", "metric_type": "acc"},
    ),
    # Lambada BPB (single gold answer, BPB only)
    "lambada_bpb_0shot": (
        OEEvalTask,
        {"dataset_path": "lambada", "dataset_name": "bpb_0shot", "metric_type": "bpb"},
    ),
}


LABEL_TO_TASK_MAP: Dict[str, Any] = {
    "c4_en": C4English,
    "paloma_bpb": Paloma,
    **{f"paloma_{source}_bpb": (Paloma, {"dataset_name": source}) for source in PALOMA_SOURCES},
    **LABEL_TO_TASK_MAP_ORIG,
    **LABEL_TO_TASK_MAP_LADDER,
    **LABEL_TO_TASK_MAP_EXPANDED,
    **{
        f"babilong_{length}_bpb_0shot": (Babilong, {"dataset_name": length})
        for length in BABILONG_CONTEXT_LENGTHS
    },
    **{
        f"phonebook_{length}_bpb_2shot": (Phonebook, {"dataset_name": length})
        for length in BABILONG_CONTEXT_LENGTHS
    },
}
