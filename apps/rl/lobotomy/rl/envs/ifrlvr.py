"""IF-RLVR: verifiable instruction following on real or synthetic prompts.

Implements the training-data recipe of "Generalizing Verifiable Instruction Following"
(arXiv:2507.02833): take an instruction, append 1..N mutually compatible verifiable
constraints from the IFEval + IFTrain taxonomy, and reward the sum of satisfied
constraints (the paper's instance reward with unit multipliers and weights).

Prompt sources:
- ``synthetic``: built-in instruction topics, fully offline.
- ``prompts``: a Hugging Face prompt dataset; reads ``prompt_column`` (a string, or a
  message list).
- ``sft``: a Hugging Face SFT dataset; reads ``messages_column`` and keeps each
  conversation up to and including its first user message, dropping later turns.

HF sources stream the first ``pool_size`` rows, then sample deterministically from
``seed``. Constraints are appended to the prompt text, or to the last user message
when the record carries chat messages, so ``env.chat`` renders them inside the turn.
"""

import random
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

from lobotomy.experiments.rl import RewardBatch, RewardSpec

from .base import EnvConfig, Environment
from .if_constraints import constraint_satisfied, sample_constraints

_TOPICS = [
    "Write a short greeting.",
    "Describe the color blue.",
    "Name a type of fruit.",
    "Write one sentence about the ocean.",
    "Give a tip for staying focused.",
    "Describe a quiet morning.",
    "Name something found in a kitchen.",
    "Write a friendly reminder to take a break.",
    "Describe the sound of rain.",
    "Name a way to relax after work.",
    "Write one sentence about mountains.",
    "Describe a favorite kind of weather.",
    "Give a tip for keeping a desk tidy.",
    "Write a short welcome message.",
    "Describe the taste of lemon.",
    "Name something that grows in a garden.",
    "Write a recipe for a simple snack.",
    "Explain why the sky looks blue.",
    "Describe a walk through a city at night.",
    "Give advice for learning a new skill.",
    "Write a poem about the seasons.",
    "Summarize the plot of a familiar fairy tale.",
    "Describe what makes a good friend.",
    "Write instructions for making tea.",
]


def ifrlvr_reward(batch: RewardBatch, *, loose: bool) -> list[float]:
    """Sum of satisfied constraints per completion (paper Eq. 1, unit weights)."""
    scores = []
    for completion, metadata in zip(batch.completions, batch.metadata, strict=True):
        scores.append(
            sum(
                float(constraint_satisfied(completion, spec, loose=loose))
                for spec in metadata["constraints"]
            )
        )
    return scores


def prompt_record(value: Any) -> dict | None:
    """One prompt-dataset cell to a record; skips empty or unsupported values."""
    if isinstance(value, str):
        return {"text": value} if value.strip() else None
    if (
        isinstance(value, list)
        and value
        and all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in value)
    ):
        messages = [{"role": m.get("role", "user"), "content": m["content"]} for m in value]
        return {"messages": messages, "text": "\n".join(m["content"] for m in messages)}
    return None


def sft_record(messages: Any) -> dict | None:
    """One SFT conversation truncated up to and including its first user message."""
    if not isinstance(messages, list):
        return None
    kept: list[dict] = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            return None
        kept.append({"role": message.get("role", "user"), "content": message["content"]})
        if message.get("role") == "user":
            break
    else:
        return None
    if not kept[-1]["content"].strip():
        return None
    return {"messages": kept, "text": "\n".join(m["content"] for m in kept)}


def _load_hf_records(config: "IFRLVRConfig") -> list[dict]:
    """Stream the first pool_size rows of the configured HF dataset into records."""
    from datasets import load_dataset

    assert config.dataset is not None  # __post_init__ requires it for HF sources.
    stream = load_dataset(
        config.dataset,
        name=config.dataset_config,
        split=config.split,
        streaming=True,
    )
    column = config.prompt_column if config.source == "prompts" else config.messages_column
    convert = prompt_record if config.source == "prompts" else sft_record
    records = []
    for row in stream.take(config.pool_size):
        record = convert(row.get(column))
        if record is not None:
            records.append(record)
    if not records:
        raise ValueError(
            f"no usable rows in the first {config.pool_size} of {config.dataset} "
            f"(column {column!r}); check the column name and source mode"
        )
    return records


def _append_constraints(base: dict, pairs: list[tuple[dict, str]]) -> dict:
    """Attach constraint sentences to a base prompt, preserving chat structure."""
    constraint_text = " ".join(sentence for _, sentence in pairs)
    record: dict = {
        "metadata": {
            "constraints": [spec for spec, _ in pairs],
            "instruction": base["text"],
        }
    }
    if "messages" in base:
        messages = [dict(m) for m in base["messages"]]
        for message in reversed(messages):
            if message["role"] == "user":
                message["content"] = message["content"] + "\n" + constraint_text
                break
        record["messages"] = messages
    record["text"] = base["text"] + "\n" + constraint_text
    return record


@EnvConfig.register("ifrlvr")
@dataclass
class IFRLVRConfig(EnvConfig):
    """IF-RLVR training prompts with the IFEval + IFTrain constraint taxonomy.

    ``max_constraints`` follows the paper's finding that combinations of up to 5-6
    constraints generalize better than single constraints; contradictory combinations
    are excluded by a conflict table. ``loose`` accepts IFEval's cleaned response
    variants (trimmed first/last lines, removed markdown stars) in addition to strict
    verification. The reward is the number of satisfied constraints, so prompts with
    more constraints carry more total reward, as in the paper.
    """

    source: Literal["synthetic", "prompts", "sft"] = "synthetic"
    dataset: str | None = None
    dataset_config: str | None = None
    split: str = "train"
    prompt_column: str = "prompt"
    messages_column: str = "messages"
    pool_size: int = 4096
    max_constraints: int = 2
    loose: bool = True

    def __post_init__(self, type: str | None):  # noqa: A002 - Registrable's InitVar name
        super().__post_init__(type)
        if not 1 <= self.max_constraints <= 6:
            raise ValueError("max_constraints must be between 1 and 6")
        if self.source != "synthetic" and not self.dataset:
            raise ValueError("env.source=prompts and env.source=sft require env.dataset")
        if self.pool_size < 1:
            raise ValueError("pool_size must be positive")

    def build(self) -> Environment:
        if self.source == "synthetic":
            base = [{"text": topic} for topic in _TOPICS]
        else:
            base = _load_hf_records(self)

        order = list(range(len(base)))
        random.Random(self.seed).shuffle(order)  # noqa: S311 - seeded sampling, not secrets
        # Hold out the first rows for eval when the pool is large enough; otherwise
        # eval reuses base prompts with freshly sampled constraints.
        eval_base = [base[i] for i in order[: self.num_eval_prompts]]
        train_base = [base[i] for i in order[self.num_eval_prompts :]] or base

        def records(count: int, seed: int, pool: list[dict], exclude: set[str]) -> list[dict]:
            rng = random.Random(seed)  # noqa: S311 - seeded sampling, not secrets
            out: list[dict] = []
            seen = set(exclude)
            while len(out) < count:
                # Bounded retries keep sampling loop-free when the pool is small.
                for _ in range(100):
                    chosen = pool[rng.randrange(len(pool))]
                    pairs = sample_constraints(rng, chosen["text"], self.max_constraints)
                    record = _append_constraints(chosen, pairs)
                    if record["text"] not in seen:
                        break
                seen.add(record["text"])
                out.append(record)
            return out

        train = records(self.num_prompts, self.seed, train_base, set())
        eval_records = (
            records(self.num_eval_prompts, self.seed + 1, eval_base, {r["text"] for r in train})
            if self.num_eval_prompts
            else []
        )
        return Environment(
            train_prompts=train,
            rewards=[RewardSpec("constraints", partial(ifrlvr_reward, loose=self.loose))],
            eval_prompts=eval_records,
        )
