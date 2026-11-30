"""Instruction following with programmatically verifiable constraints.

Each prompt pairs a simple instruction with one or more IFEval-style constraints
(word counts, required keywords, casing, ending phrases, JSON output). The reward is
the fraction of constraints the completion satisfies, so training needs no judge
model. This trains the same skills IFEval measures, on synthetic instructions rather
than the benchmark's own prompts.
"""

import json
import random
from dataclasses import dataclass

from lobotomy.experiments.rl import RewardBatch, RewardSpec

from .base import EnvConfig, Environment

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
]

_KEYWORDS = ["sun", "river", "quiet", "bright", "forest", "silver", "gentle", "warm"]
_PHRASES = ["thank you", "good day", "the end", "best wishes"]


def _satisfied(completion: str, constraint: dict) -> bool:
    kind = constraint["type"]
    if kind == "word_count":
        count = len(completion.split())
        value = constraint["value"]
        relation = constraint["relation"]
        if relation == "exact":
            return count == value
        if relation == "at_least":
            return count >= value
        return count <= value
    if kind == "keyword":
        return constraint["value"].lower() in completion.lower()
    if kind == "lowercase":
        return completion == completion.lower()
    if kind == "end_with":
        return completion.strip().endswith(constraint["value"])
    if kind == "json":
        try:
            return isinstance(json.loads(completion), dict)
        except json.JSONDecodeError:
            return False
    raise ValueError(f"unknown constraint type: {kind}")


def constraint_reward(batch: RewardBatch) -> list[float]:
    """The fraction of each prompt's constraints the completion satisfies."""
    scores = []
    for completion, metadata in zip(batch.completions, batch.metadata, strict=True):
        constraints = metadata["constraints"]
        scores.append(sum(_satisfied(completion, c) for c in constraints) / len(constraints))
    return scores


def _constraint(rng: random.Random, kind: str) -> tuple[dict, str]:
    """One constraint spec and the sentence stating it."""
    if kind == "word_count":
        relation = rng.choice(["exact", "at_least", "at_most"])
        value = rng.randint(6, 12) if relation == "exact" else rng.randint(4, 12)
        spec = {"type": kind, "relation": relation, "value": value}
        wording = {"exact": "exactly", "at_least": "at least", "at_most": "at most"}[relation]
        return spec, f"Your response must contain {wording} {value} words."
    if kind == "keyword":
        word = rng.choice(_KEYWORDS)
        return {"type": kind, "value": word}, f'Include the keyword "{word}" in your response.'
    if kind == "lowercase":
        return {"type": kind}, "Respond entirely in lowercase letters."
    if kind == "end_with":
        phrase = rng.choice(_PHRASES)
        return {"type": kind, "value": phrase}, f'End your response with the phrase "{phrase}".'
    if kind == "json":
        return {"type": kind}, "Respond with a single JSON object and nothing else."
    raise ValueError(f"unknown constraint type: {kind}")


@EnvConfig.register("instruct")
@dataclass
class InstructConfig(EnvConfig):
    """Sample instructions with 1 to ``max_constraints`` verifiable constraints.

    Constraint types are distinct within a prompt; JSON output is always the only
    constraint when chosen, since it conflicts with prose formatting. Word-count
    bounds leave room for the other constraints to be satisfied together.
    """

    max_constraints: int = 2

    def __post_init__(self, type: str | None):  # noqa: A002 - Registrable's InitVar name
        super().__post_init__(type)
        if not 1 <= self.max_constraints <= 3:
            raise ValueError("max_constraints must be between 1 and 3")

    def build(self) -> Environment:
        kinds = ["word_count", "keyword", "lowercase", "end_with", "json"]

        def records(count: int, seed: int, exclude: set[str]) -> list[dict]:
            rng = random.Random(seed)  # noqa: S311 - seeded task sampling, not secrets
            out: list[dict] = []
            seen = set(exclude)
            while len(out) < count:
                # The prompt space is too large to enumerate for a capacity guard;
                # bounded retries keep sampling deterministic and loop-free instead.
                for _ in range(100):
                    topic = rng.choice(_TOPICS)
                    chosen = rng.sample(kinds, rng.randint(1, self.max_constraints))
                    if "json" in chosen:
                        chosen = ["json"]
                    pairs = [_constraint(rng, kind) for kind in chosen]
                    text = topic + "\n" + " ".join(sentence for _, sentence in pairs)
                    if text not in seen:
                        break
                seen.add(text)
                out.append(
                    {
                        "text": text,
                        "metadata": {
                            "constraints": [spec for spec, _ in pairs],
                            "instruction": topic,
                        },
                    }
                )
            return out

        train = records(self.num_prompts, self.seed, set())
        eval_records = (
            records(self.num_eval_prompts, self.seed + 1, {r["text"] for r in train})
            if self.num_eval_prompts
            else []
        )
        return Environment(
            train_prompts=train,
            rewards=[RewardSpec("constraints", constraint_reward)],
            eval_prompts=eval_records,
        )
