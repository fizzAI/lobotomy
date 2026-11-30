"""Verifiable integer addition: the completion must end in the correct sum."""

import random
import re
from dataclasses import dataclass

from lobotomy.experiments.rl import RewardBatch, RewardSpec
from lobotomy.modeling.tokenizer import TokenizerLike

from .base import EnvConfig, Environment

_INTEGER = re.compile(r"-?\d+")


def correct_reward(batch: RewardBatch) -> list[float]:
    """1 when the last integer in the completion equals the prompt's sum, else 0.

    Taking the last integer lets the model emit reasoning or units before the answer
    while keeping the reward verifiable. Leading zeros and a leading '+' are tolerated
    by integer parsing; anything without an integer scores 0.
    """
    scores = []
    for completion, metadata in zip(batch.completions, batch.metadata, strict=True):
        found = _INTEGER.findall(completion)
        scores.append(float(bool(found) and int(found[-1]) == int(metadata["answer"])))
    return scores


@EnvConfig.register("addition", default=True)
@dataclass
class AdditionConfig(EnvConfig):
    """Sample operands uniformly from ``[0, max_operand]`` and ask for their sum.

    Prompts are ``"A + B ="`` so a correct completion can be as short as one token
    per digit, which keeps the task learnable for small policies and byte tokenizers.
    """

    max_operand: int = 99

    def __post_init__(self, type: str | None):  # noqa: A002 - Registrable's InitVar name
        super().__post_init__(type)
        if self.max_operand < 0:
            raise ValueError("max_operand must be nonnegative")

    def build(self, tokenizer: TokenizerLike) -> Environment:
        capacity = (self.max_operand + 1) ** 2

        def records(count: int, seed: int, exclude: set[tuple[int, int]]) -> list[dict]:
            rng = random.Random(seed)  # noqa: S311 - seeded task sampling, not secrets
            out: list[dict] = []
            seen = set(exclude)
            while len(out) < count:
                a = rng.randint(0, self.max_operand)
                b = rng.randint(0, self.max_operand)
                # Distinct pairs while the operand range has room; repeats once it is
                # exhausted, so tiny ranges cannot loop forever.
                if (a, b) in seen and len(seen) < capacity:
                    continue
                seen.add((a, b))
                text = f"{a} + {b} ="
                out.append(
                    {
                        "input_ids": tokenizer.encode(text, add_special_tokens=False),
                        "metadata": {"answer": str(a + b), "a": a, "b": b},
                    }
                )
            return out

        train = records(self.num_prompts, self.seed, set())
        train_pairs = {(r["metadata"]["a"], r["metadata"]["b"]) for r in train}
        # Eval avoids training pairs while the range has room; a range smaller than
        # the training set necessarily repeats operands.
        eval_records = (
            records(self.num_eval_prompts, self.seed + 1, train_pairs)
            if self.num_eval_prompts
            else []
        )
        return Environment(
            train_prompts=train,
            rewards=[RewardSpec("correct", correct_reward)],
            eval_prompts=eval_records,
        )
