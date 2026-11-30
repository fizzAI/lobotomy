"""Verifiable copying: the completion must repeat the prompt's word exactly."""

import random
from dataclasses import dataclass

from lobotomy.experiments.rl import RewardBatch, RewardSpec
from lobotomy.modeling.tokenizer import TokenizerLike

from .base import EnvConfig, Environment

_CONSONANTS = "bcdfgklmnprstvz"
_VOWELS = "aeiou"


def exact_reward(batch: RewardBatch) -> list[float]:
    """1 when the stripped completion equals the prompt's word, else 0."""
    return [
        float(completion.strip() == metadata["word"])
        for completion, metadata in zip(batch.completions, batch.metadata, strict=True)
    ]


def _word(rng: random.Random, min_length: int, max_length: int) -> str:
    length = rng.randint(min_length, max_length)
    # Alternating consonants and vowels keeps words pronounceable and tokenizes into
    # stable pieces under both byte and BPE tokenizers.
    return "".join(rng.choice(_CONSONANTS if i % 2 == 0 else _VOWELS) for i in range(length))


@EnvConfig.register("echo")
@dataclass
class EchoConfig(EnvConfig):
    """Ask the policy to repeat a generated word; reward exact reproduction.

    The simplest verifiable task: it isolates copying from arithmetic reasoning, so a
    policy that cannot yet add can still show learning here.
    """

    min_word_length: int = 3
    max_word_length: int = 8

    def __post_init__(self, type: str | None):  # noqa: A002 - Registrable's InitVar name
        super().__post_init__(type)
        if not 1 <= self.min_word_length <= self.max_word_length:
            raise ValueError("require 1 <= min_word_length <= max_word_length")

    def build(self, tokenizer: TokenizerLike) -> Environment:
        capacity = sum(
            len(_CONSONANTS) ** ((length + 1) // 2) * len(_VOWELS) ** (length // 2)
            for length in range(self.min_word_length, self.max_word_length + 1)
        )

        def records(count: int, seed: int, exclude: set[str]) -> list[dict]:
            rng = random.Random(seed)  # noqa: S311 - seeded task sampling, not secrets
            out: list[dict] = []
            seen = set(exclude)
            while len(out) < count:
                word = _word(rng, self.min_word_length, self.max_word_length)
                # Distinct words while the length range has room; repeats once it is
                # exhausted, so tiny ranges cannot loop forever.
                if word in seen and len(seen) < capacity:
                    continue
                seen.add(word)
                out.append(
                    {
                        "input_ids": tokenizer.encode(
                            f"Repeat exactly: {word}\n", add_special_tokens=False
                        ),
                        "metadata": {"word": word},
                    }
                )
            return out

        train = records(self.num_prompts, self.seed, set())
        eval_records = (
            records(
                self.num_eval_prompts,
                self.seed + 1,
                {r["metadata"]["word"] for r in train},
            )
            if self.num_eval_prompts
            else []
        )
        return Environment(
            train_prompts=train,
            rewards=[RewardSpec("exact", exact_reward)],
            eval_prompts=eval_records,
        )
