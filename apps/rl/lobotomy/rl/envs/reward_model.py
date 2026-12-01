"""Reward-model RL: a Hugging Face sequence classifier scores every completion.

Prompts come from a prompt or chat dataset, as in IF-RLVR, but nothing verifies the
answer. Each rollout is judged by a ``...ForSequenceClassification`` model loaded
through transformers, which makes this ordinary outcome-reward RL with a learned reward
model instead of a rule.

The judge loads on first use, so ``--dry-run`` and startup read no weights. A pair
renders as a user turn and an assistant turn through the judge tokenizer's chat template
when it has one, and as two newline-joined texts otherwise. A single-output classifier
contributes its logit; a multi-output classifier contributes the softmax expectation of
the class index, which is the positive-class probability for two labels.
"""

import random
from dataclasses import dataclass
from typing import Any, Literal

import torch

from lobotomy.experiments.rl import RewardBatch, RewardSpec
from lobotomy.runtime.device import get_default_device

from .base import EnvConfig, Environment
from .prompt_datasets import load_prompt_records


def render_pair(
    tokenizer: Any,
    prompt: str,
    completion: str,
    metadata: dict[str, Any],
    *,
    use_chat_template: bool,
) -> str:
    """The text a reward model reads for one rollout.

    Prompt-dataset message lists become the leading conversation turns, so the judge
    sees the same system and user instructions the policy did. The original prompt text
    in ``metadata["prompt"]`` replaces the decoded policy prompt, which may carry the
    policy tokenizer's chat markers.
    """
    messages = metadata.get("messages")
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        turns = list(messages) if messages else [{"role": "user", "content": prompt}]
        turns.append({"role": "assistant", "content": completion})
        return tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=False)
    return metadata.get("prompt", prompt) + "\n" + completion


@torch.inference_mode()
def score_texts(
    tokenizer: Any,
    model: Any,
    texts: list[str],
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
    add_special_tokens: bool = True,
) -> list[float]:
    """Judge each text, returning one finite score per text in input order.

    Templated pairs pass ``add_special_tokens=False``, matching
    ``apply_chat_template``: a template that renders BOS must not receive a second
    one from the tokenizer.
    """
    scores: list[float] = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            add_special_tokens=add_special_tokens,
        ).to(device)
        logits = model(**encoded).logits.float()
        if logits.shape[-1] == 1:
            values = logits[:, 0]
        else:
            classes = torch.arange(logits.shape[-1], device=logits.device, dtype=logits.dtype)
            values = (logits.softmax(dim=-1) * classes).sum(dim=-1)
        scores.extend(value.item() for value in values)
    return scores


class RewardModelJudge:
    """Scores prompt/completion pairs with a sequence-classification model."""

    def __init__(
        self,
        model: str,
        *,
        batch_size: int = 8,
        max_length: int = 2048,
        device: str = "auto",
        use_chat_template: bool = True,
    ):
        self.model = model
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device(device) if device != "auto" else get_default_device()
        self.use_chat_template = use_chat_template
        self._loaded: tuple[Any, Any] | None = None

    def _load(self) -> tuple[Any, Any]:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model)
        model = AutoModelForSequenceClassification.from_pretrained(self.model, dtype="auto")
        model.eval()
        return tokenizer, model.to(self.device)

    @property
    def loaded(self) -> tuple[Any, Any]:
        """The tokenizer and model, read from disk once and kept for the run."""
        if self._loaded is None:
            self._loaded = self._load()
        return self._loaded

    def score(self, batch: RewardBatch) -> list[float]:
        tokenizer, model = self.loaded
        templated = self.use_chat_template and bool(getattr(tokenizer, "chat_template", None))
        texts = [
            render_pair(
                tokenizer,
                prompt,
                completion,
                metadata,
                use_chat_template=self.use_chat_template,
            )
            for prompt, completion, metadata in zip(
                batch.prompts, batch.completions, batch.metadata, strict=True
            )
        ]
        return score_texts(
            tokenizer,
            model,
            texts,
            batch_size=self.batch_size,
            max_length=self.max_length,
            device=self.device,
            add_special_tokens=not templated,
        )


def _prompt_record(record: dict) -> dict:
    """A loaded prompt record plus the metadata the reward model judge reads."""
    metadata: dict[str, Any] = {"prompt": record["text"]}
    if "messages" in record:
        metadata["messages"] = record["messages"]
    return {"text": record["text"], "metadata": metadata}


def _sample(pool: list[dict], count: int, seed: int) -> list[dict]:
    """Deterministic prompt records; repeats only when the pool is smaller than count."""
    rng = random.Random(seed)  # noqa: S311 - seeded prompt sampling, not secrets
    order = list(range(len(pool)))
    rng.shuffle(order)
    return [_prompt_record(pool[order[i % len(order)]]) for i in range(count)]


@EnvConfig.register("reward_model")
@dataclass
class RewardModelConfig(EnvConfig):
    """Score rollouts with a learned reward model on a prompt or chat dataset.

    ``source=prompts`` reads ``prompt_column`` (a string, or a message list);
    ``source=sft`` reads ``messages_column`` and keeps each conversation up to and
    including its first user message. Message records need ``chat=true``, which renders
    them through the policy tokenizer. The judge renders the same messages with its own
    tokenizer when ``use_chat_template`` is set, so the two tokenizers may differ.

    ``model`` is any Hugging Face repository or local directory whose architecture is a
    sequence classifier. ``batch_size`` and ``max_length`` apply to the judge only, not
    to policy training; ``max_length`` truncates a rendered pair, and the policy's own
    context budget lives in ``train_module``.
    """

    source: Literal["prompts", "sft"] = "prompts"
    dataset: str | None = None
    dataset_config: str | None = None
    split: str = "train"
    prompt_column: str = "prompt"
    messages_column: str = "messages"
    pool_size: int = 4096
    model: str = ""
    batch_size: int = 8
    max_length: int = 2048
    device: str = "auto"
    use_chat_template: bool = True

    def __post_init__(self, type: str | None):  # noqa: A002 - Registrable's InitVar name
        super().__post_init__(type)
        if self.pool_size < 1:
            raise ValueError("pool_size must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.max_length < 1:
            raise ValueError("max_length must be positive")

    def build(self) -> Environment:
        # ``dataset`` and ``model`` have no usable default, so they are checked here
        # rather than in ``__post_init__``, which also runs before CLI overrides merge.
        if not self.dataset:
            raise ValueError("env.dataset is required for both prompt sources")
        if not self.model:
            raise ValueError("env.model must name a sequence-classification reward model")
        records = load_prompt_records(
            self.dataset,
            kind=self.source,
            column=self.prompt_column if self.source == "prompts" else self.messages_column,
            pool_size=self.pool_size,
            dataset_config=self.dataset_config,
            split=self.split,
        )

        order = list(range(len(records)))
        random.Random(self.seed).shuffle(order)  # noqa: S311 - seeded prompt sampling
        # Hold out the first rows for eval; a pool that cannot cover both holds no
        # prompts back, matching IF-RLVR's behavior.
        eval_pool = [records[i] for i in order[: self.num_eval_prompts]]
        train_pool = [records[i] for i in order[self.num_eval_prompts :]] or records
        judge = RewardModelJudge(
            self.model,
            batch_size=self.batch_size,
            max_length=self.max_length,
            device=self.device,
            use_chat_template=self.use_chat_template,
        )
        return Environment(
            train_prompts=_sample(train_pool, self.num_prompts, self.seed),
            rewards=[RewardSpec("reward_model", judge.score)],
            eval_prompts=_sample(eval_pool, self.num_eval_prompts, self.seed + 1)
            if eval_pool
            else [],
        )
