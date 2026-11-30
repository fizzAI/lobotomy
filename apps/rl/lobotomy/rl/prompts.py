"""Tokenize environment prompt records, optionally through the tokenizer's chat template.

This is the only place prompts become token IDs, so raw and chat-formatted training
differ by one switch (``env.chat``) instead of per-environment tokenization code.
"""

from typing import Any

from lobotomy.modeling.tokenizer import TokenizerLike

from .envs import Environment


def tokenize_environment(env: Environment, tokenizer: TokenizerLike, *, chat: bool) -> Environment:
    """Tokenize train and eval prompts with the same formatting."""
    return Environment(
        train_prompts=[tokenize_record(r, tokenizer, chat=chat) for r in env.train_prompts],
        rewards=env.rewards,
        eval_prompts=[tokenize_record(r, tokenizer, chat=chat) for r in env.eval_prompts],
    )


def chat_stop_tokens(tokenizer: TokenizerLike, eos_token_id: int) -> list[int]:
    """The end-of-turn token a chat template appends after assistant messages.

    Renders a probe conversation and inspects its last token. Only a special added
    token distinct from EOS qualifies: generation already stops on EOS, but chat
    templates often end turns with a different marker (Rambley's ``<|im_end|>``, for
    example), which must also stop generation or completions run past the turn.
    Tokenizers without a template or without added-token metadata contribute nothing.
    """
    render = getattr(tokenizer, "apply_chat_template", None)
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if render is None or added is None:
        return []
    probe = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    ids = list(render(probe, tokenize=True, add_generation_prompt=False, return_dict=False))
    if not ids:
        return []
    last = ids[-1]
    excluded = {eos_token_id}
    for attr in ("unk_token_id", "pad_token_id", "bos_token_id"):
        value = getattr(tokenizer, attr, None)
        if value is not None:
            excluded.add(value)
    token = added.get(last)
    if last not in excluded and token is not None and getattr(token, "special", False):
        return [last]
    return []


def filter_to_budget(env: Environment, budget: int) -> tuple[Environment, int, int]:
    """Drop prompts longer than the context budget, returning the drop counts.

    Real prompt datasets contain occasional long rows; the IF-RLVR recipe filters
    those rather than failing the run. Counts let the caller report what was dropped.
    """
    train = [r for r in env.train_prompts if len(r["input_ids"]) <= budget]
    evals = [r for r in env.eval_prompts if len(r["input_ids"]) <= budget]
    filtered = Environment(train_prompts=train, rewards=env.rewards, eval_prompts=evals)
    return (
        filtered,
        len(env.train_prompts) - len(train),
        len(env.eval_prompts) - len(evals),
    )


def tokenize_record(record: dict[str, Any], tokenizer: TokenizerLike, *, chat: bool) -> dict:
    """One prompt record to ``input_ids`` plus metadata.

    Pre-tokenized records pass through unchanged. Chat rendering uses
    ``apply_chat_template`` with a generation prompt, so the completion continues the
    assistant turn; reward functions see decoded text with special tokens removed.
    """
    if "input_ids" in record:
        return record
    metadata = record.get("metadata", {})
    if chat:
        messages = record.get("messages") or [{"role": "user", "content": record["text"]}]
        render = getattr(tokenizer, "apply_chat_template", None)
        if render is None:
            raise ValueError(
                "env.chat=true requires a tokenizer with a chat template "
                "(the byte tokenizer has none); use a chat fine-tune's tokenizer"
            )
        ids = list(render(messages, tokenize=True, add_generation_prompt=True, return_dict=False))
    else:
        if "messages" in record:
            raise ValueError("prompt records with messages require env.chat=true")
        ids = tokenizer.encode(record["text"], add_special_tokens=False)
    return {"input_ids": ids, "metadata": metadata}
