"""Prompt records from Hugging Face prompt and SFT datasets.

Two dataset shapes supply prompts to more than one environment: a prompt column whose
cells are strings or message lists, and an SFT messages column whose conversations are
truncated at the first user turn. Streaming keeps startup independent of dataset size.
"""

from typing import Any, Literal

PromptSource = Literal["prompts", "sft"]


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


def load_prompt_records(
    dataset: str,
    *,
    kind: PromptSource,
    column: str,
    pool_size: int,
    dataset_config: str | None = None,
    split: str = "train",
) -> list[dict]:
    """Stream the first ``pool_size`` rows of a dataset into prompt records.

    ``kind`` selects the cell converter: ``prompts`` reads a string or a message list,
    ``sft`` reads a conversation and keeps everything up to its first user turn.
    """
    from datasets import load_dataset

    stream = load_dataset(dataset, name=dataset_config, split=split, streaming=True)
    convert = prompt_record if kind == "prompts" else sft_record
    records = []
    for row in stream.take(pool_size):
        record = convert(row.get(column))
        if record is not None:
            records.append(record)
    if not records:
        raise ValueError(
            f"no usable rows in the first {pool_size} of {dataset} "
            f"(column {column!r}); check the column name and source mode"
        )
    return records
