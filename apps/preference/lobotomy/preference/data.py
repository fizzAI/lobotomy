"""Preference data in the row shapes Hugging Face preference datasets use.

A row is either explicit, naming the prompt that both completions share, or implicit,
where the prompt is the opening turns the two completions have in common. Both reduce to
the same :class:`PreferencePair`, so nothing downstream needs to know which was given.

Only paired rows are read. Unpaired preference formats (a single completion labelled
desirable or undesirable) are not supported.
"""

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


class PreferenceFormatError(ValueError):
    """A row that cannot be read as a preference pair."""


#: A chat message, in the shape ``tokenizer.apply_chat_template`` accepts.
Message = dict[str, str]


@dataclass(frozen=True)
class PreferencePair:
    """One prompt with the two completions it is compared against.

    ``chosen`` and ``rejected`` hold only the completion turns. The conversation each
    completion is scored in is the prompt followed by that completion.
    """

    prompt: tuple[Message, ...]
    chosen: tuple[Message, ...]
    rejected: tuple[Message, ...]

    @property
    def chosen_conversation(self) -> list[Message]:
        return [*self.prompt, *self.chosen]

    @property
    def rejected_conversation(self) -> list[Message]:
        return [*self.prompt, *self.rejected]


def message_list(value: Any, field: str, role: str) -> tuple[Message, ...]:
    """Read a field as chat messages, promoting a bare string to one message.

    :param role: The role a bare string is given. Text completions carry no roles, so the
        position in the row decides it.
    :raises PreferenceFormatError: If the value is not messages or a string.
    """
    if isinstance(value, str):
        return ({"role": role, "content": value},)
    if not isinstance(value, list) or not value:
        raise PreferenceFormatError(f"{field!r} must be a nonempty message list or a string")
    messages = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise PreferenceFormatError(f"{field}[{index}] must be a message object")
        message_role, content = item.get("role"), item.get("content")
        if not isinstance(message_role, str) or not isinstance(content, str):
            raise PreferenceFormatError(f"{field}[{index}] needs string 'role' and 'content'")
        messages.append({"role": message_role, "content": content})
    return tuple(messages)


def shared_turn_count(chosen: Sequence[Message], rejected: Sequence[Message]) -> int:
    """How many opening turns two conversations have in common."""
    limit = min(len(chosen), len(rejected))
    index = 0
    while index < limit and chosen[index] == rejected[index]:
        index += 1
    return index


def parse_pair(row: Mapping[str, Any]) -> PreferencePair:
    """Read one dataset row as a pair, resolving an implicit prompt.

    :raises PreferenceFormatError: If the row is not a usable pair.
    """
    for field in ("chosen", "rejected"):
        if row.get(field) is None:
            raise PreferenceFormatError(f"row has no {field!r} field")
    if row.get("prompt") is not None:
        prompt = message_list(row["prompt"], "prompt", "user")
        chosen_conversation = message_list(row["chosen"], "chosen", "assistant")
        rejected_conversation = message_list(row["rejected"], "rejected", "assistant")
        # A row may name the prompt and then repeat it at the start of both
        # conversations, as the off-policy preference sets do. The repeated turns are
        # the prompt again, not part of the completion, so they are dropped rather than
        # rendered twice.
        repeated = shared_turn_count(prompt, chosen_conversation)
        chosen = chosen_conversation[repeated:]
        rejected = rejected_conversation[repeated:]
        if not chosen or not rejected:
            raise PreferenceFormatError(
                "chosen and rejected both need a completion after the prompt"
            )
    else:
        if isinstance(row["chosen"], str) or isinstance(row["rejected"], str):
            raise PreferenceFormatError(
                "an implicit prompt needs message lists; add a 'prompt' field for text completions"
            )
        conversation_chosen = message_list(row["chosen"], "chosen", "assistant")
        conversation_rejected = message_list(row["rejected"], "rejected", "assistant")
        if conversation_chosen == conversation_rejected:
            raise PreferenceFormatError("chosen and rejected are identical")
        shared = shared_turn_count(conversation_chosen, conversation_rejected)
        if shared == 0:
            raise PreferenceFormatError(
                "implicit prompt is empty; the two completions share no opening turn"
            )
        prompt = conversation_chosen[:shared]
        chosen = conversation_chosen[shared:]
        rejected = conversation_rejected[shared:]
        if prompt[-1]["role"] == "assistant":
            raise PreferenceFormatError(
                "implicit prompt ends with an assistant turn, so the pair does not compare "
                "two completions"
            )
        if not chosen or not rejected:
            raise PreferenceFormatError(
                "chosen and rejected both need a completion after the shared opening turns"
            )
    if chosen == rejected:
        raise PreferenceFormatError("chosen and rejected are identical")
    return PreferencePair(prompt=prompt, chosen=chosen, rejected=rejected)


def split_names(dataset: str, *, config: str | None = None) -> tuple[str, ...]:
    """The splits a dataset publishes, sorted."""
    from datasets import load_dataset_builder

    if config is None:
        info = load_dataset_builder(dataset).info
    else:
        info = load_dataset_builder(dataset, name=config).info
    return tuple(sorted(str(name) for name in (info.splits or {})))


def resolve_split(split: str | None, available: Sequence[str]) -> str | None:
    """The split to train on: the named one, or ``train`` when the dataset has one.

    Training every split is right when a dataset's splits are all training data, and
    wrong when one of them is held out. Defaulting to ``train`` keeps a held-out split
    out of the run without anyone having to know the dataset's layout; a dataset with no
    ``train`` split still trains on everything it has.

    :raises ValueError: If the named split is not one the dataset publishes.
    """
    if split is not None:
        if split not in available:
            names = ", ".join(available) if available else "none"
            raise ValueError(f"unknown split {split!r}; choices: {names}")
        return split
    return "train" if "train" in available else None


def stream_splits(
    dataset: str,
    *,
    config: str | None = None,
    split: str | None = None,
    seed: int = 0,
    shuffle_buffer: int = 10000,
) -> dict[str, Iterable[Any]]:
    """Streaming splits of a preference dataset, each shuffled independently.

    Rows are read as they are needed and never converted to Arrow, so the dataset is not
    copied to disk before training starts.
    """
    from datasets import load_dataset

    if config is None:
        splits = load_dataset(dataset, streaming=True)
    else:
        splits = load_dataset(dataset, name=config, streaming=True)
    if split is not None:
        if split not in splits:
            names = ", ".join(sorted(str(name) for name in splits))
            raise ValueError(f"unknown split {split!r}; choices: {names}")
        splits = {split: splits[split]}
    per_split_buffer = max(1, shuffle_buffer // len(splits))
    return {
        str(name): source.shuffle(seed=seed + index, buffer_size=per_split_buffer)
        for index, (name, source) in enumerate(splits.items())
    }
