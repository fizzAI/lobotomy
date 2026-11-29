"""Turning a preference pair into token IDs and the span the loss is computed over.

The response span comes from the tokenizer's own chat template rather than from message
boundaries the caller counted. The prompt is rendered with a generation prompt, the
conversation is rendered whole, and the tokens the two renders share are context. That
works for templates that add nothing, for templates that add a header, and for
templates whose terminator merges with the following text, without requiring the
template to carry generation markers.

A template that renders the boundary differently than the prompt render suggests yields
a shorter shared prefix, which drops response tokens from supervision rather than
counting prompt tokens as response tokens. The first failure mode costs a little
training signal; the second corrupts the objective.
"""

import logging
from dataclasses import dataclass
from typing import Any

import torch

from lobotomy.preference.data import Message, PreferenceFormatError, parse_pair

log = logging.getLogger(__name__)

#: Label value that the language-model head skips.
IGNORE_INDEX = -100


@dataclass(frozen=True)
class Branch:
    """One prompt and one completion as token IDs, and where the completion starts."""

    input_ids: tuple[int, ...]
    prompt_length: int

    @property
    def response_length(self) -> int:
        """Number of tokens the loss can be computed over."""
        return len(self.input_ids) - self.prompt_length


@dataclass(frozen=True)
class PaddedBranch:
    """A right-padded batch of branches, with the shifted labels the loss reads."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    response_lengths: torch.Tensor

    @property
    def size(self) -> int:
        return self.input_ids.shape[0]

    def to(self, device: torch.device) -> "PaddedBranch":
        return PaddedBranch(
            input_ids=self.input_ids.to(device),
            labels=self.labels.to(device),
            response_lengths=self.response_lengths.to(device),
        )


@dataclass(frozen=True)
class PreferenceBatch:
    """Both sides of a batch of pairs, aligned row for row."""

    chosen: PaddedBranch
    rejected: PaddedBranch

    @property
    def size(self) -> int:
        return self.chosen.size

    def to(self, device: torch.device) -> "PreferenceBatch":
        return PreferenceBatch(chosen=self.chosen.to(device), rejected=self.rejected.to(device))


def render(tokenizer: Any, messages: list[Message], *, add_generation_prompt: bool) -> list[int]:
    """Token IDs of one rendered conversation."""
    return tokenizer.apply_chat_template(
        list(messages),
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=False,
    )


def shared_token_count(left: list[int], right: list[int]) -> int:
    """How many leading tokens two renders have in common."""
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def format_branch(
    tokenizer: Any,
    prompt: tuple[Message, ...],
    completion: tuple[Message, ...],
    max_length: int,
) -> Branch:
    """Token IDs of one prompt with one completion, and the length of the prompt.

    Overlong conversations lose prompt tokens from the left, keeping one prompt token so
    that the first response token still has context, and then lose the tail of the
    response. Dropping response tokens is the only place this can lose supervised data,
    and it is what a hard length limit requires.

    :raises PreferenceFormatError: If the template renders no prompt at all.
    """
    prefix = render(tokenizer, list(prompt), add_generation_prompt=True)
    ids = render(tokenizer, [*prompt, *completion], add_generation_prompt=False)
    prompt_length = shared_token_count(prefix, ids)
    if prompt_length < 1:
        raise PreferenceFormatError("the chat template rendered an empty prompt")
    if len(ids) > max_length:
        drop = min(len(ids) - max_length, prompt_length - 1)
        ids = ids[drop:]
        prompt_length -= drop
        if len(ids) > max_length:
            ids = ids[:max_length]
    return Branch(input_ids=tuple(ids), prompt_length=prompt_length)


def pad_branch(
    branches: list[Branch],
    *,
    pad_token_id: int,
    pad_to_multiple_of: int,
    max_length: int,
) -> PaddedBranch:
    """Pad branches on the right and build the labels that select their responses.

    ``labels[i]`` is the target for the logits at position ``i``, so the first supervised
    position predicts the first response token. Everything else is ignored: the prompt,
    the final position, whose target lies outside the row, and the padding.
    """
    if not branches:
        empty = torch.zeros((0, 0), dtype=torch.long)
        return PaddedBranch(empty, empty, torch.zeros(0, dtype=torch.long))
    width = max(len(branch.input_ids) for branch in branches)
    width = min(
        max_length,
        ((width + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of,
    )
    input_ids, labels, response_lengths = [], [], []
    for branch in branches:
        ids = branch.input_ids
        input_ids.append([*ids, *([pad_token_id] * (width - len(ids)))])
        row = [IGNORE_INDEX] * width
        for position in range(branch.prompt_length - 1, len(ids) - 1):
            row[position] = ids[position + 1]
        labels.append(row)
        response_lengths.append(branch.response_length)
    return PaddedBranch(
        input_ids=torch.tensor(input_ids, dtype=torch.long),
        labels=torch.tensor(labels, dtype=torch.long),
        response_lengths=torch.tensor(response_lengths, dtype=torch.long),
    )


def collate_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int,
    pad_token_id: int,
    pad_to_multiple_of: int,
) -> tuple[PreferenceBatch, int]:
    """Tokenize and pad a batch of raw dataset rows, dropping the ones that do not fit.

    A row is dropped when it cannot be read as a pair or when its completion vanishes
    under ``max_length``. Dropping is per row, so one malformed example does not end the
    run, and the batch that reaches the loop contains only usable pairs.

    :returns: The batch and how many rows were dropped.
    """
    chosen, rejected = [], []
    dropped = 0
    for row in rows:
        try:
            pair = parse_pair(row)
            chosen_branch = format_branch(tokenizer, pair.prompt, pair.chosen, max_length)
            rejected_branch = format_branch(tokenizer, pair.prompt, pair.rejected, max_length)
        except PreferenceFormatError as exc:
            log.debug("Dropping unusable preference row: %s", exc)
            dropped += 1
            continue
        if min(chosen_branch.response_length, rejected_branch.response_length) < 1:
            log.debug("Dropping preference row whose completions do not fit in --max-length")
            dropped += 1
            continue
        chosen.append(chosen_branch)
        rejected.append(rejected_branch)
    padding = {
        "pad_token_id": pad_token_id,
        "pad_to_multiple_of": pad_to_multiple_of,
        "max_length": max_length,
    }
    return (
        PreferenceBatch(
            chosen=pad_branch(chosen, **padding), rejected=pad_branch(rejected, **padding)
        ),
        dropped,
    )


@dataclass
class PairCollator:
    """Collation for a data loader, counting the rows it had to drop.

    The count covers every row it was given, held-out scoring included, so it reads as
    "rows this run could not use" rather than "training rows this run could not use".
    """

    tokenizer: Any
    max_length: int
    pad_token_id: int
    pad_to_multiple_of: int = 64
    dropped: int = 0

    def __call__(self, rows: list[dict[str, Any]]) -> PreferenceBatch:
        batch, dropped = collate_rows(
            rows,
            self.tokenizer,
            max_length=self.max_length,
            pad_token_id=self.pad_token_id,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        self.dropped += dropped
        return batch
