"""Prompt formatting: which tokens are the prompt and which are the completion.

This is where a chat template's details turn into a training signal, so the tests read
the masked span back as tokens rather than comparing token IDs to numbers.
"""

import pytest

from lobotomy.preference.data import PreferenceFormatError, parse_pair
from lobotomy.preference.formatting import (
    collate_rows,
    format_branch,
    pad_branch,
    render,
)

USER = [{"role": "user", "content": "hello world"}]
CHOSEN = [{"role": "assistant", "content": "it is blue"}]
REJECTED = [{"role": "assistant", "content": "it is green"}]
EXPLICIT_ROW = {"prompt": USER, "chosen": CHOSEN, "rejected": REJECTED}


def tokens(tokenizer, ids):
    return tokenizer.convert_ids_to_tokens(list(ids))


def branch_for(tokenizer, pair, completion, max_length=64):
    return format_branch(tokenizer, pair.prompt, completion, max_length)


def test_response_span_is_the_completion_and_its_terminator(tokenizer):
    pair = parse_pair(EXPLICIT_ROW)
    branch = format_branch(tokenizer, pair.prompt, pair.chosen, max_length=64)
    prompt_tokens = tokens(tokenizer, branch.input_ids[: branch.prompt_length])
    response_tokens = tokens(tokenizer, branch.input_ids[branch.prompt_length :])
    assert prompt_tokens == ["<|user|>", "hello", "world", "<|end|>", "<|assistant|>"]
    assert response_tokens == ["it", "is", "blue", "<|end|>"]
    assert branch.response_length == 4


def test_masked_ids_are_exactly_the_rendered_conversation(tokenizer):
    pair = parse_pair(EXPLICIT_ROW)
    branch = format_branch(tokenizer, pair.prompt, pair.chosen, max_length=64)
    assert list(branch.input_ids) == render(
        tokenizer, pair.chosen_conversation, add_generation_prompt=False
    )


def test_implicit_prompt_masks_exactly_what_the_explicit_one_does(tokenizer):
    implicit = {"chosen": [*USER, *CHOSEN], "rejected": [*USER, *REJECTED]}
    explicit_pair = parse_pair(EXPLICIT_ROW)
    implicit_pair = parse_pair(implicit)
    assert implicit_pair == explicit_pair
    for completion in ("chosen", "rejected"):
        assert format_branch(
            tokenizer, implicit_pair.prompt, getattr(implicit_pair, completion), 64
        ) == format_branch(tokenizer, explicit_pair.prompt, getattr(explicit_pair, completion), 64)


def test_implicit_prompt_keeps_a_multi_turn_conversation(tokenizer):
    conversation = [{"role": "system", "content": "be brief"}]
    first = [{"role": "user", "content": "hello"}]
    row = {
        "chosen": [*conversation, *first, {"role": "assistant", "content": "yes"}],
        "rejected": [*conversation, *first, {"role": "assistant", "content": "no"}],
    }
    pair = parse_pair(row)
    assert pair.prompt == (
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
    )
    branch = format_branch(tokenizer, pair.prompt, pair.chosen, max_length=64)
    # After the prompt, every completion turn is supervised, including a later user turn.
    assert tokens(tokenizer, branch.input_ids[branch.prompt_length :]) == ["yes", "<|end|>"]


def test_string_fields_are_single_messages(tokenizer):
    from_strings = {"prompt": "hello world", "chosen": "it is blue", "rejected": "it is green"}
    assert parse_pair(from_strings) == parse_pair(EXPLICIT_ROW)
    pair = parse_pair(from_strings)
    explicit = parse_pair(EXPLICIT_ROW)
    assert branch_for(tokenizer, pair, pair.chosen) == branch_for(
        tokenizer, explicit, explicit.chosen
    )


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            {"chosen": "it is blue", "rejected": "it is green"},
            "implicit prompt needs message lists",
        ),
        (
            {"chosen": [{"role": "assistant", "content": "yes"}], "rejected": REJECTED},
            "share no opening turn",
        ),
        (
            {"chosen": USER, "rejected": USER},
            "identical",
        ),
        ({"prompt": USER}, "no 'chosen' field"),
        ({"prompt": [], "chosen": CHOSEN, "rejected": REJECTED}, "nonempty message list"),
        ({"prompt": [{"role": "user"}], "chosen": CHOSEN, "rejected": REJECTED}, "string 'role'"),
        (
            {"prompt": [{"role": "user", "content": 3}], "chosen": CHOSEN, "rejected": REJECTED},
            "string 'role'",
        ),
        ({"prompt": "hello", "chosen": CHOSEN, "rejected": CHOSEN}, "identical"),
        ({"chosen": USER, "rejected": [*USER, *REJECTED]}, "both need a completion"),
    ],
)
def test_unusable_rows_are_rejected_with_a_reason(row, message):
    with pytest.raises(PreferenceFormatError, match=message):
        parse_pair(row)


def test_implicit_prompt_ending_in_an_assistant_turn_is_rejected():
    assistant = [{"role": "assistant", "content": "it is blue"}]
    row = {
        "chosen": [*assistant, {"role": "user", "content": "yes"}],
        "rejected": [*assistant, {"role": "user", "content": "no"}],
    }
    with pytest.raises(PreferenceFormatError, match="ends with an assistant turn"):
        parse_pair(row)


def test_labels_predict_every_completion_token_and_nothing_else(tokenizer):
    long_prompt = [{"role": "user", "content": "hello world hello"}]
    yes = [{"role": "assistant", "content": "yes"}]
    rows = [
        EXPLICIT_ROW,
        {"prompt": long_prompt, "chosen": yes, "rejected": REJECTED},
    ]
    batch, dropped = collate_rows(
        rows, tokenizer, max_length=64, pad_token_id=0, pad_to_multiple_of=4
    )
    assert dropped == 0
    assert batch.chosen.input_ids.shape == (2, 12)
    first_ids = [int(value) for value in batch.chosen.input_ids[0]]
    first_labels = [int(value) for value in batch.chosen.labels[0]]
    # Prompt positions predict nothing; the completion occupies four positions.
    assert first_labels[:4] == [-100] * 4
    assert first_labels[4:8] == first_ids[5:9]
    assert first_labels[8:] == [-100] * 4
    # Padding is not a target and does not reach the loss.
    assert first_ids[9:] == [0, 0, 0]
    assert [int(value) for value in batch.chosen.response_lengths] == [4, 2]


def test_batch_padding_rounds_up_without_exceeding_the_length_limit(tokenizer):
    pair = parse_pair(EXPLICIT_ROW)
    branch = branch_for(tokenizer, pair, pair.chosen)
    assert branch.response_length == 4
    padded = pad_branch([branch], pad_token_id=0, pad_to_multiple_of=8, max_length=64)
    assert padded.input_ids.shape == (1, 16)
    capped = pad_branch([branch], pad_token_id=0, pad_to_multiple_of=64, max_length=9)
    assert capped.input_ids.shape == (1, 9)


def test_overlong_conversations_lose_prompt_tokens_before_completion_tokens(tokenizer):
    prompt = [{"role": "user", "content": "hello " * 10}]
    pair = parse_pair({"prompt": prompt, "chosen": CHOSEN, "rejected": REJECTED})
    branch = format_branch(tokenizer, pair.prompt, pair.chosen, max_length=9)
    assert branch.response_length == 4
    assert branch.prompt_length == 5
    assert tokens(tokenizer, branch.input_ids[branch.prompt_length :]) == [
        "it",
        "is",
        "blue",
        "<|end|>",
    ]


def test_a_completion_longer_than_the_limit_keeps_its_opening_tokens(tokenizer):
    prompt = [{"role": "user", "content": "hello"}]
    completion = [{"role": "assistant", "content": "it is blue it is blue it is blue"}]
    pair = parse_pair({"prompt": prompt, "chosen": completion, "rejected": REJECTED})
    branch = format_branch(tokenizer, pair.prompt, pair.chosen, max_length=8)
    assert branch.prompt_length == 1
    response = tokens(tokenizer, branch.input_ids[branch.prompt_length :])
    assert response == ["it", "is", "blue", "it", "is", "blue", "it"]


def test_rows_without_a_usable_completion_are_dropped_and_counted(tokenizer):
    impossible = {
        "prompt": [{"role": "user", "content": "hello"}],
        "chosen": CHOSEN,
        "rejected": CHOSEN,
    }
    batch, dropped = collate_rows(
        [impossible, EXPLICIT_ROW], tokenizer, max_length=64, pad_token_id=0, pad_to_multiple_of=1
    )
    assert dropped == 1
    assert batch.size == 1
    empty, dropped = collate_rows(
        [impossible], tokenizer, max_length=64, pad_token_id=0, pad_to_multiple_of=1
    )
    assert dropped == 1
    assert empty.size == 0
    assert empty.chosen.input_ids.shape == (0, 0)


def test_a_prompt_repeated_at_the_start_of_both_completions_is_not_rendered_twice():
    # allenai/tulu-3-sft-reused-off-policy names the prompt and then repeats it as the
    # first message of chosen and rejected.
    user = {"role": "user", "content": "How many eyes do spiders have?"}
    chosen = {"role": "assistant", "content": "Usually eight."}
    rejected = {"role": "assistant", "content": "It varies."}
    pair = parse_pair(
        {"prompt": user["content"], "chosen": [user, chosen], "rejected": [user, rejected]}
    )
    assert pair.prompt == (user,)
    assert pair.chosen == (chosen,)
    assert pair.rejected == (rejected,)
