"""IF-RLVR environment: verifiers, constraint sampling, prompt sources, and reward."""

import random
import sys
import types

import pytest

from lobotomy.experiments.rl import RewardBatch
from lobotomy.rl.envs.if_constraints import (
    CONFLICTS,
    CONSTRAINTS,
    constraint_satisfied,
    loose_variants,
    sample_constraints,
)
from lobotomy.rl.envs.ifrlvr import (
    IFRLVRConfig,
    _append_constraints,
    ifrlvr_reward,
    prompt_record,
    sft_record,
)

#: (spec, passing response, failing response) for every constraint type.
CASES: list[tuple[dict, str, str]] = [
    ({"type": "keywords:existence", "keywords": ["river", "sun"]}, "the river and sun", "the sea"),
    (
        {"type": "keywords:frequency", "keyword": "river", "frequency": 2, "relation": "at least"},
        "river river",
        "river",
    ),
    (
        {"type": "keywords:frequency", "keyword": "river", "frequency": 2, "relation": "less than"},
        "river",
        "river river",
    ),
    ({"type": "keywords:forbidden_words", "forbidden_words": ["river"]}, "the sea", "the River"),
    (
        {
            "type": "keywords:letter_frequency",
            "letter": "e",
            "frequency": 3,
            "relation": "at least",
        },
        "tree bee",
        "cat",
    ),
    (
        {"type": "length_constraints:number_words", "num_words": 3, "relation": "at least"},
        "one two three",
        "one two",
    ),
    (
        {"type": "length_constraints:number_sentences", "num_sentences": 2, "relation": "at least"},
        "One. Two.",
        "One.",
    ),
    ({"type": "length_constraints:number_paragraphs", "num_paragraphs": 2}, "a\n***\nb", "a b"),
    ({"type": "detectable_format:json_format"}, '{"a": 1}', "not json"),
    ({"type": "detectable_format:json_format"}, '```json\n{"a": 1}\n```', "not json"),
    ({"type": "detectable_format:title"}, "<<My Title>> body", "no title"),
    (
        {"type": "detectable_format:number_highlighted_sections", "num_highlights": 1},
        "*section*",
        "plain",
    ),
    ({"type": "detectable_format:number_bullet_lists", "num_bullets": 2}, "* a\n* b", "* a"),
    (
        {"type": "detectable_format:multiple_sections", "num_sections": 2},
        "Section 1 text Section 2 text",
        "Section 1 only",
    ),
    ({"type": "detectable_content:postscript"}, "answer\nP.S. note", "answer"),
    (
        {"type": "detectable_content:number_placeholders", "num_placeholders": 2},
        "[a] and [b]",
        "[a]",
    ),
    ({"type": "change_case:english_lowercase"}, "all lower", "Mixed"),
    ({"type": "change_case:english_capital"}, "ALL UPPER", "Mixed"),
    ({"type": "startend:end_checker", "end_phrase": "the end"}, "stuff the end", "the end stuff"),
    ({"type": "startend:quotation"}, '"quoted"', "not quoted"),
    ({"type": "punctuation:no_comma"}, "no commas here", "one, two"),
    (
        {"type": "combination:repeat_prompt", "request": "Write a poem."},
        "Write a poem.\nHere it is",
        "Here it is",
    ),
    ({"type": "word_once", "keyword": "river"}, "the river flows", "river river"),
    ({"type": "exclude_word_harder", "word": "poem"}, "a verse", "the Poem"),
    ({"type": "letter_counting2", "letter": "e", "num": 2}, "tree", "cat"),
    ({"type": "paragraphs2", "num_paragraphs": 2}, "a\n\nb", "a\nb"),
    ({"type": "paragraphs2", "num_paragraphs": 2}, "a\n\nb", "a\n\nb\n\nc"),
    ({"type": "first_word_answer", "word": "sure"}, "Sure, here it is", "Here it is"),
    ({"type": "last_word_answer", "word": "done"}, "all done", "done already"),
    (
        {"type": "first_word_sent", "word": "sure"},
        "Sure thing. Sure again.",
        "Sure thing. Not sure.",
    ),
    (
        {"type": "last_word_sent", "word": "done"},
        "All done. Work done.",
        "All done. Work finished.",
    ),
    ({"type": "copying_simple", "request": "Write a poem."}, "Write a poem.", "Write a poem.\nNo"),
    (
        {"type": "copying_multiple", "request": "Hi.", "num": 2},
        "Hi.******Hi.",
        "Hi.******Hi.******Hi.",
    ),
    ({"type": "punctuation_dot"}, "no dots here!", "a dot."),
    ({"type": "punctuation_exclam"}, "calm.", "wow!"),
    ({"type": "count_unique"}, "all unique words", "word word"),
    ({"type": "start_end"}, "hello world hello", "hello world"),
    ({"type": "start_end"}, "hello world hello", "hello world hello."),
    ({"type": "square_brackets"}, "[hello] [world]", "[hello] world"),
    ({"type": "palindrome"}, "a racecar here", "no palindromes"),
]


@pytest.mark.parametrize(("spec", "good", "bad"), CASES, ids=[c[0]["type"] for c in CASES])
def test_verifiers(spec, good, bad):
    assert CONSTRAINTS[spec["type"]].verify(good, spec)
    assert not CONSTRAINTS[spec["type"]].verify(bad, spec)


def test_every_constraint_type_has_cases():
    covered = {spec["type"] for spec, _, _ in CASES}
    assert covered == set(CONSTRAINTS)


def test_loose_variants_accept_cleaned_responses():
    spec = {"type": "startend:end_checker", "end_phrase": "the end"}
    response = "the end\nExtra line"
    assert not constraint_satisfied(response, spec, loose=False)
    assert constraint_satisfied(response, spec, loose=True)
    starred = "intro\n*the end*"
    assert constraint_satisfied(
        starred, {"type": "startend:end_checker", "end_phrase": "the end"}, loose=True
    )
    assert "the end" in loose_variants(response)


def test_conflicts_are_symmetric_and_sampling_respects_them():
    for name, others in CONFLICTS.items():
        for other in others:
            assert name in CONFLICTS[other]
    for seed in range(30):
        pairs = sample_constraints(random.Random(seed), "Write a poem about the sea.", 4)
        names = [spec["type"] for spec, _ in pairs]
        assert 1 <= len(names) <= 4
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                assert b not in CONFLICTS[a]
        for spec, sentence in pairs:
            assert spec["type"]
            assert sentence


def test_copying_constraints_are_solo():
    for seed in range(100):
        pairs = sample_constraints(random.Random(seed), "Write a poem.", 6)
        names = [spec["type"] for spec, _ in pairs]
        if "copying_simple" in names or "copying_multiple" in names:
            assert len(names) == 1


def test_sft_record_truncates_at_first_user():
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "First question."},
        {"role": "assistant", "content": "Answer."},
        {"role": "user", "content": "Follow-up."},
    ]
    record = sft_record(messages)
    assert record is not None
    assert record["messages"] == messages[:2]
    assert record["text"] == "Be brief.\nFirst question."
    assert sft_record([{"role": "assistant", "content": "x"}]) is None
    assert sft_record([{"role": "user", "content": "  "}]) is None
    assert sft_record("not a list") is None


def test_prompt_record_shapes():
    assert prompt_record("Write a poem.") == {"text": "Write a poem."}
    assert prompt_record("  ") is None
    messages = [{"role": "user", "content": "Hi"}]
    record = prompt_record(messages)
    assert record is not None
    assert record["messages"] == messages
    assert record["text"] == "Hi"
    assert prompt_record(42) is None


def test_append_constraints_preserves_chat_structure():
    pairs = [({"type": "punctuation:no_comma"}, "No commas.")]
    text_record = _append_constraints({"text": "Write a poem."}, pairs)
    assert text_record["text"] == "Write a poem.\nNo commas."
    assert text_record["metadata"]["instruction"] == "Write a poem."
    base = {
        "text": "Be brief.\nHi",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ],
    }
    record = _append_constraints(base, pairs)
    assert record["messages"][0]["content"] == "Be brief."
    assert record["messages"][1]["content"] == "Hi\nNo commas."
    assert base["messages"][1]["content"] == "Hi"


def reward_batch(completions, metadata):
    return RewardBatch(
        prompts=[""] * len(completions),
        completions=completions,
        prompt_ids=[[] for _ in completions],
        completion_ids=[[] for _ in completions],
        metadata=metadata,
        group_ids=list(range(len(completions))),
        termination_reasons=["eos"] * len(completions),
    )


def test_reward_sums_satisfied_constraints():
    constraints = [
        {"type": "punctuation:no_comma"},
        {"type": "startend:end_checker", "end_phrase": "the end"},
    ]
    batch = reward_batch(["clean the end", "clean, the end"], [{"constraints": constraints}] * 2)
    assert ifrlvr_reward(batch, loose=False) == [2.0, 1.0]


class FakeStream:
    def __init__(self, rows):
        self.rows = rows

    def take(self, n):
        return iter(self.rows[:n])


def install_fake_datasets(monkeypatch, rows, calls):
    def load_dataset(dataset, *, name, split, streaming):
        calls.append((dataset, name, split, streaming))
        return FakeStream(rows)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))


def test_hf_prompt_source(monkeypatch):
    calls = []
    rows = [
        {"prompt": "Write a poem."},
        {"prompt": ""},
        {"prompt": [{"role": "user", "content": "Hi"}]},
    ]
    install_fake_datasets(monkeypatch, rows, calls)
    config = IFRLVRConfig(
        source="prompts", dataset="fake/ds", num_prompts=6, num_eval_prompts=2, pool_size=10
    )
    env = config.build()
    assert calls == [("fake/ds", None, "train", True)]
    assert len(env.train_prompts) == 6
    assert len(env.eval_prompts) == 2
    for record in env.train_prompts + env.eval_prompts:
        assert record["metadata"]["constraints"]
        assert record["metadata"]["instruction"] in {"Write a poem.", "Hi"}


def test_hf_sft_source(monkeypatch):
    calls = []
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Question."},
                {"role": "assistant", "content": "Answer."},
            ]
        },
        {"messages": [{"role": "assistant", "content": "No user."}]},
    ]
    install_fake_datasets(monkeypatch, rows, calls)
    config = IFRLVRConfig(
        source="sft",
        dataset="fake/sft",
        dataset_config="subset",
        messages_column="messages",
        num_prompts=4,
        num_eval_prompts=0,
    )
    env = config.build()
    assert calls == [("fake/sft", "subset", "train", True)]
    assert len(env.train_prompts) == 4
    for record in env.train_prompts:
        assert len(record["messages"]) == 1
        assert record["messages"][0]["role"] == "user"
        assert record["messages"][0]["content"].startswith("Question.")
        assert "Answer." not in record["text"]


def test_hf_source_validation(monkeypatch):
    with pytest.raises(ValueError, match="require env"):
        IFRLVRConfig(source="prompts")
    install_fake_datasets(monkeypatch, [{"other": "x"}], [])
    with pytest.raises(ValueError, match="no usable rows"):
        IFRLVRConfig(source="prompts", dataset="fake/ds").build()


def test_synthetic_build_deterministic_and_held_out():
    first = IFRLVRConfig(num_prompts=16, num_eval_prompts=4, seed=3).build()
    second = IFRLVRConfig(num_prompts=16, num_eval_prompts=4, seed=3).build()
    assert first.train_prompts == second.train_prompts
    train_instructions = {r["metadata"]["instruction"] for r in first.train_prompts}
    eval_instructions = {r["metadata"]["instruction"] for r in first.eval_prompts}
    assert train_instructions.isdisjoint(eval_instructions)
