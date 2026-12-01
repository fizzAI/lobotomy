"""Reward-model environment: dataset sources, pair rendering, and classifier scoring."""

import types

import pytest
import torch

from lobotomy.experiments.rl import RewardBatch
from lobotomy.rl.envs import EnvConfig
from lobotomy.rl.envs.reward_model import (
    RewardModelConfig,
    RewardModelJudge,
    render_pair,
    score_texts,
)

from .fake_datasets import install_fake_datasets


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


def test_prompt_source_builds_reward_metadata(monkeypatch):
    calls = []
    rows = [
        {"prompt": "Write a poem."},
        {"prompt": "  "},
        {"prompt": [{"role": "user", "content": "Hi"}]},
    ]
    install_fake_datasets(monkeypatch, rows, calls)
    config = RewardModelConfig(
        model="fake/rm", dataset="fake/ds", num_prompts=2, num_eval_prompts=1, pool_size=10
    )
    env = config.build()
    assert calls == [("fake/ds", None, "train", True)]
    assert len(env.train_prompts) == 2
    assert len(env.eval_prompts) == 1
    assert env.rewards[0].name == "reward_model"
    train_prompts = {r["metadata"]["prompt"] for r in env.train_prompts}
    eval_prompts = {r["metadata"]["prompt"] for r in env.eval_prompts}
    assert eval_prompts <= {"Write a poem.", "Hi"}
    assert len(eval_prompts) == 1
    assert train_prompts <= {"Write a poem.", "Hi"}
    assert train_prompts.isdisjoint(eval_prompts)
    assert all(r["text"] == r["metadata"]["prompt"] for r in env.train_prompts)
    chat = [r for r in env.train_prompts + env.eval_prompts if "messages" in r["metadata"]]
    assert chat
    assert chat[0]["metadata"]["messages"] == [{"role": "user", "content": "Hi"}]


def test_sft_source_reads_the_messages_column(monkeypatch):
    calls = []
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Question."},
                {"role": "assistant", "content": "Answer."},
            ]
        }
    ]
    install_fake_datasets(monkeypatch, rows, calls)
    config = RewardModelConfig(
        source="sft",
        model="fake/rm",
        dataset="fake/sft",
        dataset_config="subset",
        num_prompts=2,
        num_eval_prompts=0,
    )
    env = config.build()
    assert calls == [("fake/sft", "subset", "train", True)]
    assert env.eval_prompts == []
    record = env.train_prompts[0]
    assert record["metadata"]["prompt"] == "Question."
    assert record["metadata"]["messages"] == [{"role": "user", "content": "Question."}]


def test_build_is_deterministic_and_samples_without_repeats(monkeypatch):
    rows = [{"prompt": f"Prompt {i}."} for i in range(8)]
    install_fake_datasets(monkeypatch, rows, [])
    config = RewardModelConfig(
        model="fake/rm", dataset="fake/ds", num_prompts=6, num_eval_prompts=2
    )
    first = config.build()
    second = config.build()
    assert first.train_prompts == second.train_prompts
    assert first.eval_prompts == second.eval_prompts
    assert len({r["metadata"]["prompt"] for r in first.train_prompts}) == 6


def test_config_validation():
    with pytest.raises(ValueError, match=r"env\.dataset"):
        RewardModelConfig(model="fake/rm").build()
    with pytest.raises(ValueError, match=r"env\.model"):
        RewardModelConfig(dataset="fake/ds").build()
    with pytest.raises(ValueError, match="batch_size"):
        RewardModelConfig(model="fake/rm", dataset="fake/ds", batch_size=0)
    with pytest.raises(ValueError, match="max_length"):
        RewardModelConfig(model="fake/rm", dataset="fake/ds", max_length=0)
    with pytest.raises(ValueError, match="pool_size"):
        RewardModelConfig(model="fake/rm", dataset="fake/ds", pool_size=0)


def test_config_roundtrip():
    config = RewardModelConfig(model="fake/rm", dataset="fake/ds", use_chat_template=False)
    assert EnvConfig.from_dict(config.as_config_dict()) == config


class TemplateTokenizer:
    chat_template = "probe"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize
        assert not add_generation_prompt
        return "".join(f"[{m['role']}]{m['content']}" for m in messages)


def test_render_pair_uses_messages_and_template():
    tokenizer = TemplateTokenizer()
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]
    metadata = {"prompt": "Be brief.\nHi", "messages": messages}
    assert render_pair(tokenizer, "ignored", "Hello", metadata, use_chat_template=True) == (
        "[system]Be brief.[user]Hi[assistant]Hello"
    )
    assert render_pair(tokenizer, "ignored", "Hello", {}, use_chat_template=True) == (
        "[user]ignored[assistant]Hello"
    )


def test_render_pair_without_template_joins_texts():
    tokenizer = TemplateTokenizer()
    metadata = {"prompt": "Be brief.\nHi", "messages": [{"role": "user", "content": "Hi"}]}
    assert render_pair(tokenizer, "ignored", "Hello", metadata, use_chat_template=False) == (
        "Be brief.\nHi\nHello"
    )
    assert render_pair(object(), "Prompt.", "Done", {}, use_chat_template=True) == "Prompt.\nDone"


class FakeBatch(dict):
    def to(self, device):
        self.device = device
        return self


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(
        self, texts, *, padding, truncation, max_length, return_tensors, add_special_tokens
    ):
        self.calls.append(
            (list(texts), padding, truncation, max_length, return_tensors, add_special_tokens)
        )
        return FakeBatch(texts=list(texts))


class FakeChatTokenizer(FakeTokenizer):
    chat_template = "probe"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize
        assert not add_generation_prompt
        return "RENDERED"


class FakeModel:
    def __init__(self, scores):
        self.scores = scores

    def __call__(self, texts):
        return types.SimpleNamespace(logits=torch.tensor([self.scores[t] for t in texts]))


def test_score_texts_batches_and_reads_single_logits():
    tokenizer = FakeTokenizer()
    model = FakeModel({"a": [0.5], "b": [1.5], "c": [2.5]})
    scores = score_texts(
        tokenizer,
        model,
        ["a", "b", "c"],
        batch_size=2,
        max_length=64,
        device=torch.device("cpu"),
    )
    assert scores == [0.5, 1.5, 2.5]
    assert [len(call[0]) for call in tokenizer.calls] == [2, 1]
    assert tokenizer.calls[0] == (["a", "b"], True, True, 64, "pt", True)


def test_score_texts_expects_the_class_index():
    tokenizer = FakeTokenizer()
    model = FakeModel({"a": [0.0, 1.0], "b": [1.0, 0.0]})
    scores = score_texts(
        tokenizer,
        model,
        ["a", "b"],
        batch_size=2,
        max_length=64,
        device=torch.device("cpu"),
    )
    assert scores[0] == pytest.approx(0.7310586, rel=1e-5)
    assert scores[1] == pytest.approx(0.2689414, rel=1e-5)


def test_judge_renders_scores_and_loads_once(monkeypatch):
    loads = []
    tokenizer = FakeTokenizer()
    model = FakeModel({"p\na": [1.0], "p\nb": [2.0], "p\nc": [3.0]})
    judge = RewardModelJudge("fake/rm", batch_size=2, max_length=64, device="cpu")

    def load():
        loads.append(True)
        return tokenizer, model

    monkeypatch.setattr(judge, "_load", load)
    batch = reward_batch(["a", "b", "c"], [{"prompt": "p"}] * 3)
    assert judge.score(batch) == [1.0, 2.0, 3.0]
    assert judge.score(batch) == [1.0, 2.0, 3.0]
    assert len(loads) == 1
    assert tokenizer.calls[0][0] == ["p\na", "p\nb"]
    assert tokenizer.calls[0][-1] is True


def test_judge_does_not_add_special_tokens_to_templated_pairs(monkeypatch):
    tokenizer = FakeChatTokenizer()
    model = FakeModel({"RENDERED": [1.0]})
    judge = RewardModelJudge("fake/rm", device="cpu")
    monkeypatch.setattr(judge, "_load", lambda: (tokenizer, model))
    batch = reward_batch(["a"], [{"prompt": "p"}])
    assert judge.score(batch) == [1.0]
    assert tokenizer.calls[0][0] == ["RENDERED"]
    assert tokenizer.calls[0][-1] is False
