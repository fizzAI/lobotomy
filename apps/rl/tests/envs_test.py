"""Environment builds and reward functions; tokenization is covered in prompts_test."""

import pytest

from lobotomy.experiments.rl import RewardBatch
from lobotomy.rl.envs.addition import AdditionConfig, correct_reward
from lobotomy.rl.envs.echo import EchoConfig, exact_reward
from lobotomy.rl.envs.instruct import InstructConfig, constraint_reward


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


def test_addition_prompts_and_rewards():
    env = AdditionConfig(num_prompts=16, num_eval_prompts=4, max_operand=99).build()
    assert len(env.train_prompts) == 16
    assert len(env.eval_prompts) == 4
    for record in env.train_prompts:
        a, b = record["metadata"]["a"], record["metadata"]["b"]
        assert record["metadata"]["answer"] == str(a + b)
        assert record["text"] == f"{a} + {b} ="
    train_pairs = {(r["metadata"]["a"], r["metadata"]["b"]) for r in env.train_prompts}
    eval_pairs = {(r["metadata"]["a"], r["metadata"]["b"]) for r in env.eval_prompts}
    assert train_pairs.isdisjoint(eval_pairs)

    metadata = [{"answer": "42"}] * 5
    batch = reward_batch([" 42", "the answer is 42", "41", "no digits", "1 2 42"], metadata)
    assert correct_reward(batch) == [1.0, 1.0, 0.0, 0.0, 1.0]
    assert env.rewards[0].name == "correct"


def test_addition_determinism_and_tiny_range():
    first = AdditionConfig(num_prompts=8, seed=3).build()
    second = AdditionConfig(num_prompts=8, seed=3).build()
    assert first.train_prompts == second.train_prompts
    # One distinct pair must not loop forever; every answer is 0.
    tiny = AdditionConfig(num_prompts=4, num_eval_prompts=2, max_operand=0).build()
    assert len(tiny.train_prompts) == 4
    assert len(tiny.eval_prompts) == 2
    assert all(r["metadata"]["answer"] == "0" for r in tiny.train_prompts + tiny.eval_prompts)


def test_echo_prompts_and_rewards():
    env = EchoConfig(num_prompts=16, num_eval_prompts=4).build()
    assert len(env.train_prompts) == 16
    train_words = {r["metadata"]["word"] for r in env.train_prompts}
    eval_words = {r["metadata"]["word"] for r in env.eval_prompts}
    assert train_words.isdisjoint(eval_words)
    for record in env.train_prompts:
        word = record["metadata"]["word"]
        assert 3 <= len(word) <= 8
        assert record["text"] == f"Repeat exactly: {word}\n"

    metadata = [{"word": "bako"}, {"word": "bako"}]
    assert exact_reward(reward_batch(["bako", " bako \n"], metadata)) == [1.0, 1.0]
    assert exact_reward(reward_batch(["Bako", "bako!"], metadata)) == [0.0, 0.0]
    assert env.rewards[0].name == "exact"


def test_echo_determinism_and_tiny_range():
    first = EchoConfig(num_prompts=8, seed=3).build()
    second = EchoConfig(num_prompts=8, seed=3).build()
    assert first.train_prompts == second.train_prompts
    # 15 one-letter words exist; asking for more must repeat rather than loop forever.
    tiny = EchoConfig(num_prompts=20, num_eval_prompts=2, min_word_length=1, max_word_length=1)
    assert len(tiny.build().train_prompts) == 20


def test_instruct_prompts_and_constraints():
    env = InstructConfig(num_prompts=32, num_eval_prompts=8, max_constraints=2).build()
    assert len(env.train_prompts) == 32
    assert len(env.eval_prompts) == 8
    train_texts = {r["text"] for r in env.train_prompts}
    assert train_texts.isdisjoint({r["text"] for r in env.eval_prompts})
    for record in env.train_prompts:
        constraints = record["metadata"]["constraints"]
        assert 1 <= len(constraints) <= 2
        kinds = [c["type"] for c in constraints]
        assert len(kinds) == len(set(kinds))
        if "json" in kinds:
            assert kinds == ["json"]
        assert record["text"].startswith(record["metadata"]["instruction"])
    assert env.rewards[0].name == "constraints"


def test_instruct_reward_scores_each_constraint():
    def batch(completion, constraints):
        return reward_batch([completion], [{"constraints": constraints}])

    exact = {"type": "word_count", "relation": "exact", "value": 3}
    assert constraint_reward(batch("one two three", [exact])) == [1.0]
    assert constraint_reward(batch("one two", [exact])) == [0.0]
    at_least = {"type": "word_count", "relation": "at_least", "value": 3}
    assert constraint_reward(batch("one two three four", [at_least])) == [1.0]
    at_most = {"type": "word_count", "relation": "at_most", "value": 3}
    assert constraint_reward(batch("one two three four", [at_most])) == [0.0]

    keyword = {"type": "keyword", "value": "river"}
    assert constraint_reward(batch("The RIVER flows", [keyword])) == [1.0]
    assert constraint_reward(batch("the sea", [keyword])) == [0.0]

    lowercase = {"type": "lowercase"}
    assert constraint_reward(batch("all lower", [lowercase])) == [1.0]
    assert constraint_reward(batch("Not lower", [lowercase])) == [0.0]

    end_with = {"type": "end_with", "value": "thank you"}
    assert constraint_reward(batch("well done, thank you \n", [end_with])) == [1.0]
    assert constraint_reward(batch("thank you, done", [end_with])) == [0.0]

    json_spec = {"type": "json"}
    assert constraint_reward(batch('{"a": 1}', [json_spec])) == [1.0]
    assert constraint_reward(batch("[1, 2]", [json_spec])) == [0.0]
    assert constraint_reward(batch("not json", [json_spec])) == [0.0]

    # Partial credit: one of two constraints satisfied.
    assert constraint_reward(batch("one two three", [exact, keyword])) == [0.5]


def test_instruct_determinism_and_validation():
    first = InstructConfig(num_prompts=8, seed=3).build()
    second = InstructConfig(num_prompts=8, seed=3).build()
    assert first.train_prompts == second.train_prompts
    with pytest.raises(ValueError, match="max_constraints"):
        InstructConfig(max_constraints=4)
