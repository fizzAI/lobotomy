"""Environment builds and reward functions, using the offline byte tokenizer."""

from lobotomy.experiments.rl import RewardBatch
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.rl.envs.addition import AdditionConfig, correct_reward
from lobotomy.rl.envs.echo import EchoConfig, exact_reward


def tokenizer():
    return TokenizerConfig.bytes().build()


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
    env = AdditionConfig(num_prompts=16, num_eval_prompts=4, max_operand=99).build(tokenizer())
    assert len(env.train_prompts) == 16
    assert len(env.eval_prompts) == 4
    tok = tokenizer()
    for record in env.train_prompts:
        a, b = record["metadata"]["a"], record["metadata"]["b"]
        assert record["metadata"]["answer"] == str(a + b)
        assert tok.decode(record["input_ids"]) == f"{a} + {b} ="
    train_pairs = {(r["metadata"]["a"], r["metadata"]["b"]) for r in env.train_prompts}
    eval_pairs = {(r["metadata"]["a"], r["metadata"]["b"]) for r in env.eval_prompts}
    assert train_pairs.isdisjoint(eval_pairs)

    metadata = [{"answer": "42"}] * 5
    batch = reward_batch([" 42", "the answer is 42", "41", "no digits", "1 2 42"], metadata)
    assert correct_reward(batch) == [1.0, 1.0, 0.0, 0.0, 1.0]
    assert env.rewards[0].name == "correct"


def test_addition_determinism_and_tiny_range():
    first = AdditionConfig(num_prompts=8, seed=3).build(tokenizer())
    second = AdditionConfig(num_prompts=8, seed=3).build(tokenizer())
    assert first.train_prompts == second.train_prompts
    # One distinct pair must not loop forever; every answer is 0.
    tiny = AdditionConfig(num_prompts=4, num_eval_prompts=2, max_operand=0).build(tokenizer())
    assert len(tiny.train_prompts) == 4
    assert len(tiny.eval_prompts) == 2
    assert all(r["metadata"]["answer"] == "0" for r in tiny.train_prompts + tiny.eval_prompts)


def test_echo_prompts_and_rewards():
    env = EchoConfig(num_prompts=16, num_eval_prompts=4).build(tokenizer())
    assert len(env.train_prompts) == 16
    train_words = {r["metadata"]["word"] for r in env.train_prompts}
    eval_words = {r["metadata"]["word"] for r in env.eval_prompts}
    assert train_words.isdisjoint(eval_words)
    for record in env.train_prompts:
        word = record["metadata"]["word"]
        assert 3 <= len(word) <= 8
        assert tokenizer().decode(record["input_ids"]) == f"Repeat exactly: {word}\n"

    metadata = [{"word": "bako"}, {"word": "bako"}]
    assert exact_reward(reward_batch(["bako", " bako \n"], metadata)) == [1.0, 1.0]
    assert exact_reward(reward_batch(["Bako", "bako!"], metadata)) == [0.0, 0.0]
    assert env.rewards[0].name == "exact"


def test_echo_determinism_and_tiny_range():
    first = EchoConfig(num_prompts=8, seed=3).build(tokenizer())
    second = EchoConfig(num_prompts=8, seed=3).build(tokenizer())
    assert first.train_prompts == second.train_prompts
    # 15 one-letter words exist; asking for more must repeat rather than loop forever.
    tiny = EchoConfig(num_prompts=20, num_eval_prompts=2, min_word_length=1, max_word_length=1)
    assert len(tiny.build(tokenizer()).train_prompts) == 20
