import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from lobotomy.cli import Duration
from lobotomy.cli.callbacks import Callback
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.experiments.rl import (
    RewardBatch,
    RewardSpec,
    RLAlgorithm,
    RLPromptDataLoader,
    RLTrainerConfig,
    RLTrainModuleConfig,
)
from lobotomy.experiments.rl.loss import group_advantages, overlong_penalty, policy_loss
from lobotomy.experiments.rl.rewards import evaluate_rewards
from lobotomy.modeling.generate import GenerationConfig
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.train.optim import AdamWConfig


class ToyTokenizer:
    def decode(self, token_ids, *, skip_special_tokens=True):
        return " ".join(str(i) for i in token_ids if not skip_special_tokens or i not in (0, 1))


def make_module(algorithm="grpo", microbatch_size=2, kl_coef=0.0, rewards=None, **kwargs):
    model_config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=16,
        n_layers=1,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    config = RLTrainModuleConfig(
        optim=AdamWConfig(lr=0.01),
        generation=GenerationConfig(
            pad_token_id=0, eos_token_id=1, max_new_tokens=4, temperature=0.8, use_cache=False
        ),
        algorithm=algorithm,
        group_size=4,
        microbatch_size=microbatch_size,
        max_sequence_length=16,
        kl_coef=kl_coef,
        **kwargs,
    )
    if rewards is None:
        rewards = [
            RewardSpec(
                "variety", lambda batch: [float(i % 4) for i in range(len(batch.completions))]
            )
        ]
    return config.build(
        model_config.build(init_device="meta"),
        torch.device("cpu"),
        tokenizer=ToyTokenizer(),
        rewards=rewards,
    )


def make_loader(tmp_path, count=4, batch_size=2):
    return RLPromptDataLoader(
        [
            {"input_ids": [2, 3] if i % 2 else [4], "metadata": {"answer": str(i)}}
            for i in range(count)
        ],
        work_dir=tmp_path,
        global_batch_size=batch_size,
        shuffle=False,
    )


def make_trainer(tmp_path, module, steps=2, **kwargs):
    return RLTrainerConfig(
        save_folder=str(tmp_path),
        device="cpu",
        max_duration=Duration.steps(steps),
        rollout_prompt_batch_size=2,
        no_checkpoints=True,
        no_evals=True,
        **kwargs,
    ).build(module, make_loader(tmp_path))


@pytest.mark.parametrize("algorithm", [RLAlgorithm.grpo, RLAlgorithm.gspo, RLAlgorithm.dapo])
def test_objective_values_and_gradients(algorithm):
    current = torch.tensor([[0.0, 0.0], [0.0, 0.0]], requires_grad=True)
    old = -torch.tensor([[1.4, 0.9], [0.7, 9.0]]).log()
    advantages = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[True, True], [True, False]])
    loss, _ = policy_loss(
        current, old, advantages, mask, algorithm=algorithm, clip_low=0.2, clip_high=0.3
    )
    if algorithm == RLAlgorithm.gspo:
        ratio = (1.4 * 0.9) ** 0.5
        expected = -(ratio - 0.8) / 2
        gradient = torch.tensor([[-ratio / 4, -ratio / 4], [0.0, 0.0]])
    elif algorithm == RLAlgorithm.grpo:
        expected = -((1.3 + 0.9) / 2 - 0.8) / 2
        gradient = torch.tensor([[0.0, -0.9 / 4], [0.0, 0.0]])
    else:
        expected = -(1.3 + 0.9 - 0.8) / 3
        gradient = torch.tensor([[0.0, -0.9 / 3], [0.0, 0.0]])
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    torch.testing.assert_close(current.grad, gradient)


@pytest.mark.parametrize("algorithm", [RLAlgorithm.grpo, RLAlgorithm.gspo, RLAlgorithm.dapo])
def test_loss_masks_and_kl(algorithm):
    current = torch.tensor([[0.0, float("nan")]], requires_grad=True)
    old = torch.tensor([[0.0, float("nan")]], requires_grad=True)
    ref = torch.tensor([[0.5, float("nan")]])
    loss, metrics = policy_loss(
        current,
        old,
        torch.tensor([0.0]),
        torch.tensor([[True, False]]),
        algorithm=algorithm,
        clip_low=0.2,
        clip_high=0.2,
        reference_log_probs=ref,
        kl_coef=0.1,
    )
    assert loss.item() == pytest.approx(0.1 * (torch.exp(torch.tensor(0.5)).item() - 1.5))
    assert torch.isfinite(metrics["KL"])
    loss.backward()
    assert old.grad is None
    assert current.grad[0, 1] == 0


def test_advantages_and_length_shaping():
    torch.testing.assert_close(
        group_advantages(torch.tensor([1.0, 1.0, 0.0, 2.0]), 2), torch.tensor([0.0, 0.0, -1.0, 1.0])
    )
    torch.testing.assert_close(
        overlong_penalty(torch.tensor([6, 8, 9, 10, 11]), 10, 2),
        torch.tensor([0.0, 0.0, -0.5, -1.0, -1.0]),
    )


def test_reward_validation():
    batch = RewardBatch(
        ["p", "p"], ["a", "b"], [[1], [1]], [[2], [3]], [{}, {}], [0, 0], ["eos", "length"]
    )
    values = torch.tensor([1.0, 2.0], requires_grad=True)
    assert not evaluate_rewards([RewardSpec("test", lambda _: values)], batch)["test"].requires_grad
    for bad in ([1.0], [float("nan"), 0.0], [[1.0], [2.0]]):
        with pytest.raises(RuntimeError, match="Reward 'broken' failed"):
            evaluate_rewards([RewardSpec("broken", MagicMock(return_value=bad))], batch)


@pytest.mark.parametrize("algorithm", [RLAlgorithm.grpo, RLAlgorithm.gspo, RLAlgorithm.dapo])
def test_rollouts_and_microbatch_equivalence(tmp_path, algorithm):
    module = make_module(algorithm, kl_coef=0.1)
    module._trainer = MagicMock()
    seen = []

    def reward(batch):
        seen.append(batch)
        return [float(i % 4) for i in range(len(batch.completions))]

    module.rewards = [RewardSpec("variety", reward, 2.0)]
    loader = make_loader(tmp_path)
    loader.reshuffle(1)
    rollout = module.collect_rollouts(next(iter(loader)))
    assert rollout.num_groups == 2
    assert seen[0].metadata == [{"answer": "0"}] * 4 + [{"answer": "1"}] * 4
    assert seen[0].group_ids == [0] * 4 + [1] * 4
    for i, (prompt, completion) in enumerate(
        zip(seen[0].prompt_ids, seen[0].completion_ids, strict=False)
    ):
        assert rollout.completion_mask[i].sum() == len(completion)
        assert not rollout.completion_mask[i, : len(prompt) - 1].any()
    expected_rewards = torch.tensor([0.0, 2.0, 4.0, 6.0] * 2)
    expected_rewards += module.overlong_weight * overlong_penalty(
        rollout.lengths, 4, module.overlong_buffer
    )
    torch.testing.assert_close(rollout.rewards, expected_rewards)
    with torch.no_grad():
        next(module.model.parameters()).add_(0.02)
    module.train_batch({"rollout": rollout})
    grads = [p.grad.clone() for p in module.model.parameters() if p.grad is not None]
    module.zero_grads()
    module.config.microbatch_size = 8
    module.train_batch({"rollout": rollout})
    for expected, p in zip(
        grads, (p for p in module.model.parameters() if p.grad is not None), strict=False
    ):
        torch.testing.assert_close(p.grad, expected, atol=2e-6, rtol=1e-4)
    assert all(p.grad is None for p in module.reference_model.parameters())
    assert all(block.attention.kv_cache_manager is None for block in module.model.blocks.values())


def test_loader_resume_and_fingerprint(tmp_path):
    loader = make_loader(tmp_path, count=5)
    loader.reshuffle(3)
    it = iter(loader)
    next(it)
    restored = make_loader(tmp_path, count=5)
    restored.load_state_dict(loader.state_dict())
    assert list(it) == list(restored)
    changed = make_loader(tmp_path, count=6)
    with pytest.raises(ValueError, match="fingerprint"):
        changed.load_state_dict(loader.state_dict())


class CountCallback(Callback):
    def __init__(self):
        super().__init__()
        self.pre_steps = 0
        self.post_steps = 0
        self.pre_optims = 0

    def pre_step(self, batch):
        self.pre_steps += 1

    def pre_optim_step(self):
        self.pre_optims += 1

    def post_step(self):
        self.post_steps += 1


def test_reuse_callbacks_dry_run_and_resume(tmp_path):
    module = make_module(kl_coef=0.1)
    callback = CountCallback()
    trainer = make_trainer(tmp_path / "first", module, steps=1, callbacks={"count": callback})
    original_reward = module.rewards[0].fn
    reward_mock = MagicMock(side_effect=original_reward)
    module.rewards[0].fn = reward_mock
    rng = torch.get_rng_state().clone()
    trainer._dry_run_batch()
    assert not reward_mock.called
    assert torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None for p in module.model.parameters())
    trainer._fit_epoch()
    assert callback.pre_steps == callback.pre_optims == callback.post_steps == 1
    assert trainer._next_update == 1
    frozen_old = trainer._pending_rollout.old_log_probs.clone()
    # Exercise the actual distributed-checkpoint wrapper in a world-size-one run.
    path = trainer.save_checkpoint()
    trainer.max_duration = Duration.steps(2)
    trainer._fit_epoch()
    expected = copy.deepcopy(module.model.state_dict())
    resumed_module = make_module(kl_coef=0.1)
    resumed = make_trainer(tmp_path / "second", resumed_module, steps=2)
    resumed_module.rewards[0].fn = MagicMock(
        side_effect=AssertionError("must not rescore pending rollout")
    )
    resumed.load_checkpoint(path, load_trainer_state=True, load_optim_state=True)
    torch.testing.assert_close(resumed._pending_rollout.old_log_probs, frozen_old)
    resumed._dry_run_batch()
    resumed._fit_epoch()
    assert resumed.global_step == 2
    assert resumed._pending_rollout is None
    for name, value in resumed_module.model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    output = resumed_module.eval_batch(
        {"input_ids": torch.tensor([[2, 3, 4]])}, labels=torch.tensor([[3, 4, -100]])
    )
    assert output.ce_loss.shape == (1, 3)
    trainer._shutdown()
    resumed._shutdown()


def test_dapo_filtering_and_exhaustion(tmp_path):
    module = make_module("dapo", overlong_weight=0.0)
    trainer = make_trainer(tmp_path, module)
    trainer.data_loader.reshuffle(1)
    prompts = trainer.data_loader.get_mock_batch()
    constant = module.collect_rollouts(prompts)
    constant.rewards.zero_()
    mixed = module.collect_rollouts(prompts)
    module.collect_rollouts = MagicMock(side_effect=[constant, mixed, mixed])
    rollout = trainer._collect_rollout(iter([prompts] * 3))
    assert rollout.num_groups == 2
    assert trainer._rollout_stats["sampling batches"] == 3
    module.collect_rollouts = MagicMock(return_value=constant)
    trainer.max_sampling_batches = 2
    with pytest.raises(RuntimeError, match="sampling exhausted"):
        trainer._collect_rollout(iter([prompts] * 3))
    with pytest.raises(RuntimeError, match="without an eligible"):
        trainer._collect_rollout(iter([prompts]))
    module.collect_rollouts = MagicMock(return_value=mixed)
    assert trainer._collect_rollout(iter([prompts])).num_groups == 1
    trainer._shutdown()


def test_unsupported_configs(tmp_path):
    module = make_module()
    for changes in (
        {"generation": module.config.generation.replace(max_new_tokens=None)},
        {"group_size": 1},
        {"clip_low": 1.0},
    ):
        with pytest.raises(OLMoConfigurationError):
            RLTrainModuleConfig(**{**vars(module.config), **changes})
    with pytest.raises(OLMoConfigurationError, match="step-based"):
        RLTrainerConfig(save_folder=str(tmp_path), max_duration=Duration.epochs(1)).build(
            module, make_loader(tmp_path)
        )


def test_loading_timer_excludes_rollouts_and_resets_for_reused_updates(tmp_path, monkeypatch):
    from lobotomy.cli.callbacks import speed_monitor as speed_module

    clock = [0.0]
    monkeypatch.setattr(speed_module, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    trainer = make_trainer(tmp_path, make_module())
    trainer.record_metric = MagicMock()
    monitor = trainer.callbacks["speed_monitor"]
    batch = {"input_ids": torch.ones((1, 2), dtype=torch.long)}

    def source():
        for duration in (2.0, 3.0):
            clock[0] += duration
            yield batch

    trainer.data_loader._iter_batches = source
    try:
        for loaded in trainer._iter_batches():
            clock[0] += 20.0  # Student generation/teacher scoring after fetching prompts.
            monitor.pre_step(loaded)
            clock[0] += 1.0
            monitor.post_step()
        # A reused rollout never touches the data loader.
        monitor.pre_step(batch)
        clock[0] += 1.0
        monitor.post_step()
        times = [
            call.args[1]
            for call in trainer.record_metric.call_args_list
            if call.args[0] == "throughput/device/data loading (s)"
        ]
        assert times == [2.0, 3.0, 0.0]
    finally:
        trainer._shutdown()


def test_resume_allows_generation_execution_changes_and_legacy_config(tmp_path):
    trainer = make_trainer(tmp_path, make_module())
    state = copy.deepcopy(trainer.state_dict())
    state["rl"]["module_config"].pop("generation_batch_size")
    trainer.rl_module.config.generation_batch_size = 8
    trainer.rl_module.config.microbatch_size = 1
    trainer.rl_module.config.generation.use_cache = True
    try:
        trainer.load_state_dict(state)
        # Changes to sampling/objective parameters still fail rather than silently resuming.
        trainer.rl_module.config.generation.temperature = 0.5
        with pytest.raises(OLMoConfigurationError, match="module_config changed"):
            trainer.load_state_dict(state)
    finally:
        trainer._shutdown()


def test_termination_masks_and_cache_cleanup(tmp_path):
    module = make_module(mask_truncated_completions=True)
    observed = []

    def reward(batch):
        observed.append(batch)
        return [1.0] * len(batch.completions)

    module.rewards = [RewardSpec("inspect", reward)]
    module.config.generation.stop_token_ids = [9]

    def generate(ids, **kwargs):
        rows = [[7, 1, 1, 1], [9, 1, 1, 1], [7, 8, 10, 11], [1, 1, 1, 1]]
        tokens = torch.tensor(rows[: len(ids)])
        stats = torch.zeros(tokens.shape, dtype=torch.float32)
        return tokens, stats, stats.clone()

    module.config.microbatch_size = 4
    module._generator.generate_batch_with_stats = MagicMock(side_effect=generate)
    rollout = module.collect_rollouts({"prompts": [{"input_ids": [2, 3]}]})
    assert observed[0].termination_reasons == ["eos", "stop", "length", "eos"]
    assert observed[0].completion_ids == [[7, 1], [9], [7, 8, 10, 11], [1]]
    assert rollout.completion_mask.sum(dim=-1).tolist() == [2, 1, 0, 1]
    assert not rollout.completion_mask[:, 0].any()
    assert rollout.completion_mask[0, 2]  # EOS is included.
    assert not rollout.completion_mask[0, 3:].any()
    module._generator.generate_batch_with_stats = MagicMock(
        side_effect=RuntimeError("generation failed")
    )
    module._generator.free_inference_cache = MagicMock()
    with pytest.raises(RuntimeError, match="generation failed"):
        module.collect_rollouts({"prompts": [{"input_ids": [2]}]})
    assert module._generator.free_inference_cache.call_count == 2


def test_sampling_probabilities_preserved_weights_and_preset_overrides(tmp_path):
    module = make_module()
    policy_before = copy.deepcopy(module.model.state_dict())
    rebuilt = module.config.build(
        module.model, device=torch.device("cpu"), tokenizer=ToyTokenizer(), rewards=module.rewards
    )
    for name, value in rebuilt.model.state_dict().items():
        torch.testing.assert_close(value, policy_before[name], rtol=0, atol=0)
    assert module.config.replace(algorithm="gspo").clipping == (3e-4, 4e-4)
    assert module.config.replace(algorithm="dapo").overlong[1] == 1.0
    rollout = module.collect_rollouts({"prompts": [{"input_ids": [2, 3]}, {"input_ids": [4]}]})
    with torch.no_grad():
        logits = module.model(rollout.input_ids)
        expected = (logits[:, :-1].float() / module.config.generation.temperature).log_softmax(-1)
        expected = expected.gather(-1, rollout.input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    # Generation reports the sampling distribution, so the policy's own scores must match
    # it wherever the objective reads them.
    assert rollout.completion_mask.any()
    torch.testing.assert_close(
        rollout.old_log_probs[rollout.completion_mask],
        expected[rollout.completion_mask],
        atol=1e-6,
        rtol=1e-5,
    )
    selected = rollout.select_groups([1])
    combined = type(rollout).concatenate([selected, rollout.select_groups([0])])
    assert combined.num_groups == 2
    torch.testing.assert_close(combined.rewards[:4], selected.rewards)


def test_scheduler_counts_and_full_fit(tmp_path):
    module = make_module()
    callback = CountCallback()
    trainer = make_trainer(tmp_path, module, steps=4, callbacks={"count": callback})
    scheduler = MagicMock()
    scheduled_steps = []

    def set_lr(group, trainer):
        scheduled_steps.append(trainer.global_step)
        return group["lr"]

    scheduler.set_lr.side_effect = set_lr
    module.config.scheduler = scheduler
    trainer.fit()
    assert scheduled_steps == [1, 2, 3, 4]
    assert callback.pre_steps == callback.pre_optims == callback.post_steps == 4
    assert trainer.rollouts_seen == 2
    assert trainer.prompts_seen == 4
    assert trainer.optimized_tokens == trainer.generated_tokens * 2


def test_reject_distributed_and_parallel_models(monkeypatch):
    from lobotomy.experiments.rl import train_module

    module = make_module()
    monkeypatch.setattr(train_module, "get_world_size", lambda: 2)
    with pytest.raises(OLMoConfigurationError, match="world size 1"):
        module.config.build(module.model, tokenizer=ToyTokenizer(), rewards=module.rewards)


def test_warm_start_reference_and_resume_config_validation(tmp_path):
    module = make_module(kl_coef=0.1)
    trainer = make_trainer(tmp_path, module)
    state = copy.deepcopy(module.state_dict(optim=False))
    state.pop("reference_model")
    with torch.no_grad():
        next(module.model.parameters()).add_(1)
    module.load_state_dict(state)
    for policy, reference in zip(
        module.model.parameters(), module.reference_model.parameters(), strict=False
    ):
        torch.testing.assert_close(policy, reference)
    saved = trainer.state_dict()
    with pytest.raises(OLMoConfigurationError, match="saved reference policy"):
        trainer.load_state_dict(saved)
    module.load_state_dict(module.state_dict())
    trainer.updates_per_rollout = 3
    with pytest.raises(OLMoConfigurationError, match="updates_per_rollout changed"):
        trainer.load_state_dict(saved)
    trainer._shutdown()


def test_materialized_policy_with_inference_rope_cache_can_train():
    from lobotomy.modeling.nn.rope import RotaryEmbeddingBase

    module = make_module()
    for part in module.model.modules():
        if isinstance(part, RotaryEmbeddingBase):
            part._cache.clear()
    with torch.inference_mode():
        module.model.get_rope_buffers(16, torch.device("cpu"))
    rebuilt = module.config.build(
        module.model, device=torch.device("cpu"), tokenizer=ToyTokenizer(), rewards=module.rewards
    )
    rebuilt._trainer = MagicMock()
    rollout = rebuilt.collect_rollouts({"prompts": [{"input_ids": [2, 3]}]})
    rebuilt.train_batch({"rollout": rollout})
    assert any(p.grad is not None for p in rebuilt.model.parameters())
