import copy
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
import torch

from lobotomy.cli import Duration
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.experiments.rl import (
    OPDLoss,
    OPDTrainModuleConfig,
    RLAlgorithm,
    RLPromptDataLoader,
    RLTrainerConfig,
    RolloutBatch,
)
from lobotomy.experiments.rl.loss import policy_loss
from lobotomy.modeling.generate import GenerationConfig
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.testing import GPU_MARKS
from lobotomy.modeling.testing.flex import flex_math_backend  # noqa: F401
from lobotomy.train.optim import AdamWConfig, MuonConfig


class Tokenizer:
    def decode(self, token_ids, *, skip_special_tokens=True):
        return str(token_ids)


def make_config(**kwargs):
    kwargs.setdefault("loss", OPDLoss.sampled_reverse_kl)
    return OPDTrainModuleConfig(
        optim=AdamWConfig(lr=0.01),
        generation=GenerationConfig(
            pad_token_id=0, eos_token_id=1, max_new_tokens=3, temperature=0.8, use_cache=False
        ),
        max_sequence_length=8,
        **kwargs,
    )


def make_model(layers=1, vocab_size=16):
    model = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=vocab_size,
        n_layers=layers,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        init_seed=layers + 42,
    ).build(init_device="meta")
    model.init_weights(device=torch.device("cpu"), max_seq_len=8)
    return model


def make_module(**kwargs):
    return make_config(**kwargs).build(
        make_model(),
        device=torch.device("cpu"),
        tokenizer=Tokenizer(),
        teacher_model=make_model(layers=2),
    )


def make_trainer(tmp_path, module, steps=2):
    loader = RLPromptDataLoader(
        [{"input_ids": [2, 3]}, {"input_ids": [4]}],
        work_dir=tmp_path,
        global_batch_size=1,
        shuffle=False,
    )
    return RLTrainerConfig(
        save_folder=str(tmp_path),
        device="cpu",
        rollout_prompt_batch_size=2,
        updates_per_rollout=2,
        max_duration=Duration.steps(steps),
        no_evals=True,
        no_checkpoints=True,
    ).build(module, loader)


def test_opd_unclipped_loss_and_masking():
    logp = torch.tensor([[0.0, 0.0, float("nan")]], requires_grad=True)
    old = -torch.tensor([[2.0, 0.5, float("nan")]]).log().requires_grad_()
    advantage = torch.tensor([[3.0, -2.0, float("nan")]], requires_grad=True)
    loss, metrics = policy_loss(
        logp,
        old,
        advantage,
        torch.tensor([[True, True, False]]),
        algorithm=RLAlgorithm.opd,
        clip_low=0.2,
        clip_high=0.2,
    )
    assert loss.item() == pytest.approx(-2.5)
    loss.backward()
    torch.testing.assert_close(logp.grad, torch.tensor([[-3.0, 0.5, 0.0]]))
    assert advantage.grad is None
    assert metrics["clipped count"] == 0


def test_expected_opd_gradient_matches_reverse_kl():
    logits = torch.tensor([0.2, -0.4], requires_grad=True)
    teacher = torch.tensor([0.8, 0.2])
    logp = logits.log_softmax(-1)
    p = logp.detach().exp()
    token_advantages = (p * (teacher.log() - logp.detach())).reshape(2, 1)
    loss, _ = policy_loss(
        logp.reshape(2, 1),
        logp.detach().reshape(2, 1),
        token_advantages,
        torch.ones((2, 1), dtype=torch.bool),
        algorithm=RLAlgorithm.opd,
        clip_low=0.2,
        clip_high=0.2,
        denominator=torch.tensor(1),
    )
    actual = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    reverse_kl = (logp.exp() * (logp - teacher.log())).sum()
    expected = torch.autograd.grad(reverse_kl, logits)[0]
    torch.testing.assert_close(actual, expected)


def test_log_probs_preserve_small_probabilities_with_large_logit_offsets():
    module = make_module()
    ids = torch.tensor([[2, 0, 0]])
    logits = torch.tensor([[[10000.0, 9988.0, 9987.0]] * 3], requires_grad=True)
    module.model.forward = MagicMock(return_value=logits)
    actual = module._log_probs(module.model, ids, temperature=1.0)
    # A shared logit offset cannot change probabilities or their gradients.
    expected = (logits[:, :-1] - 10000.0).log_softmax(-1)[:, :, 0]
    assert (actual < 0).all()
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-6)
    actual_grad = torch.autograd.grad(actual.sum(), logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected.sum(), logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-10, rtol=1e-6)


def test_local_teacher_feedback_and_microbatch_equivalence():
    module = make_module(distillation_coef=0.7)
    module._trainer = MagicMock()
    teacher_before = copy.deepcopy(module.teacher_model.state_dict())
    rollout = module.collect_rollouts({"prompts": [{"input_ids": [2, 3]}, {"input_ids": [4]}]})
    assert rollout.group_size == 1
    mask = rollout.completion_mask
    with torch.no_grad():
        logits = module.teacher_model(rollout.input_ids)
        teacher_logp = (
            logits[:, :-1]
            .float()
            .log_softmax(-1)
            .gather(-1, rollout.input_ids[:, 1:].unsqueeze(-1))
            .squeeze(-1)
        )
    torch.testing.assert_close(
        rollout.teacher_log_probs[mask], teacher_logp[mask], atol=1e-6, rtol=1e-5
    )
    expected = torch.where(mask, 0.7 * (teacher_logp - rollout.old_log_probs), 0.0)
    torch.testing.assert_close(rollout.token_advantages, expected)
    assert not rollout.token_advantages.requires_grad
    assert rollout.token_advantages[~mask].count_nonzero() == 0
    # Feedback must survive group_size=1; group centering would erase the signal.
    assert rollout.token_advantages[mask].abs().sum() > 0
    old = rollout.old_log_probs.clone()
    module.config.microbatch_size = 1
    module.train_batch({"rollout": rollout})
    grads = [p.grad.clone() for p in module.model.parameters() if p.grad is not None]
    module.zero_grads()
    module.config.microbatch_size = 8
    module.train_batch({"rollout": rollout})
    for g, param in zip(
        grads, (p for p in module.model.parameters() if p.grad is not None), strict=False
    ):
        torch.testing.assert_close(param.grad, g, atol=1e-6, rtol=1e-4)
    module.optim_step()
    torch.testing.assert_close(old, rollout.old_log_probs)
    assert all(not p.requires_grad and p.grad is None for p in module.teacher_model.parameters())
    for name, tensor in module.teacher_model.state_dict().items():
        torch.testing.assert_close(tensor, teacher_before[name], atol=0, rtol=0)
    assert any(
        c.args[0] == "sampled reverse KL" for c in module._trainer.record_metric.call_args_list
    )


@pytest.mark.parametrize("loss_name", [OPDLoss.forward_kl, OPDLoss.reverse_kl])
def test_dense_kl_matches_full_vocabulary_gradients(loss_name):
    module = make_module(loss=loss_name, distillation_coef=0.7)
    module._trainer = MagicMock()
    rollout = module.collect_rollouts({"prompts": [{"input_ids": [2, 3]}, {"input_ids": [4]}]})
    mask = rollout.completion_mask
    # Unequal completion counts exercise normalization across microbatches.
    mask[0, -1] = False
    with torch.no_grad():
        teacher = module.teacher_model(rollout.input_ids, compute_mtp=False)[:, :-1]
        teacher = teacher[mask].float().log_softmax(-1)
    student = module.model(rollout.input_ids, compute_mtp=False)[:, :-1][mask]
    student = (student.float() / module.config.generation.temperature).log_softmax(-1)
    import torch.nn.functional as F

    reference = (
        F.kl_div(student, teacher, log_target=True, reduction="sum")
        if loss_name == OPDLoss.forward_kl
        else F.kl_div(teacher, student, log_target=True, reduction="sum")
    ) / mask.sum()
    (0.7 * reference).backward()
    expected = {n: p.grad.clone() for n, p in module.model.named_parameters() if p.grad is not None}
    module.zero_grads()
    # Dense training must not depend on cached selected-token feedback or old scores.
    rollout.old_log_probs.fill_(100.0)
    rollout.token_advantages = None
    rollout.teacher_log_probs = None
    module.config.microbatch_size = 1
    module.train_batch({"rollout": rollout})
    for n, p in module.model.named_parameters():
        if n in expected:
            torch.testing.assert_close(p.grad, expected[n], atol=2e-6, rtol=1e-4)
    torch.testing.assert_close(module._dense_kl, reference.detach(), atol=1e-6, rtol=1e-5)
    assert all(p.grad is None and not p.requires_grad for p in module.teacher_model.parameters())


def test_bfloat16_compute_keeps_fp32_updates_and_resume_state():
    config = make_config(loss=OPDLoss.forward_kl)
    config.generation.use_cache = True
    config.generation_batch_size = 2
    config.optim = MuonConfig(lr=0.001, aux_lr=0.0001, adam_weight_decay_mode="none")

    def build():
        return config.build(
            make_model().bfloat16(),
            tokenizer=Tokenizer(),
            teacher_model=make_model(layers=2).bfloat16(),
            device=torch.device("cpu"),
        )

    module = build()
    module._trainer = MagicMock()
    assert module.config.autocast_precision.as_pt() == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in module.model.parameters())
    assert all(p.dtype == torch.bfloat16 for p in module.teacher_model.parameters())
    rollout = module.collect_rollouts({"prompts": [{"input_ids": [2, 3]}, {"input_ids": [4]}]})
    module.train_batch({"rollout": rollout})
    assert all(p.grad is None or p.grad.dtype == torch.float32 for p in module.model.parameters())
    module.optim_step()
    module.zero_grads()
    # BF16 direct updates leave this value at 1.0 forever at this learning rate.
    parameter = next(p for p in module.model.parameters() if p.ndim == 1)
    module.optim.state[parameter].clear()
    with torch.no_grad():
        parameter.fill_(1.0)
    for _ in range(20):
        parameter.grad = torch.full_like(parameter, 0.001)
        module.optim_step()
    torch.testing.assert_close(parameter, torch.full_like(parameter, 0.998), atol=2e-6, rtol=0)
    state = module.state_dict()
    restored = build()
    restored.load_state_dict(state)
    torch.testing.assert_close(
        restored.model.state_dict(), module.model.state_dict(), atol=0, rtol=0
    )
    assert all(
        v.dtype == torch.float32
        for state in restored.optim.state.values()
        for v in state.values()
        if isinstance(v, torch.Tensor) and v.is_floating_point()
    )


def test_rollout_padding_and_selection_preserve_token_targets():
    module = make_module()
    short = module.collect_rollouts({"prompts": [{"input_ids": [2]}]})
    long = module.collect_rollouts({"prompts": [{"input_ids": [2, 3, 4]}]})
    joined = RolloutBatch.concatenate([short, long])
    assert joined.token_advantages is not None
    assert joined.teacher_log_probs is not None
    assert joined.token_advantages.shape == joined.completion_mask.shape
    assert joined.teacher_log_probs.shape == joined.old_log_probs.shape
    selected = joined.select_groups([0])
    assert selected.token_advantages is not None
    assert short.token_advantages is not None
    width = short.token_advantages.shape[1]
    torch.testing.assert_close(selected.token_advantages[:, :width], short.token_advantages)
    assert selected.token_advantages[:, width:].count_nonzero() == 0
    torch.testing.assert_close(joined.select_groups([1]).teacher_log_probs, long.teacher_log_probs)


def test_teacher_checkpoint_and_pending_update_resume(tmp_path):
    module = make_module()
    trainer = make_trainer(tmp_path / "original", module, steps=1)
    teacher_scores = MagicMock(wraps=module.score)
    module.score = teacher_scores
    trainer._dry_run_batch()
    assert all(c.args[0] is module.model for c in teacher_scores.call_args_list)
    teacher_scores.reset_mock()
    trainer._fit_epoch()
    assert trainer._next_update == 1
    token_targets = trainer._pending_rollout.token_advantages.clone()
    path = trainer.save_checkpoint()
    trainer.max_duration = Duration.steps(2)
    trainer._fit_epoch()
    assert sum(call.args[0] is module.teacher_model for call in teacher_scores.call_args_list) == 2
    expected = copy.deepcopy(module.model.state_dict())
    expected_teacher = copy.deepcopy(module.teacher_model.state_dict())
    resumed_module = make_module()
    with torch.no_grad():
        for p in resumed_module.teacher_model.parameters():
            p.add_(1.0)
    resumed = make_trainer(tmp_path / "resumed", resumed_module)
    resumed.load_checkpoint(path, load_trainer_state=True, load_optim_state=True)
    for name, tensor in resumed_module.teacher_model.state_dict().items():
        torch.testing.assert_close(tensor, expected_teacher[name], atol=0, rtol=0)
    torch.testing.assert_close(resumed._pending_rollout.token_advantages, token_targets)
    resumed_module.collect_rollouts = MagicMock(
        side_effect=AssertionError("pending rollout must not be regenerated")
    )
    resumed._dry_run_batch()
    resumed._fit_epoch()
    for name, tensor in resumed_module.model.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], atol=0, rtol=0)
    trainer._shutdown()
    resumed._shutdown()


def test_opd_validation_and_student_only_warm_start(tmp_path):
    config = make_config()
    student = make_model()
    with pytest.raises(OLMoConfigurationError, match="teacher_model"):
        config.build(student, tokenizer=Tokenizer())
    with pytest.raises(OLMoConfigurationError, match="share parameters"):
        config.build(student, tokenizer=Tokenizer(), teacher_model=student)
    alias = make_model()
    alias.embeddings.weight = torch.nn.Parameter(student.embeddings.weight.detach())
    with pytest.raises(OLMoConfigurationError, match="share parameters"):
        config.build(student, tokenizer=Tokenizer(), teacher_model=alias)
    with pytest.raises(OLMoConfigurationError, match="matching vocabularies"):
        config.build(student, tokenizer=Tokenizer(), teacher_model=make_model(vocab_size=32))
    for override in (
        {"kl_coef": 0.1},
        {"clip_low": 0.2},
        {"overlong_weight": 1.0},
        {"distillation_coef": float("nan")},
    ):
        with pytest.raises(OLMoConfigurationError):
            config.replace(**override)
    teacher = make_model(layers=2)
    for param in teacher.parameters():
        param.grad = torch.ones_like(param)
    module = config.build(
        student, device=torch.device("cpu"), tokenizer=Tokenizer(), teacher_model=teacher
    )
    assert all(param.grad is None for param in teacher.parameters())
    trainer = make_trainer(tmp_path, module)
    teacher_before = copy.deepcopy(module.teacher_model.state_dict())
    state = module.state_dict(optim=False)
    state.pop("teacher_model")
    module.load_state_dict(state)
    for name, value in module.teacher_model.state_dict().items():
        torch.testing.assert_close(value, teacher_before[name])
    with pytest.raises(OLMoConfigurationError, match="saved teacher"):
        trainer.load_state_dict(trainer.state_dict())
    trainer._shutdown()


@pytest.mark.parametrize("loss_name", [OPDLoss.forward_kl, OPDLoss.sampled_reverse_kl])
def test_anchor_terms_match_reference_gradients(loss_name):
    module = make_module(
        loss=loss_name, distillation_coef=0.7, anchor_ce_coef=0.5, anchor_kl_coef=0.25
    )
    module._trainer = MagicMock()
    rollout = module.collect_rollouts(
        {"prompts": [{"input_ids": [2, 3, 5, 6]}, {"input_ids": [4, 7]}]}
    )
    with torch.no_grad():
        teacher = (
            module.teacher_model(rollout.input_ids, compute_mtp=False)[:, :-1]
            .float()
            .log_softmax(-1)
        )
    student = module.model(rollout.input_ids, compute_mtp=False)[:, :-1]
    student_logp = (student.float() / module.config.generation.temperature).log_softmax(-1)
    gathered = student_logp.gather(-1, rollout.input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    # Position k predicts input_ids[:, k + 1]; anchors cover prompt targets only.
    positions = torch.arange(rollout.input_ids.shape[1] - 1)
    prompt_lengths = rollout.prompt_lengths
    assert prompt_lengths is not None
    anchor_mask = positions.unsqueeze(0) + 1 < prompt_lengths.unsqueeze(1)
    n_anchor = anchor_mask.sum()
    assert int(n_anchor) > 0
    ce = -gathered[anchor_mask].sum() / n_anchor
    per_token_kl = (teacher.exp() * (teacher - student_logp)).sum(-1)
    anchor_kl = per_token_kl[anchor_mask].sum() / n_anchor
    if loss_name == OPDLoss.forward_kl:
        completion = rollout.completion_mask
        opd_term = 0.7 * per_token_kl[completion].sum() / completion.sum()
    else:
        assert rollout.token_advantages is not None
        policy, _ = policy_loss(
            gathered,
            rollout.old_log_probs,
            rollout.token_advantages,
            rollout.completion_mask,
            algorithm=RLAlgorithm.opd,
            clip_low=0.2,
            clip_high=0.2,
            denominator=rollout.completion_mask.sum(),
        )
        opd_term = policy
    (opd_term + 0.5 * ce + 0.25 * anchor_kl).backward()
    expected = {n: p.grad.clone() for n, p in module.model.named_parameters() if p.grad is not None}
    module.zero_grads()
    # Microbatched updates must normalize anchors by rollout-wide token counts.
    module.config.microbatch_size = 1
    module.train_batch({"rollout": rollout})
    for n, p in module.model.named_parameters():
        if n in expected:
            torch.testing.assert_close(p.grad, expected[n], atol=2e-6, rtol=1e-4)
    recorded = [c.args[0] for c in module._trainer.record_metric.call_args_list]
    assert "anchor CE" in recorded
    assert "anchor KL" in recorded


def test_student_entropy_logging():
    module = make_module()
    module._trainer = MagicMock()
    rollout = module.collect_rollouts({"prompts": [{"input_ids": [2, 3]}, {"input_ids": [4]}]})
    # Generation reports the entropy of the distribution it sampled from, so the
    # diagnostic comes from the rollout rather than a second scoring pass.
    assert module._student_entropy is not None
    assert float(module._student_entropy) >= -1e-6
    module.train_batch({"rollout": rollout})
    values = [
        c for c in module._trainer.record_metric.call_args_list if c.args[0] == "student entropy"
    ]
    assert values, "rollout-time student entropy must be recorded"
    assert float(values[0].args[1]) >= -1e-6


def test_anchor_validation_and_missing_prompt_lengths():
    for override in ({"anchor_ce_coef": -0.1}, {"anchor_kl_coef": float("nan")}):
        with pytest.raises(OLMoConfigurationError):
            make_config().replace(**override)
    module = make_module(anchor_ce_coef=1.0)
    module._trainer = MagicMock()
    rollout = module.collect_rollouts({"prompts": [{"input_ids": [2, 3]}, {"input_ids": [4]}]})
    with pytest.raises(ValueError, match="prompt_lengths"):
        module.train_batch({"rollout": replace(rollout, prompt_lengths=None)})
    module.train_batch({"rollout": rollout})


@pytest.mark.parametrize("backend_name", ["torch", "flex"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=GPU_MARKS)],
)
@pytest.mark.parametrize(
    "optim_factory", [lambda: AdamWConfig(lr=0.005), lambda: MuonConfig(lr=0.005, aux_lr=0.0005)]
)
def test_updates_align_with_descent(request, backend_name, device, optim_factory):
    """Every optimizer update must descend: ``delta`` must align with ``-grad``.

    Catches broken backward paths (e.g. CUDA-only attention kernels) and
    optimizer sign/step bugs that CPU-only tests cannot exercise. A few
    updates on a fixed corpus probe must not increase its cross-entropy.
    """
    from lobotomy.modeling.generate import GenerationConfig
    from lobotomy.modeling.nn.attention import AttentionBackendName, SlidingWindowAttentionConfig
    from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
    from lobotomy.modeling.nn.transformer import TransformerConfig

    if device == "cpu" and backend_name == "flex":
        request.getfixturevalue("flex_math_backend")
    torch.manual_seed(0)
    config = TransformerConfig.llama_like(
        d_model=32,
        vocab_size=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8 if device == "cpu" else 32,
        feed_forward=FeedForwardConfig(hidden_size=64, bias=False),
        attn_backend=AttentionBackendName(backend_name),
        sliding_window=SlidingWindowAttentionConfig(
            pattern=[4, -1], force_full_attention_on_first_layer=False
        ),
        init_seed=42,
    )
    assert not isinstance(config.block, dict)
    config.block.sequence_mixer.use_attention_sink = True
    dev = torch.device(device)
    student = config.build(init_device="meta")
    teacher = config.replace(init_seed=43).build(init_device="meta")
    teacher.init_weights(device=dev, max_seq_len=12)
    module = OPDTrainModuleConfig(
        optim=optim_factory(),
        max_sequence_length=12,
        microbatch_size=2,
        generation=GenerationConfig(
            pad_token_id=0, eos_token_id=1, max_new_tokens=3, temperature=1.0
        ),
    ).build(student, device=dev, tokenizer=Tokenizer(), teacher_model=teacher)
    module._trainer = MagicMock()
    probe = torch.randint(2, 32, (2, 8), device=dev)

    def probe_ce() -> float:
        with torch.no_grad(), module._autocast():
            logits = module.model(probe, compute_mtp=False)[:, :-1].float()
        return float(
            torch.nn.functional.cross_entropy(logits.reshape(-1, 32), probe[:, 1:].reshape(-1))
        )

    ce_before = probe_ce()
    aligned_dot = torch.zeros((), device=dev)
    for _ in range(5):
        rollout = module.collect_rollouts(
            {"prompts": [{"input_ids": [2, 3, 4, 5]}, {"input_ids": [6, 7]}]}
        )
        module.train_batch({"rollout": rollout})
        before = {
            n: p.detach().clone() for n, p in module.model.named_parameters() if p.grad is not None
        }
        grads = {
            n: p.grad.detach().clone()
            for n, p in module.model.named_parameters()
            if p.grad is not None
        }
        module.optim_step()
        for n, p in module.model.named_parameters():
            if n in grads:
                # Positive projection of the applied update onto -grad == descent.
                aligned_dot += ((p.detach() - before[n]) * -grads[n]).sum()
        module.zero_grads()
    assert float(aligned_dot) > 0, "optimizer updates anti-align with the gradient (ascent!)"
    ce_after = probe_ce()
    assert ce_after <= ce_before + 0.05, f"updates degrade the model: {ce_before=} {ce_after=}"
