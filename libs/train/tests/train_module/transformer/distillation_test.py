import pytest
import torch
from torch import nn

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.train.train_module.transformer.distillation import (
    DistillationConfig,
    DistillationDirection,
    DistillationHeadLoss,
    DistillationLoss,
    distillation_ce,
    distillation_kl,
)


def _reference_kl(student, teacher, loss, direction, top_k, temperature):
    student = (student / temperature).log_softmax(-1)
    teacher = (teacher / temperature).log_softmax(-1)
    if loss == DistillationLoss.topk_kl:
        values, indices = (teacher).topk(min(top_k, teacher.shape[-1]), dim=-1)
        teacher = values.log_softmax(-1)
        student = student.gather(-1, indices).log_softmax(-1)
    teacher_probs = teacher.exp()
    student_probs = student.exp()
    if direction == DistillationDirection.forward:
        return (teacher_probs * (teacher - student)).sum(-1)
    return (student_probs * (student - teacher)).sum(-1)


@pytest.mark.parametrize("loss", list(DistillationLoss))
@pytest.mark.parametrize("direction", list(DistillationDirection))
def test_distillation_kl_matches_reference(loss, direction):
    torch.manual_seed(0)
    student = torch.randn(4, 10, requires_grad=True)
    teacher = torch.randn(4, 10)
    actual = distillation_kl(
        student,
        teacher,
        loss=loss,
        direction=direction,
        top_k=4,
        temperature=1.5,
    )
    expected = _reference_kl(student.detach(), teacher, loss, direction, 4, 1.5)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    actual.sum().backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None


def test_distillation_ce_ignores_masked_positions():
    logits = torch.randn(2, 3, 7)
    labels = torch.tensor([[1, 2, -100], [3, -100, -100]])
    ce = distillation_ce(logits, labels)
    raw_ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 7), labels.reshape(-1), ignore_index=-100, reduction="none"
    )
    torch.testing.assert_close(ce.reshape(-1), raw_ce)
    assert (ce[labels == -100] == 0).all()


def test_distillation_head_loss_chunking_and_gradients():
    torch.manual_seed(1)
    student_head = nn.Linear(6, 11)
    teacher_head = nn.Linear(6, 11)
    teacher_head.requires_grad_(False)
    student_hidden = torch.randn(1, 5, 6, requires_grad=True)
    teacher_hidden = torch.randn(1, 5, 6)
    labels = torch.tensor([[1, 2, -100, 3, 4]])
    config = DistillationConfig(
        loss=DistillationLoss.topk_kl,
        direction=DistillationDirection.forward,
        top_k=4,
        temperature=1.2,
        ce_coef=0.5,
    )

    def make_loss(chunk_tokens):
        loss = DistillationHeadLoss(
            student_lm_head=student_head,
            teacher_lm_head=teacher_head,
            teacher_hidden=teacher_hidden,
            labels=labels,
            config=config,
            ignore_index=-100,
            denominator=5,
            z_loss_multiplier=1e-5,
            vocab_size=11,
        )
        loss._chunk_tokens = chunk_tokens
        return loss

    chunked = make_loss(2)
    output = chunked(student_hidden)
    full = make_loss(100)
    reference = full(student_hidden)
    torch.testing.assert_close(output.loss, reference.loss, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(output.ce_loss, reference.ce_loss, atol=1e-6, rtol=1e-5)
    assert output.z_loss is not None
    assert reference.z_loss is not None
    torch.testing.assert_close(output.z_loss, reference.z_loss, atol=1e-6, rtol=1e-5)
    assert chunked.kl_loss is not None
    torch.testing.assert_close(chunked.kl_loss, full.kl_loss, atol=1e-6, rtol=1e-5)

    output.loss.backward()
    assert student_hidden.grad is not None
    assert torch.isfinite(student_hidden.grad).all()
    assert student_head.weight.grad is not None
    assert teacher_head.weight.grad is None
    assert not any(p.grad is not None for p in teacher_head.parameters())


def test_distillation_head_loss_all_ignored_returns_zero_with_grad():
    student_head = nn.Linear(4, 7)
    teacher_head = nn.Linear(4, 7)
    hidden = torch.randn(1, 3, 4, requires_grad=True)
    loss = DistillationHeadLoss(
        student_lm_head=student_head,
        teacher_lm_head=teacher_head,
        teacher_hidden=torch.randn(1, 3, 4),
        labels=torch.full((1, 3), -100),
        config=DistillationConfig(),
        ignore_index=-100,
        denominator=1,
        z_loss_multiplier=None,
        vocab_size=7,
    )
    output = loss(hidden)
    assert output.loss.item() == 0
    assert output.loss.requires_grad
    output.loss.backward()
    assert hidden.grad is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 0},
        {"temperature": 0.0},
        {"temperature": float("nan")},
        {"kl_coef": 0.0},
        {"ce_coef": -1.0},
    ],
)
def test_distillation_config_validation(kwargs):
    with pytest.raises(OLMoConfigurationError):
        DistillationConfig(**kwargs)
