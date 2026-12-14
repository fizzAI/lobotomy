import json
from unittest.mock import Mock

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.pretrain.cli import get_parser
from lobotomy.pretrain.config import build_config
from lobotomy.pretrain.distill import load_teacher_model
from lobotomy.train.train_module import (
    DistillationConfig,
    DistillationDirection,
    DistillationLoss,
)


def options(*extra):
    defaults = {
        "--trainer.save_folder": "/tmp/fizz-distill-test",
        "--trainer.work_dir": "/tmp/fizz-distill-work",
        "--recipe.eval.ppl": "false",
        "--trainer.callbacks.wandb.enabled": "false",
        "--model.d_model": "16",
        "--model.n_layers": "2",
        "--model.block.sequence_mixer.n_heads": "2",
        "--model.block.sequence_mixer.n_kv_heads": "1",
        "--model.block.sequence_mixer.head_dim": "8",
        "--model.block.feed_forward.hidden_size": "32",
        "--model.vocab_size": "32",
        "--dataset.tokenizer.vocab_size": "32",
        "--dataset.tokenizer.eos_token_id": "1",
        "--dataset.tokenizer.pad_token_id": "0",
        "--dataset.tokenizer.identifier": "test",
        "--dataset.sequence_length": "8",
        "--train_module.rank_microbatch_size": "8",
        "--model.block.sequence_mixer.backend": "torch",
        "--recipe.precision": "fp32",
        "--train_module.compile_model": "false",
        "--recipe.parallelism": "single",
    }
    defaults.update(dict(arg.split("=", 1) for arg in extra))
    return get_parser().parse_args(["--dry-run", *(f"{k}={v}" for k, v in defaults.items())])


def tiny_config(*extra):
    return build_config(
        options(
            "--recipe.distill.teacher=/tmp/teacher",
            *extra,
        )
    )


def teacher_config_for(config):
    return TransformerConfig.from_dict(config.model.as_config_dict()).replace(
        n_layers=3, init_seed=7
    )


def save_teacher(step, teacher, teacher_config, tokenizer_config):
    step.mkdir(parents=True, exist_ok=True)
    save_model_and_optim_state(step / "model_and_optim", teacher)
    (step / "config.json").write_text(
        json.dumps(
            {
                "model": teacher_config.as_config_dict(),
                "dataset": {"tokenizer": tokenizer_config.as_config_dict()},
            }
        )
    )


def test_distill_config_and_validation():
    config = tiny_config(
        "--recipe.distill.loss=topk_kl",
        "--recipe.distill.top_k=8",
        "--recipe.distill.direction=reverse",
        "--recipe.distill.temperature=1.5",
        "--recipe.distill.kl_coef=0.7",
        "--recipe.distill.ce_coef=0.25",
    )
    assert config.train_module.distillation == DistillationConfig(
        loss=DistillationLoss.topk_kl,
        direction=DistillationDirection.reverse,
        top_k=8,
        temperature=1.5,
        kl_coef=0.7,
        ce_coef=0.25,
    )
    with pytest.raises(ValueError, match="teacher"):
        build_config(options("--recipe.distill.loss=topk_kl"))
    with pytest.raises(ValueError, match="patch"):
        tiny_config("--recipe.patch.size=2", "--recipe.patch.frac=0.5")
    with pytest.raises(ValueError, match="multi-token"):
        tiny_config("--model.mtp.num_layers=1", "--model.mtp.loss_weight=0.1")
    with pytest.raises(ValueError, match="looped"):
        tiny_config("--recipe.loop.loop_counts=[2]", "--recipe.loop.num_loop_blocks=2")
    with pytest.raises(ValueError, match="top_k"):
        tiny_config("--recipe.distill.loss=topk_kl", "--recipe.distill.top_k=64")


def test_teacher_checkpoint_loading(tmp_path):
    config = tiny_config()
    config.recipe.distill.teacher = str(tmp_path / "placeholder")
    teacher_cfg = teacher_config_for(config)
    teacher = teacher_cfg.build(init_device="cpu")
    before = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    step = tmp_path / "step10"
    save_teacher(step, teacher, teacher_cfg, config.dataset.tokenizer)

    config.recipe.distill.teacher = str(step)
    loaded = load_teacher_model(config, torch.device("cpu"))
    for key, value in before.items():
        torch.testing.assert_close(loaded.state_dict()[key], value, atol=0, rtol=0)
    assert not loaded.training
    assert not any(p.requires_grad for p in loaded.parameters())

    (step / ".metadata.json").write_text("{}")
    (step / "train").mkdir()
    (step / "train" / "rank0.pt").write_text("")
    config.recipe.distill.teacher = str(tmp_path)
    assert load_teacher_model(config, torch.device("cpu")) is not None

    bad_tokenizer = config.dataset.tokenizer.as_config_dict()
    bad_tokenizer["identifier"] = "other"
    (step / "config.json").write_text(
        json.dumps(
            {
                "model": teacher_cfg.as_config_dict(),
                "dataset": {"tokenizer": bad_tokenizer},
            }
        )
    )
    with pytest.raises(OLMoConfigurationError, match="tokenizer"):
        load_teacher_model(config, torch.device("cpu"))

    wrong_vocab = teacher_cfg.replace(vocab_size=64)
    (step / "config.json").write_text(
        json.dumps(
            {
                "model": wrong_vocab.as_config_dict(),
                "dataset": {"tokenizer": config.dataset.tokenizer.as_config_dict()},
            }
        )
    )
    with pytest.raises(OLMoConfigurationError, match="vocab"):
        load_teacher_model(config, torch.device("cpu"))


@pytest.mark.parametrize(
    "loss",
    [DistillationLoss.full_kl, DistillationLoss.topk_kl],
)
@pytest.mark.parametrize("direction", list(DistillationDirection))
def test_distillation_train_batch(loss, direction):
    config = tiny_config(
        f"--recipe.distill.loss={loss}",
        f"--recipe.distill.direction={direction}",
        "--recipe.distill.top_k=4",
        "--recipe.distill.ce_coef=0.5",
    )
    teacher_cfg = teacher_config_for(config)
    teacher = teacher_cfg.build(init_device="cpu")
    with torch.no_grad():
        for param in teacher.parameters():
            param.add_(0.01)
    teacher_before = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    student = config.model.build(init_device="meta")
    module = config.train_module.build(student, device=torch.device("cpu"), teacher_model=teacher)
    trainer = Mock(max_steps=10, global_step=1)
    module._trainer = trainer

    module.zero_grads()
    module.train_batch({"input_ids": torch.randint(0, 32, (2, 8))})
    metrics = {c.args[0]: c.args[1] for c in trainer.record_metric.call_args_list}
    assert "distillation KL" in metrics
    assert torch.isfinite(metrics["distillation KL"])
    assert "Z loss" in metrics
    student_grads = [p.grad for p in module.model.parameters() if p.grad is not None]
    assert student_grads
    assert all(torch.isfinite(g).all() for g in student_grads)
    assert module.teacher_model is not None
    assert not any(p.grad is not None for p in module.teacher_model.parameters())
    for key, value in teacher_before.items():
        torch.testing.assert_close(module.teacher_model.state_dict()[key], value, atol=0, rtol=0)

    module.optim_step()
    output = module.eval_batch(
        {"input_ids": torch.randint(0, 32, (1, 8))}, labels=torch.randint(0, 32, (1, 8))
    )
    assert torch.isfinite(output.loss).all()
