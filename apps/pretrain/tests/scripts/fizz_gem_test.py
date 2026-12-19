from unittest.mock import Mock

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.pretrain.cli import get_parser
from lobotomy.pretrain.config import build_config
from lobotomy.train.train_module import GemConfig


def options(*extra):
    defaults = {
        "--trainer.save_folder": "/tmp/fizz-gem-test",
        "--trainer.work_dir": "/tmp/fizz-gem-work",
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


def gem_config(*extra):
    return build_config(options("--recipe.gem.top_k=8", "--recipe.gem.coef=0.5", *extra))


def test_gem_config_and_validation():
    config = gem_config()
    assert config.train_module.gem == GemConfig(top_k=8, coef=0.5)
    with pytest.raises(ValueError, match=r"train_module\.gem"):
        build_config(options("--train_module.gem.top_k=8"))
    with pytest.raises(ValueError, match="multi-token"):
        gem_config("--model.mtp.num_layers=1", "--model.mtp.loss_weight=0.1")
    with pytest.raises(ValueError, match="distillation"):
        gem_config("--recipe.distill.teacher=/tmp/teacher")
    with pytest.raises(ValueError, match="top_k"):
        build_config(options("--recipe.gem.top_k=64"))
    with pytest.raises(OLMoConfigurationError, match="coef"):
        build_config(options("--recipe.gem.coef=-1"))


def test_gem_train_batch(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    config = gem_config()
    model = config.model.build(init_device="meta")
    module = config.train_module.build(model, device=torch.device("cpu"))
    trainer = Mock(max_steps=10, global_step=1)
    module._trainer = trainer

    module.zero_grads()
    module.train_batch({"input_ids": torch.randint(0, 32, (2, 8))})
    metrics = {c.args[0]: c.args[1] for c in trainer.record_metric.call_args_list}
    assert "GEM loss" in metrics
    assert torch.isfinite(metrics["GEM loss"])
    assert metrics["GEM loss"] > 0
    grads = [p.grad for p in module.model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)

    module.optim_step()
    output = module.eval_batch(
        {"input_ids": torch.randint(0, 32, (1, 8))}, labels=torch.randint(0, 32, (1, 8))
    )
    assert torch.isfinite(output.loss).all()
    torch.testing.assert_close(output.loss, output.ce_loss)


def test_gem_patch_training_runs_only_in_token_phase(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    config = build_config(
        options(
            "--recipe.gem.top_k=8",
            "--recipe.gem.coef=0.5",
            "--recipe.patch.size=2",
            "--recipe.patch.frac=0.5",
            "--data_loader.global_batch_size=16",
            "--trainer.max_duration.value=10",
            "--trainer.max_duration.unit=steps",
        )
    )
    patch = config.train_module.patch
    assert patch is not None
    assert patch.patch_steps > 0
    assert patch.token_steps > 0
    module = config.train_module.build(
        config.model.build(init_device="meta"), device=torch.device("cpu")
    )
    trainer = Mock(max_steps=patch.total_steps, global_step=1)
    module._trainer = trainer

    module.zero_grads()
    module.train_batch({"input_ids": torch.randint(0, 32, (2, 8 * patch.size))})
    patch_metrics = {c.args[0] for c in trainer.record_metric.call_args_list}
    assert "GEM loss" not in patch_metrics
    assert all(
        torch.isfinite(p.grad).all() for p in module.model.parameters() if p.grad is not None
    )

    trainer.record_metric.reset_mock()
    trainer.global_step = patch.patch_steps + 1
    module.zero_grads()
    module.train_batch({"input_ids": torch.randint(0, 32, (2, 8))})
    token_metrics = {c.args[0]: c.args[1] for c in trainer.record_metric.call_args_list}
    assert "GEM loss" in token_metrics
    assert torch.isfinite(token_metrics["GEM loss"])
    assert token_metrics["GEM loss"] > 0
    assert all(
        torch.isfinite(p.grad).all() for p in module.model.parameters() if p.grad is not None
    )
