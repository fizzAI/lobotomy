import copy
import json
import subprocess
import sys
from unittest.mock import MagicMock

import pytest
import torch

from lobotomy.cli import Duration
from lobotomy.cli.callbacks import WandBCallback
from lobotomy.data import TokenizerConfig
from lobotomy.experiments.opd import (
    TokenIdsDecoder,
    _checkpoint_config,
    _load_model,
    _optimizer_config,
    _text_decoder,
    main,
)
from lobotomy.experiments.rl import OPDTrainModuleConfig, RLPromptDataLoader, RLTrainerConfig
from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state
from lobotomy.modeling.generate import GenerationConfig
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import Transformer, TransformerConfig
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import AdamWConfig, MuonConfig


@pytest.mark.parametrize("layout", ["model_only", "training"])
def test_checkpoint_weights_survive_opd_setup_and_generation(tmp_path, monkeypatch, layout):
    generation = GenerationConfig(
        pad_token_id=0, eos_token_id=1, max_new_tokens=2, temperature=1.0, use_cache=False
    )
    tokenizer = TokenizerConfig(vocab_size=16, eos_token_id=1, pad_token_id=0, identifier="test")
    models, expected = [], []
    for name, layers in (("student", 1), ("teacher", 2)):
        config = TransformerConfig.llama_like(
            d_model=16,
            vocab_size=16,
            n_layers=layers,
            n_heads=2,
            feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        )
        original = config.build(init_device="meta")
        original.init_weights(device=torch.device("cpu"), max_seq_len=8)
        # Ensure the checkpoint differs from the config's freshly initialized weights.
        with torch.no_grad():
            for param in original.parameters():
                param.add_(0.01 * layers)
        expected.append(copy.deepcopy(original.state_dict()))
        checkpoint = tmp_path / name / "step10"
        save_model_and_optim_state(
            checkpoint / "model_and_optim" if layout == "training" else checkpoint,
            original,
        )
        (checkpoint / "config.json").write_text(
            json.dumps(
                {
                    "model": config.as_config_dict(),
                    "dataset": {"tokenizer": tokenizer.as_config_dict()},
                }
            )
        )
        path, loaded_config, loaded_tokenizer = _checkpoint_config(str(checkpoint))
        assert loaded_tokenizer == tokenizer
        model = _load_model(
            path,
            loaded_config,
            generation,
            torch.device("cpu"),
            tmp_path / "work",
            DType.float32,
            AttentionBackendName.torch,
        )
        torch.testing.assert_close(model.state_dict(), expected[-1], atol=0, rtol=0)
        models.append(model)

    def unexpected_init(*args, **kwargs):
        pytest.fail("weights must never be initialized after checkpoint loading")

    monkeypatch.setattr(Transformer, "init_weights", unexpected_init)
    student, teacher = models
    module = OPDTrainModuleConfig(
        optim=AdamWConfig(lr=1e-3),
        generation=generation,
        max_sequence_length=8,
        microbatch_size=1,
    ).build(student, teacher_model=teacher, tokenizer=TokenIdsDecoder(), device=torch.device("cpu"))
    loader = RLPromptDataLoader(
        [{"input_ids": [2, 3]}], work_dir=tmp_path / "loader", global_batch_size=1
    )
    trainer = RLTrainerConfig(
        save_folder=str(tmp_path / "run"),
        device="cpu",
        rollout_prompt_batch_size=1,
        updates_per_rollout=1,
        max_duration=Duration.steps(1),
        no_checkpoints=True,
        no_evals=True,
    ).build(module, loader)
    try:
        trainer._dry_run_batch()
        rollout = module.collect_rollouts({"prompts": [{"input_ids": [2, 3]}]})
        for model, state in zip(models, expected, strict=False):
            torch.testing.assert_close(model.state_dict(), state, atol=0, rtol=0)
        # The first rollout's scores must actually come from the loaded parameters.
        torch.testing.assert_close(
            rollout.old_log_probs[rollout.completion_mask],
            module.score(student, rollout.input_ids)[rollout.completion_mask],
        )
        trainer.fit()
        assert any(
            not torch.equal(value, expected[0][key]) for key, value in student.state_dict().items()
        )
        torch.testing.assert_close(teacher.state_dict(), expected[1], atol=0, rtol=0)
        assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    finally:
        trainer._shutdown()


def test_direct_script_help():
    result = subprocess.run(
        [sys.executable, "-m", "lobotomy.experiments.opd", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--student" in result.stdout


def test_muon_defaults_and_native_optimizer_overrides():
    defaults = _optimizer_config(None, [])
    assert isinstance(defaults, MuonConfig)
    assert (defaults.lr, defaults.aux_lr, defaults.betas) == (0.02, 0.002, (0.9, 0.95))
    assert defaults.weight_decay_mode == "hyperball"
    assert defaults.adam_weight_decay_mode == "none"
    overridden = _optimizer_config(
        None,
        [
            "--train_module.optim.type=muon",
            "--train_module.optim.lr=0.03",
            "--train_module.optim.aux_lr=0.003",
            "--train_module.optim.betas=[0.8,0.9]",
            "--train_module.optim.weight_decay_mode=adamw",
            "--train_module.optim.adam_weight_decay_mode=adamw",
        ],
    )
    assert isinstance(overridden, MuonConfig)
    assert (overridden.lr, overridden.aux_lr, overridden.betas) == (0.03, 0.003, (0.8, 0.9))
    assert overridden.weight_decay_mode == overridden.adam_weight_decay_mode == "adamw"
    adam = _optimizer_config(
        None, ["--train_module.optim.type=adamw", "--train_module.optim.lr=0.001"]
    )
    assert isinstance(adam, AdamWConfig)
    assert adam.lr == 0.001
    bad_overrides = [
        (["--typo=1"], "Expected --section.field=value"),
        (["--train_module.optim.lrr=0.1"], "Unknown configuration field: lrr"),
        (["--trainer.bad=1"], "Only --train_module.optim.FIELD=VALUE"),
    ]
    for overrides, match in bad_overrides:
        with pytest.raises(ValueError, match=match):
            _optimizer_config(None, overrides)


def test_muon_smoke_checkpoint_resume_and_wandb_logging(tmp_path, monkeypatch, capsys):
    sdk = MagicMock()
    sdk.run.path = "test/opd/run"
    monkeypatch.setattr(WandBCallback, "_wandb", sdk)
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.setenv("WORLD_SIZE", "1")
    previous_device = torch.get_default_device()
    args = [
        "--smoke-test",
        "--save-folder",
        str(tmp_path / "run"),
        "--work-dir",
        str(tmp_path / "work"),
        "--wandb-project",
        "opd-tests",
        "--wandb-entity",
        "test",
        "--wandb-name",
        "muon",
        "--wandb-group",
        "smoke",
        "--log-rollouts-every",
        "1",
    ]
    try:
        main([*args, "--steps", "1"])
        config = sdk.init.call_args.kwargs
        assert config["project"] == "opd-tests"
        assert config["entity"] == "test"
        assert config["name"] == "muon"
        assert config["group"] == "smoke"
        saved = json.loads((tmp_path / "run/step1/config.json").read_text())
        assert saved["train_module"]["loss"] == "forward_kl"
        optim = saved["train_module"]["optim"]
        assert config["config"]["train_module"]["optim"] == optim
        assert optim["type"] == "muon"
        assert optim["lr"] == 0.02
        assert optim["aux_lr"] == 0.002
        assert optim["betas"] == [0.9, 0.95]
        assert optim["weight_decay_mode"] == "hyperball"
        assert optim["adam_weight_decay_mode"] == "none"
        assert any("opd/sampled reverse KL" in call.args[0] for call in sdk.log.call_args_list)
        assert any("opd/forward KL" in call.args[0] for call in sdk.log.call_args_list)
        assert any("rl/rollouts" in call.args[0] for call in sdk.log.call_args_list)
        table = sdk.Table.call_args.kwargs
        assert len(table["data"]) == 2
        assert "teacher_logp" in table["columns"]
        assert "Student completion:" in capsys.readouterr().out
        sdk.reset_mock()
        main([*args, "--steps", "2"])
        assert (tmp_path / "run/step2/config.json").is_file()
        assert any(
            call.kwargs["step"] == 2 and "rl/rollouts" in call.args[0]
            for call in sdk.log.call_args_list
        )
        # Warmup may log at the restored step; new rollout metrics start at step 2.
        assert {
            call.kwargs["step"]
            for call in sdk.log.call_args_list
            if "opd/sampled reverse KL" in call.args[0]
        } == {2}
        sdk.finish.assert_called_once_with(exit_code=0)
    finally:
        torch.set_default_device(previous_device)


@pytest.mark.parametrize("layout", ["file", "directory"])
def test_real_text_decoder(tmp_path, layout):
    from tokenizers import Tokenizer, decoders, models

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}))
    tokenizer.decoder = decoders.WordPiece()
    tokenizer.add_special_tokens(["[UNK]"])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    decoder = _text_decoder(str(path if layout == "file" else tmp_path))
    assert decoder.decode([1, 2], skip_special_tokens=False) == "hello world"
    assert "[UNK]" in decoder.decode([0], skip_special_tokens=False)
