"""End-to-end CPU runs: fresh training, resume from the save folder, and warm starts."""

import json
import sys

import pytest

from lobotomy.rl.train import main

TINY = [
    "--env.num_prompts=8",
    "--env.num_eval_prompts=2",
    "--train_module.max_sequence_length=32",
    "--train_module.generation.max_new_tokens=8",
    "--train_module.group_size=4",
    "--train_module.microbatch_size=4",
    "--trainer.rollout_prompt_batch_size=2",
    "--trainer.callbacks.wandb.enabled=false",
    "--trainer.callbacks.rl_eval.eval_interval=1",
    "--trainer.callbacks.checkpointer.save_interval=2",
]


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["lobotomy-rl", *args])
    main()


@pytest.mark.cpu_intensive
def test_tiny_run_resume_and_warm_start(tmp_path, monkeypatch):
    save_folder = str(tmp_path / "run")
    run(
        monkeypatch,
        f"--trainer.save_folder={save_folder}",
        "--trainer.max_duration.value=2",
        "--env.type=addition",
        "--env.max_operand=9",
        *TINY,
    )
    checkpoint = tmp_path / "run" / "step2"
    assert checkpoint.is_dir()
    config = json.loads((checkpoint / "config.json").read_text())
    # Later runs recover the architecture and tokenizer from these keys.
    assert "model" in config
    assert config["dataset"]["tokenizer"]["backend"] == "bytes"
    assert config["env"]["type"] == "addition"

    # Resume continues from the save folder without a load path.
    run(
        monkeypatch,
        f"--trainer.save_folder={save_folder}",
        "--trainer.max_duration.value=4",
        "--recipe.load_mode=resume",
        "--env.type=addition",
        "--env.max_operand=9",
        *TINY,
    )
    assert (tmp_path / "run" / "step4").is_dir()

    # A weights-only warm start reads the architecture from the checkpoint.
    warm_folder = str(tmp_path / "warm")
    run(
        monkeypatch,
        f"--trainer.save_folder={warm_folder}",
        f"--trainer.load_path={checkpoint}",
        "--recipe.load_mode=weights",
        "--trainer.max_duration.value=1",
        "--trainer.no_checkpoints=true",
        "--env.type=addition",
        "--env.max_operand=9",
        *TINY,
    )


@pytest.mark.cpu_intensive
def test_dry_run_allocates_nothing(tmp_path, monkeypatch, capsys):
    run(
        monkeypatch,
        "--dry-run",
        f"--trainer.save_folder={tmp_path}",
        "--env.type=echo",
        *TINY,
    )
    out = capsys.readouterr().out
    assert "Environment: echo" in out
    assert not (tmp_path / "step1").exists()
