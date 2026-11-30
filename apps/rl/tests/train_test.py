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


class ChatBytesTokenizer:
    """Offline stand-in for a chat fine-tune's tokenizer."""

    eos_token_id = 256
    pad_token_id = 257

    def __init__(self):
        from lobotomy.modeling.tokenizer import TokenizerConfig

        self._bytes = TokenizerConfig.bytes().build()

    def encode(self, text, add_special_tokens=False):
        return self._bytes.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids, *, skip_special_tokens=True):
        return self._bytes.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        del tokenize, return_dict
        text = "\n".join(m["content"] for m in messages)
        return self.encode(text + "\nASSISTANT: " if add_generation_prompt else text)


@pytest.mark.cpu_intensive
def test_chat_templated_run(tmp_path, monkeypatch):
    monkeypatch.setattr("lobotomy.rl.train.build_tokenizer", lambda config: ChatBytesTokenizer())
    run(
        monkeypatch,
        f"--trainer.save_folder={tmp_path}",
        "--trainer.max_duration.value=1",
        "--trainer.no_checkpoints=true",
        "--env.type=addition",
        "--env.max_operand=9",
        "--env.chat=true",
        *TINY,
    )


@pytest.mark.cpu_intensive
def test_chat_run_derives_turn_stop_tokens(tmp_path, monkeypatch, rambley_like_tokenizer):
    monkeypatch.setattr("lobotomy.rl.train.build_tokenizer", lambda config: rambley_like_tokenizer)
    tiny = [a for a in TINY if not a.startswith("--trainer.callbacks.checkpointer.save_interval")]
    run(
        monkeypatch,
        f"--trainer.save_folder={tmp_path}",
        "--trainer.max_duration.value=1",
        "--trainer.callbacks.checkpointer.save_interval=1",
        "--env.type=addition",
        "--env.max_operand=9",
        "--env.chat=true",
        *tiny,
    )
    config = json.loads((tmp_path / "step1" / "config.json").read_text())
    im_end = rambley_like_tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert config["train_module"]["generation"]["stop_token_ids"] == [im_end]


def test_chat_without_template_support_fails(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="chat template"):
        run(
            monkeypatch,
            f"--trainer.save_folder={tmp_path}",
            "--env.chat=true",
            *TINY,
        )


@pytest.mark.cpu_intensive
def test_ifrlvr_synthetic_run(tmp_path, monkeypatch):
    run(
        monkeypatch,
        f"--trainer.save_folder={tmp_path}",
        "--trainer.max_duration.value=1",
        "--trainer.no_checkpoints=true",
        "--env.type=ifrlvr",
        "--env.num_prompts=8",
        "--env.num_eval_prompts=2",
        "--env.max_constraints=3",
        "--train_module.max_sequence_length=384",
        "--train_module.generation.max_new_tokens=32",
        "--train_module.group_size=4",
        "--train_module.microbatch_size=4",
        "--trainer.rollout_prompt_batch_size=2",
        "--trainer.callbacks.wandb.enabled=false",
        "--trainer.callbacks.rl_eval.eval_interval=1",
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
