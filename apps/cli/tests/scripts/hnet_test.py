import json
from copy import deepcopy
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from lobotomy.cli.scripts.fizz.fizz_training.cli import get_parser
from lobotomy.cli.scripts.fizz.fizz_training.config import build_config
from lobotomy.modeling.nn.hnet import HNetConfig
from lobotomy.modeling.tokenizer import TokenizerConfig


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_fizz_byte_data_train_eval_and_reload(tmp_path):
    tokenizer = TokenizerConfig.bytes()
    path = tmp_path / "part-00-00000.npy"
    np.asarray([65, 66, 67, 256] * 4, dtype=np.uint16).tofile(path)
    marker = dict(
        tokenizer_backend="bytes",
        tokenizer_fingerprint=tokenizer.build().fingerprint,
        vocab_size=259,
        eos_token_id=256,
        pad_token_id=257,
        dtype="uint16",
    )
    path.with_suffix(".json").write_text(json.dumps(marker))
    mixer = dict(kind="mamba2", head_dim=8, state_size=4, backend="torch")
    stages = [dict(width=16, compression_ratio=2.0, encoder=[mixer], decoder=[mixer])]
    args = get_parser().parse_args(
        [
            "--recipe.architecture=hnet",
            "--recipe.model_shape=10m",
            "--recipe.precision=fp32",
            "--recipe.eval.ppl=false",
            f"--recipe.data.paths={json.dumps([str(path)])}",
            f"--trainer.save_folder={tmp_path / 'run'}",
            "--trainer.callbacks.wandb.enabled=false",
            f"--model.stages={json.dumps(stages)}",
            "--model.backbone_width=16",
            '--model.backbone=[{"kind":"attention","n_heads":2}]',
            "--dataset.sequence_length=4",
            "--train_module.rank_microbatch_size=4",
            "--train_module.optim.type=skip_step_adamw",
            "--train_module.scheduler=null",
        ]
    )
    config = build_config(args)
    dataset = config.dataset.build()
    dataset.prepare()
    assert dataset[0]["input_ids"].tolist() == [65, 66, 67, 256]
    restored = HNetConfig.from_dict(config.model.as_config_dict())
    module = config.train_module.build(
        restored.build(init_device="meta"), device=torch.device("cpu")
    )
    module._trainer = MagicMock(max_steps=10, global_step=1)
    ids = torch.tensor([[65, 66, 67, 256], [65, 66, 67, 256]])
    before = module.model.hierarchy.router.weight.detach().clone()
    module.zero_grads()
    module.train_batch({"input_ids": ids})
    module.optim_step()
    assert not torch.equal(before, module.model.hierarchy.router.weight)
    output = module.eval_batch({"input_ids": ids}, labels=ids)
    torch.testing.assert_close(output.loss, output.ce_loss)
    state = deepcopy(module.state_dict())
    replica = config.train_module.build(
        restored.build(init_device="meta"), device=torch.device("cpu")
    )
    replica.load_state_dict(state)
    torch.testing.assert_close(replica.model(ids), module.model(ids))
    marker["tokenizer_backend"] = "tokenizers"
    path.with_suffix(".json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="Byte shard metadata"):
        config.dataset.build()


def test_byte_bpb_excludes_structural_and_ignored_targets():
    from lobotomy.cli.eval.lm_evaluator import LMEvaluator

    evaluator = LMEvaluator(
        name="bytes", batches=[], labels=["sample"], byte_level=True, device=torch.device("cpu")
    )
    evaluator.update_metrics(
        {"metadata": [{"label": "sample"}], "scored_labels": torch.tensor([[65, 66, 256, -100]])},
        torch.tensor([[1.0, 3.0, 20.0, 0.0]]),
        None,
    )
    metrics = evaluator.compute_metrics()
    torch.testing.assert_close(
        metrics["sample/BPB"], torch.tensor(2.0 / np.log(2), dtype=torch.float32)
    )
    torch.testing.assert_close(metrics["sample/structural CE loss"], torch.tensor(20.0))
