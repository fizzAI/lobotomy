"""A single-rank checkpoint should load on every replica without rewriting the files."""

from copy import deepcopy

import pytest
import torch

from lobotomy.cli.checkpoint import Checkpointer
from lobotomy.modeling.distributed.parallel import DataParallelType
from lobotomy.modeling.nn.attention import AttentionBackendName, AttentionConfig
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.testing import run_distributed_test
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import MuonConfig
from lobotomy.train.train_module import TransformerDataParallelConfig, TransformerTrainModuleConfig


def _module(*, ddp):
    config = TransformerConfig.llama_like(
        d_model=32,
        vocab_size=64,
        n_layers=1,
        n_heads=2,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
        dtype=DType.bfloat16,
        residual_dtype=DType.bfloat16,
    )
    assert not isinstance(config.block, dict)
    assert isinstance(config.block.sequence_mixer, AttentionConfig)
    config.block.sequence_mixer.use_attention_sink = True
    return TransformerTrainModuleConfig(
        rank_microbatch_size=8,
        max_sequence_length=8,
        optim=MuonConfig(
            lr=0.02,
            aux_lr=0.002,
            weight_decay=0.0,
            weight_decay_mode="hyperball",
            adam_weight_decay_mode="none",
        ),
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.ddp, param_dtype=DType.bfloat16
        )
        if ddp
        else None,
    ).build(config.build(init_device="meta"), device=torch.device("cpu"))


def _update(module, seed):
    # Same batch on both ranks isolates checkpoint transfer from reduction order.
    torch.manual_seed(seed)
    module.zero_grads()
    logits = module.model(torch.randint(64, (1, 8)))
    logits.float().square().mean().backward()
    module.optim.step()


def _assert_same_state(actual, expected):
    torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
    assert actual["optim"].keys() == expected["optim"].keys()
    for key, value in expected["optim"].items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual["optim"][key], value, rtol=0, atol=0, msg=key)
        else:
            assert actual["optim"][key] == value, key


def _resume(path):
    module = _module(ddp=True)
    state = Checkpointer(work_dir=path).load(
        path / "step1", module, load_trainer_state=True, load_optim_state=True
    )
    assert state == {"global_step": 1, "world_size": 1}
    saved, updated = torch.load(path / "expected.pt", map_location="cpu", weights_only=False)
    _assert_same_state(module.state_dict_to_save(), saved)
    _update(module, 2)
    _assert_same_state(module.state_dict_to_save(), updated)


@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_resume_single_rank_muon_with_ddp(tmp_path):
    module = _module(ddp=False)
    _update(module, 1)
    Checkpointer(work_dir=tmp_path).save(
        tmp_path / "step1", module, {"global_step": 1, "world_size": 1}
    )
    saved = deepcopy(module.state_dict_to_save())
    assert any("hyperball_radius" in key for key in saved["optim"])
    assert any("sink_bias" in key for key in saved["optim"])
    _update(module, 2)
    torch.save((saved, module.state_dict_to_save()), tmp_path / "expected.pt")
    run_distributed_test(
        _resume, func_args=(tmp_path,), world_size=2, backend="gloo", start_method="spawn"
    )
