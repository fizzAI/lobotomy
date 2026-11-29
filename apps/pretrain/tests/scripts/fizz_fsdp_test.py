"""Exercise Fizz FSDP training, evaluation, and optimizer checkpoint continuation."""

import os
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dist_cp
from packaging.version import Version
from torch.distributed.fsdp import FSDPModule

from lobotomy.modeling.testing import requires_multi_gpu, run_distributed_test
from lobotomy.pretrain.cli import get_parser
from lobotomy.pretrain.config import build_config
from lobotomy.pretrain.reporting import RuntimeReportCallback
from lobotomy.runtime.device import get_default_device


def _run_fsdp_training(checkpoint_dir, precision, compiled=False):
    os.environ["WORLD_SIZE"] = str(dist.get_world_size())
    device = get_default_device()
    # Triton FlexAttention requires head dimensions >=16; match the Fizz presets at 32.
    d_model, head_dim = (64, 32) if compiled else (16, 8)
    config = build_config(
        get_parser().parse_args(
            [
                "--recipe.parallelism=fsdp",
                f"--recipe.precision={precision}",
                "--recipe.eval.ppl=false",
                f"--trainer.save_folder={checkpoint_dir}",
                "--trainer.callbacks.wandb.enabled=false",
                f"--model.d_model={d_model}",
                "--model.n_layers=2",
                "--model.vocab_size=32",
                "--model.block.sequence_mixer.n_heads=2",
                "--model.block.sequence_mixer.n_kv_heads=1",
                f"--model.block.sequence_mixer.head_dim={head_dim}",
                (
                    "--model.block.sequence_mixer.backend=flex"
                    if compiled
                    else "--model.block.sequence_mixer.backend=torch"
                ),
                "--model.block.sequence_mixer.use_attention_sink=true",
                "--model.block.sequence_mixer.gate={granularity: headwise, full_precision: true}",
                f"--model.block.feed_forward.hidden_size={2 * d_model}",
                "--model.mtp.num_layers=1",
                "--model.mtp.loss_weight=0.3",
                "--dataset.tokenizer.vocab_size=32",
                "--dataset.sequence_length=8",
                f"--data_loader.global_batch_size={16 * dist.get_world_size()}",
                "--train_module.rank_microbatch_size=8",
                f"--train_module.compile_model={str(compiled).lower()}",
                "--train_module.compile_mode=max-autotune-no-cudagraphs",
                "--train_module.optim.type=muon",
                "--train_module.optim.lr=0.02",
                "--train_module.optim.aux_lr=0.002",
                "--train_module.optim.weight_decay=0.0",
                "--train_module.optim.weight_decay_mode=hyperball",
                "--train_module.optim.adam_weight_decay_mode=none",
                "--train_module.scheduler.type=constant",
                *(
                    [
                        "--model.residual_dtype=bfloat16",
                        "--model.lm_head.loss_implementation=fused_linear",
                    ]
                    if compiled
                    else []
                ),
            ]
        )
    )

    def build_module():
        module = config.train_module.build(config.model.build(init_device="meta"), device=device)
        module._trainer = Mock(max_steps=10, global_step=1)
        return module

    module = build_module()
    assert isinstance(module.model, FSDPModule)
    assert dist.get_world_size(module.dp_process_group) == dist.get_world_size()
    assert module.model.embeddings.weight is module.model.lm_head.w_out.weight
    report = RuntimeReportCallback(expected_parameter_dtype=str(config.model.dtype.as_pt()))
    report.trainer = Mock(train_module=module, data_loader=config.data_loader)
    report.pre_train()
    weight = module.model.mtp_modules["0"].proj.weight
    initial = weight.full_tensor().detach().clone()
    inputs = (torch.arange(16, device=device).view(2, 8) + dist.get_rank()) % 32

    def step(target):
        target.zero_grads()
        target.train_batch({"input_ids": inputs.clone()})
        for p in target.model.parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad.to_local()).all()
        target.optim_step()

    step(module)  # Two accumulated microbatches per rank, including the MTP objective.
    report.post_step()
    assert not torch.equal(initial, weight.full_tensor())
    torch.testing.assert_close(
        weight.full_tensor().float().norm(),
        initial.float().norm(),
        rtol=0.01 if precision == "bf16-native" else 1e-5,
        atol=1e-6,
    )
    assert "MTP loss" in {call.args[0] for call in module.trainer.record_metric.call_args_list}
    output = module.eval_batch({"input_ids": inputs}, labels=inputs)
    assert output.logits.shape == (2, 8, 32)
    assert output.ce_loss.shape == (2, 8)
    assert torch.isfinite(output.ce_loss).all()

    # Use the training module's flattened state-dict path, as the checkpointer does.
    dist_cp.save(module.state_dict_to_save(), checkpoint_id=checkpoint_dir)
    step(module)
    expected = [p.full_tensor().detach().clone() for p in module.model.parameters()]
    # Production builds one train module per process; this test builds a fresh one to resume.
    with patch("lobotomy.modeling.distributed.parallel._world_mesh.mesh", None):
        restored = build_module()
    reader = dist_cp.FileSystemReader(checkpoint_dir)
    state = restored.state_dict_to_load(reader.read_metadata())
    dist_cp.load(state, storage_reader=reader)
    restored.load_state_dict(state)
    step(restored)
    for p, reference in zip(restored.model.parameters(), expected, strict=False):
        torch.testing.assert_close(p.full_tensor(), reference)


@pytest.mark.skipif(
    Version(torch.__version__).release[:2] < (2, 14),
    reason="CPU FSDP integration uses PyTorch 2.14+",
)
@pytest.mark.parametrize(
    ("precision", "world_size"),
    [("bf16-mixed", 2), ("fp32", 2), ("bf16-native", 2), ("bf16-mixed", 4), ("bf16-mixed", 8)],
)
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_fizz_fsdp_cpu(tmp_path, precision, world_size):
    run_distributed_test(
        _run_fsdp_training,
        world_size=world_size,
        backend="gloo",
        start_method="spawn",
        func_args=(str(tmp_path / "checkpoint"), precision),
    )


@requires_multi_gpu
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize(
    ("precision", "compiled"),
    [
        ("bf16-mixed", False),
        ("fp32", False),
        ("bf16-native", False),
        # max-autotune compiles and benchmarks kernels on the device in every rank.
        pytest.param("bf16-mixed", True, marks=pytest.mark.gpu_intensive),
    ],
)
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_fizz_fsdp_cuda(tmp_path, world_size, precision, compiled):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs")
    if compiled:
        pytest.importorskip("liger_kernel")
    run_distributed_test(
        _run_fsdp_training,
        world_size=world_size,
        backend="nccl",
        start_method="spawn",
        func_args=(str(tmp_path / "checkpoint"), precision, compiled),
    )
