from unittest.mock import MagicMock

import pytest
import torch

from lobotomy.modeling.nn.attention import AttentionBackendName, GateConfig, GateGranularity
from lobotomy.modeling.nn.attention_residual import AttentionResidualConfig
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import MTPConfig, TransformerConfig
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import AdamWConfig
from lobotomy.train.train_module.transformer import TransformerTrainModuleConfig


def _build_module(device, *, mtp_layers=1, compile_mode=None, attention_residual=False):
    model_config = TransformerConfig.llama_like(
        d_model=32,
        vocab_size=64,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=64, bias=False),
        tie_word_embeddings=True,
        mtp=MTPConfig(num_layers=mtp_layers) if mtp_layers else None,
        attn_backend=(
            AttentionBackendName.flex if device.type == "cuda" else AttentionBackendName.torch
        ),
        residual_dtype=DType.bfloat16 if device.type == "cuda" else None,
        attention_residual=(
            AttentionResidualConfig(
                block_size=3,
                backend="fla",
                fla_fuse_norm=attention_residual == "optimized",
                fla_reuse_rms=attention_residual == "optimized",
            )
            if attention_residual
            else None
        ),
    )
    if device.type == "cuda":
        model_config.block.sequence_mixer.use_attention_sink = True
        model_config.block.sequence_mixer.gate = GateConfig(
            granularity=GateGranularity.headwise, full_precision=True
        )
    module_config = TransformerTrainModuleConfig(
        rank_microbatch_size=16,
        max_sequence_length=8,
        optim=AdamWConfig(lr=0.001),
        compile_model=compile_mode is not None,
        compile_mode=compile_mode or "default",
        autocast_precision=DType.bfloat16 if device.type == "cuda" else None,
        max_grad_norm=1.0,
    )
    module = module_config.build(model_config.build(init_device="meta"), device=device)
    module._trainer = MagicMock(max_steps=10)
    return module


@pytest.mark.parametrize("stable_buffers", [False, True])
@pytest.mark.parametrize("mtp_layers", [0, 1])
def test_gradient_buffer_lifetime_and_accumulation(stable_buffers, mtp_layers):
    device = torch.device("cpu")
    module = _build_module(device, mtp_layers=mtp_layers)
    reference = _build_module(device, mtp_layers=mtp_layers)
    reference.model.load_state_dict(module.model.state_dict())
    # Exercise the buffer lifecycle on CPU; actual graph replay is covered below.
    module._use_stable_grad_buffers = stable_buffers
    batch = {"input_ids": torch.arange(32).reshape(4, 8)}

    # The trainer runs a mock batch before it first calls zero_grads().
    module.train_batch({k: v.clone() for k, v in batch.items()}, dry_run=True)
    buffers = [p.grad for p in module.model.parameters()]
    module.zero_grads()
    if stable_buffers:
        for p, grad in zip(module.model.parameters(), buffers, strict=False):
            assert p.grad is grad
            assert torch.count_nonzero(p.grad) == 0
    else:
        assert all(p.grad is None for p in module.model.parameters())

    for step in range(3):
        module._trainer.global_step = reference._trainer.global_step = step + 1
        reference.zero_grads()
        for m in (module, reference):
            m.train_batch({k: v.clone() for k, v in batch.items()})
        for p, q in zip(module.model.parameters(), reference.model.parameters(), strict=False):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)
        module.optim_step()
        reference.optim_step()
        for p, q in zip(module.model.parameters(), reference.model.parameters(), strict=False):
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-4)
        module.zero_grads()
        if stable_buffers:
            for p, grad in zip(module.model.parameters(), buffers, strict=False):
                assert p.grad is grad
                assert torch.count_nonzero(p.grad) == 0
        else:
            assert all(p.grad is None for p in module.model.parameters())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize("compile_mode", ["reduce-overhead", "max-autotune"])
@pytest.mark.parametrize("attention_residual", [False, True, "optimized"])
@pytest.mark.cpu_intensive
@pytest.mark.gpu_intensive
def test_cudagraph_mtp_gradient_accumulation(compile_mode, attention_residual):
    """Compare graph replay with the same compiled kernels running without capture."""
    if attention_residual:
        pytest.importorskip("fla.ops.attnres.fused")
    device = torch.device("cuda")
    module = _build_module(device, compile_mode=compile_mode, attention_residual=attention_residual)
    reference = _build_module(
        device,
        compile_mode="max-autotune-no-cudagraphs" if compile_mode == "max-autotune" else "default",
        attention_residual=attention_residual,
    )
    reference.model.load_state_dict(module.model.state_dict())
    assert module._use_stable_grad_buffers
    batch = {"input_ids": torch.arange(32, device=device).reshape(4, 8)}

    module.train_batch({k: v.clone() for k, v in batch.items()}, dry_run=True)
    buffers = [p.grad for p in module.model.parameters()]
    module.zero_grads()
    # Run through graph warmup, capture, replay, and several optimizer updates.
    for step in range(6):
        module._trainer.global_step = reference._trainer.global_step = step + 1
        reference.zero_grads()
        for m in (module, reference):
            m.train_batch({k: v.clone() for k, v in batch.items()})
        for p, q in zip(module.model.parameters(), reference.model.parameters(), strict=False):
            torch.testing.assert_close(p.grad, q.grad, atol=2e-3, rtol=5e-2)
        module.optim_step()
        reference.optim_step()
        for p, q in zip(module.model.parameters(), reference.model.parameters(), strict=False):
            torch.testing.assert_close(p, q, atol=2e-3, rtol=5e-2)
        module.zero_grads()
        for p, grad in zip(module.model.parameters(), buffers, strict=False):
            assert p.grad is grad
            assert torch.count_nonzero(p.grad) == 0
