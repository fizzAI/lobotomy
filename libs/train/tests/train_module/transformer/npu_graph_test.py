"""Training with the fixed-shape Ascend block graph."""

from unittest.mock import MagicMock

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.testing import requires_npu
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import AdamWConfig
from lobotomy.train.train_module.transformer import TransformerTrainModuleConfig
from lobotomy.train.train_module.transformer.patch import PatchTrainingConfig


def _build(device, replay, patch=None):
    model = TransformerConfig.llama_like(
        d_model=128,
        vocab_size=256,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        dtype=DType.bfloat16,
        residual_dtype=DType.bfloat16,
        attn_backend=AttentionBackendName.npu_fusion
        if device.type == "npu"
        else AttentionBackendName.torch,
    ).build(init_device="meta")
    config = TransformerTrainModuleConfig(
        rank_microbatch_size=128,
        max_sequence_length=64,
        compile_model=True,
        npu_graph=replay,
        optim=AdamWConfig(lr=0.001),
        patch=patch,
    )
    module = config.build(model, device=device)
    module._trainer = MagicMock(max_steps=10)
    return module


def test_npu_graph_rejects_other_devices():
    with pytest.raises(OLMoConfigurationError, match="single-NPU"):
        _build(torch.device("cpu"), True)


@requires_npu
def test_npu_block_replay_preserves_accumulation_and_updates():
    device = torch.device("npu")
    module = _build(device, True)
    reference = _build(device, False)
    reference.model.load_state_dict(module.model.state_dict())
    torch.manual_seed(7)

    def batch():
        return {"input_ids": torch.randint(256, (6, 64), device=device)}

    module.train_batch(batch(), dry_run=True)
    assert module.model.state_dict().keys() == reference.model.state_dict().keys()
    buffers = [p.grad for p in module.model.parameters()]
    for step in range(1, 4):
        data = batch()
        for trainer in (module, reference):
            trainer._trainer = MagicMock(max_steps=10, global_step=step)
            trainer.zero_grads()
            trainer.train_batch(dict(data))
        for p, q, buf in zip(
            module.model.parameters(), reference.model.parameters(), buffers, strict=True
        ):
            assert p.grad is buf
            torch.testing.assert_close(p.grad, q.grad, atol=2e-3, rtol=2e-2)
        module.optim_step()
        reference.optim_step()
        for p, q in zip(module.model.parameters(), reference.model.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=2e-3, rtol=2e-2)

    with pytest.raises(ValueError, match="residual shape"):
        module.train_batch({"input_ids": torch.randint(256, (1, 64), device=device)})


@requires_npu
def test_npu_block_replay_preserves_patch_training():
    """The graph is captured on the pooled residual, which patch and token share."""
    device = torch.device("npu")
    k = 4
    patch = PatchTrainingConfig(size=k, patch_steps=100, token_steps=0, batch_size=128)
    module = _build(device, True, patch)
    reference = _build(device, False, patch)
    reference.model.load_state_dict(module.model.state_dict())
    torch.manual_seed(7)

    def batch():
        # Raw length is model positions * patch size; the model pools to 64 positions.
        return {"input_ids": torch.randint(256, (6, 64 * k), device=device)}

    module._trainer = MagicMock(max_steps=10, global_step=0)
    module.train_batch(batch(), dry_run=True)
    for step in range(1, 4):
        data = batch()
        for trainer in (module, reference):
            trainer._trainer = MagicMock(max_steps=10, global_step=step)
            trainer.zero_grads()
            trainer.train_batch(dict(data))
        for p, q in zip(module.model.parameters(), reference.model.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=2e-3, rtol=2e-2)
        module.optim_step()
        reference.optim_step()
        for p, q in zip(module.model.parameters(), reference.model.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=2e-3, rtol=2e-2)
