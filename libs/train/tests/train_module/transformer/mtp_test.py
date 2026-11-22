from unittest.mock import MagicMock

import torch

from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import MTPConfig, TransformerConfig
from lobotomy.train.optim import AdamWConfig
from lobotomy.train.train_module.transformer import TransformerTrainModuleConfig


def test_mtp_microbatch_gradients_metrics_and_optimizer_step():
    model_config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        mtp=MTPConfig(num_layers=2),
    )
    module_config = TransformerTrainModuleConfig(
        rank_microbatch_size=4,
        max_sequence_length=4,
        optim=AdamWConfig(lr=0.01),
    )
    module = module_config.build(model_config.build(init_device="meta"), device=torch.device("cpu"))
    reference = model_config.build()
    reference.load_state_dict(module.model.state_dict())
    trainer = MagicMock(max_steps=10)
    module._trainer = trainer
    inputs = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    labels = torch.tensor([[2, 3, 4, -100], [6, 7, 8, -100]])
    expected = reference(inputs, labels=labels, loss_reduction="sum", loss_div_factor=6)
    expected.loss.backward()
    module.zero_grads()
    module.train_batch({"input_ids": inputs, "labels": labels})
    for p, q in zip(module.model.parameters(), reference.parameters(), strict=False):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)
    metrics = {c.args[0]: c.args[1] for c in trainer.record_metric.call_args_list}
    torch.testing.assert_close(metrics["MTP loss"], expected.loss.detach() - expected.ce_loss)
    before = module.model.mtp_modules["0"].proj.weight.detach().clone()
    module.optim_step()
    assert not torch.equal(before, module.model.mtp_modules["0"].proj.weight)
    assert module.model.compute_auxiliary_metrics() == {}
