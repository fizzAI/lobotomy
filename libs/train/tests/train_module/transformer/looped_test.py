from unittest.mock import MagicMock

import torch

from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import LoopConfig, TransformerConfig, TransformerType
from lobotomy.train.optim import AdamWConfig
from lobotomy.train.train_module.transformer import TransformerTrainModuleConfig


def make_module(loop_counts=(2, 3), **loop_kwargs):
    model_config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=2,
        n_heads=2,
        name=TransformerType.looped,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        loop=LoopConfig(
            loop_counts=list(loop_counts),
            num_prelude_blocks=1,
            num_loop_blocks=1,
            num_coda_blocks=0,
            **loop_kwargs,
        ),
    )
    module_config = TransformerTrainModuleConfig(
        rank_microbatch_size=4,
        max_sequence_length=4,
        optim=AdamWConfig(lr=0.01),
    )
    module = module_config.build(model_config.build(init_device="meta"), device=torch.device("cpu"))
    trainer = MagicMock(max_steps=10, global_step=0)
    module._trainer = trainer
    return module, trainer


def recorded_metrics(trainer):
    return {call.args[0]: call.args[1] for call in trainer.record_metric.call_args_list}


def test_train_batch_samples_and_logs_loop_counts():
    module, trainer = make_module()
    assert module.model.eval_loop_counts == [2, 3]
    inputs = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    labels = torch.tensor([[2, 3, 4, -100], [6, 7, 8, -100]])
    module.train_batch({"input_ids": inputs, "labels": labels})

    # The train module draws one count per micro-batch (two here) from a step-seeded generator.
    generator = torch.Generator().manual_seed(0)
    counts = [module.model.sample_num_loops(generator) for _ in range(2)]
    metrics = recorded_metrics(trainer)
    assert metrics["num loops"] == sum(counts) / len(counts)
    assert sorted(key for key in metrics if key.startswith("CE loss (")) == sorted(
        f"CE loss ({count} loops)" for count in set(counts)
    )
    for count in set(counts):
        assert metrics[f"CE loss ({count} loops)"] > 0


def test_train_batch_loop_count_sampling_is_deterministic():
    module, trainer = make_module()
    inputs = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    labels = torch.tensor([[2, 3, 4, -100], [6, 7, 8, -100]])
    module.train_batch({"input_ids": inputs, "labels": labels})

    # Sampling depends only on the step-seed, so a fresh run reproduces the same counts.
    restored, restored_trainer = make_module()
    restored.train_batch({"input_ids": inputs, "labels": labels})
    assert recorded_metrics(trainer)["num loops"] == recorded_metrics(restored_trainer)["num loops"]


def test_eval_batch_runs_requested_loop_count():
    module, _ = make_module()
    calls = []
    module.model.blocks["1"].register_forward_hook(lambda *args: calls.append(True))
    inputs = torch.tensor([[1, 2, 3, 4]])
    for num_loops in (3, 5):
        calls.clear()
        module.eval_batch({"input_ids": inputs}, num_loops=num_loops)
        assert len(calls) == num_loops
    calls.clear()
    module.eval_batch({"input_ids": inputs})
    assert len(calls) == 3
