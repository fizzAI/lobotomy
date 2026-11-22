from copy import deepcopy
from unittest.mock import MagicMock

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.generate import GenerationConfig, TransformerGenerationModule
from lobotomy.modeling.nn.attention import KVCacheManager
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import (
    DynamicSigmoidResidualGateConfig,
    InfiLoopResidualGateConfig,
    LoopConfig,
    MTPConfig,
    SigmoidResidualGateConfig,
    TransformerActivationCheckpointingMode,
    TransformerBlockType,
    TransformerConfig,
    TransformerType,
)
from lobotomy.modeling.testing import requires_multi_gpu, run_distributed_test
from lobotomy.runtime.device import get_default_device


def make_config(
    loop_counts=(2, 4),
    prelude=1,
    looped=2,
    coda=1,
    eval_loop_counts=None,
    residual_gate=None,
    **kwargs,
):
    return TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=prelude + looped + coda,
        n_heads=2,
        name=TransformerType.looped,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        loop=LoopConfig(
            loop_counts=list(loop_counts),
            num_prelude_blocks=prelude,
            num_loop_blocks=looped,
            num_coda_blocks=coda,
            eval_loop_counts=eval_loop_counts,
            residual_gate=residual_gate,
        ),
        **kwargs,
    )


def count_block_calls(model, block_key):
    calls = []
    model.blocks[block_key].register_forward_hook(lambda *args: calls.append(True))
    return calls


def test_matches_standard_transformer_at_one_loop():
    looped_config = make_config(loop_counts=[1], prelude=1, looped=2, coda=1)
    plain_config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=4,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
    )
    looped = looped_config.build(init_device="meta")
    plain = plain_config.build(init_device="meta")
    looped.init_weights(device=torch.device("cpu"), max_seq_len=8)
    plain.init_weights(device=torch.device("cpu"), max_seq_len=8)
    for looped_param, plain_param in zip(looped.parameters(), plain.parameters(), strict=False):
        torch.testing.assert_close(looped_param, plain_param)
    inputs = torch.tensor([[1, 2, 3, 4, 5]])
    torch.testing.assert_close(looped(inputs), plain(inputs))


def test_loop_body_runs_num_loops_times():
    model = make_config(loop_counts=[2], prelude=1, looped=2, coda=1).build()
    model.init_weights(max_seq_len=8)
    assert list(model.blocks.keys()) == ["0", "1", "2", "3"]
    calls = count_block_calls(model, "1")
    model(torch.tensor([[1, 2, 3, 4]]), num_loops=2)
    assert len(calls) == 2
    calls.clear()
    model.eval()
    model(torch.tensor([[1, 2, 3, 4]]), num_loops=5)
    assert len(calls) == 5


def test_loop_count_changes_depth():
    model = make_config(loop_counts=[2, 3]).build()
    model.init_weights(max_seq_len=8)
    inputs = torch.tensor([[1, 2, 3, 4, 5]])
    logits_two = model(inputs, num_loops=2)
    logits_three = model(inputs, num_loops=3)
    assert not torch.allclose(logits_two, logits_three)


def test_sample_num_loops():
    config = make_config(loop_counts=[2, 4])
    config.loop.loop_count_weights = [0.0, 1.0]
    model = config.build()
    generator = torch.Generator().manual_seed(0)
    assert {model.sample_num_loops(generator) for _ in range(20)} == {4}

    model = make_config(loop_counts=[2, 4]).build()
    generator = torch.Generator().manual_seed(0)
    counts = [model.sample_num_loops(generator) for _ in range(100)]
    assert set(counts) == {2, 4}
    assert 0.3 < counts.count(2) / len(counts) < 0.7


def test_eval_loop_counts_sweep_and_default():
    model = make_config(loop_counts=[2, 4], eval_loop_counts=[3, 5]).build()
    model.init_weights(max_seq_len=8)
    assert model.eval_loop_counts == [3, 5]
    model.eval()
    calls = count_block_calls(model, "1")
    model(torch.tensor([[1, 2, 3, 4]]))
    assert len(calls) == 5

    model = make_config(loop_counts=[2, 4]).build()
    model.init_weights(max_seq_len=8)
    assert model.eval_loop_counts == [2, 4]
    model.train()
    calls = count_block_calls(model, "1")
    model(torch.tensor([[1, 2, 3, 4]]))
    assert len(calls) == 4


def test_training_rejects_unconfigured_loop_count():
    model = make_config(loop_counts=[2, 4]).build()
    model.init_weights(max_seq_len=8)
    inputs, labels = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]])
    for num_loops in (0, -1, 3):
        with pytest.raises(ValueError):
            model(inputs, labels=labels, num_loops=num_loops)
    model.eval()
    model(inputs, labels=labels, num_loops=3)


def test_loop_with_mtp():
    model = make_config(loop_counts=[2, 3], mtp=MTPConfig(num_layers=1)).build()
    model.init_weights(max_seq_len=8)
    inputs, labels = torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[2, 3, 4, 5, 6]])
    output = model(inputs, labels=labels, num_loops=2)
    assert torch.isfinite(output.loss)
    metrics = model.compute_auxiliary_metrics()
    assert "MTP loss" in metrics
    output.loss.backward()
    for name, parameter in model.named_parameters():
        if name.startswith(("blocks.1.", "blocks.2.")):
            assert parameter.grad is not None
            assert parameter.grad.abs().sum() > 0


def test_sigmoid_gate_zero_blocks_loop_updates():
    model = make_config(loop_counts=[2, 5], residual_gate=SigmoidResidualGateConfig()).build()
    model.init_weights(max_seq_len=8)
    model.eval()
    torch.nn.init.constant_(model.loop_residual_gate.weight, -60.0)
    inputs = torch.tensor([[1, 2, 3, 4, 5]])
    torch.testing.assert_close(model(inputs, num_loops=2), model(inputs, num_loops=5))


def test_sigmoid_gate_near_one_matches_ungated():
    gated = make_config(loop_counts=[3], residual_gate=SigmoidResidualGateConfig()).build()
    ungated = make_config(loop_counts=[3]).build()
    gated.init_weights(max_seq_len=8)
    ungated.init_weights(max_seq_len=8)
    gated_state = gated.state_dict()
    for name, param in ungated.state_dict().items():
        torch.testing.assert_close(gated_state[name], param)
    torch.nn.init.constant_(gated.loop_residual_gate.weight, 60.0)
    gated.eval()
    ungated.eval()
    inputs = torch.tensor([[1, 2, 3, 4, 5]])
    for num_loops in (1, 2, 3):
        torch.testing.assert_close(
            gated(inputs, num_loops=num_loops),
            ungated(inputs, num_loops=num_loops),
            atol=1e-5,
            rtol=1e-4,
        )


def test_infiloop_gate_applies_each_iteration_and_trains():
    model = make_config(loop_counts=[2, 3], residual_gate=InfiLoopResidualGateConfig()).build()
    model.init_weights(max_seq_len=8)
    gate = model.loop_residual_gate
    calls = []
    original_step = gate.step

    def counting_step(h_prev, h_body):
        calls.append(True)
        return original_step(h_prev, h_body)

    gate.step = counting_step  # type: ignore[method-assign]
    inputs, labels = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]])
    model(inputs, labels=labels, num_loops=2)
    assert len(calls) == 2
    calls.clear()
    model.eval()
    model(inputs, num_loops=3)
    assert len(calls) == 3

    model.train()
    output = model(inputs, labels=labels, num_loops=3)
    output.loss.backward()
    for parameter in gate.parameters():
        assert parameter.grad is not None
        assert parameter.grad.abs().sum() > 0


@pytest.mark.parametrize("residual_gate", [None, DynamicSigmoidResidualGateConfig(rank=3)])
def test_config_counts_serialization_and_checkpoint(residual_gate):
    config = make_config(
        loop_counts=[2, 4], mtp=MTPConfig(num_layers=1), residual_gate=residual_gate
    )
    config.loop.loop_block = deepcopy(config.block)
    config.loop.loop_block.feed_forward.hidden_size = 48
    restored_config = TransformerConfig.from_dict(config.as_config_dict())
    assert restored_config == config
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"), max_seq_len=8)
    if isinstance(residual_gate, DynamicSigmoidResidualGateConfig):
        torch.nn.init.normal_(model.loop_residual_gate.up_weight, std=0.1)
    assert config.num_params == config.num_active_params == model.num_params
    assert model.num_params == sum(p.numel() for p in model.parameters())
    restored = restored_config.build()
    restored.load_state_dict(model.state_dict())
    inputs, labels = torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]])
    torch.testing.assert_close(
        model(inputs, labels=labels, num_loops=2).loss,
        restored(inputs, labels=labels, num_loops=2).loss,
    )


@pytest.mark.parametrize("mode", ["full", "selected_blocks", "selected_ops"])
@pytest.mark.parametrize("residual_gate", [None, DynamicSigmoidResidualGateConfig(rank=3)])
def test_activation_checkpointing(mode, residual_gate):
    model = make_config(loop_counts=[2], residual_gate=residual_gate).build()
    model.init_weights(max_seq_len=8)
    checkpointed = deepcopy(model)
    checkpointed.apply_activation_checkpointing(
        TransformerActivationCheckpointingMode(mode),
        block_interval=2,
    )
    inputs, labels = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]])
    expected = model(inputs, labels=labels, num_loops=2)
    actual = checkpointed(inputs, labels=labels, num_loops=2)
    torch.testing.assert_close(actual.loss, expected.loss)
    expected.loss.backward()
    actual.loss.backward()
    for p, q in zip(model.parameters(), checkpointed.parameters(), strict=False):
        torch.testing.assert_close(p.grad, q.grad)


@pytest.mark.parametrize("residual_gate", [None, DynamicSigmoidResidualGateConfig(rank=3)])
def test_compiled_blocks_across_loop_counts(residual_gate):
    model = make_config(loop_counts=[2, 3], residual_gate=residual_gate).build()
    model.init_weights(max_seq_len=8)
    reference = deepcopy(model)
    for key in list(model.blocks.keys()):
        model.blocks[key] = torch.compile(model.blocks[key], backend="eager", fullgraph=True)
    inputs, labels = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]])
    for num_loops in (2, 3):
        torch.testing.assert_close(
            model(inputs, labels=labels, num_loops=num_loops).loss,
            reference(inputs, labels=labels, num_loops=num_loops).loss,
        )


RESIDUAL_GATES = [
    pytest.param(None, id="none"),
    pytest.param(SigmoidResidualGateConfig(), id="sigmoid"),
    pytest.param(InfiLoopResidualGateConfig(), id="infiloop"),
    pytest.param(DynamicSigmoidResidualGateConfig(), id="dynamic_sigmoid"),
]


def test_dynamic_gate_initialization_is_reproducible_and_trains():
    config = make_config(loop_counts=[2], residual_gate=DynamicSigmoidResidualGateConfig(rank=3))
    first, second = config.build(init_device="meta"), config.build(init_device="meta")
    first.init_weights(device=torch.device("cpu"), max_seq_len=4)
    second.init_weights(device=torch.device("cpu"), max_seq_len=4)
    for name, parameter in first.loop_residual_gate.named_parameters():
        torch.testing.assert_close(
            parameter, dict(second.loop_residual_gate.named_parameters())[name]
        )
    assert first.loop_residual_gate.up_weight.count_nonzero() == 0
    assert first.loop_residual_gate.down_weight.count_nonzero() > 0
    inputs = torch.tensor([[1, 2, 3, 4]])
    first(inputs, labels=inputs, num_loops=2).loss.backward()
    assert first.loop_residual_gate.up_weight.grad.count_nonzero() > 0
    assert first.loop_residual_gate.bias.grad.count_nonzero() > 0


@pytest.mark.parametrize("residual_gate", RESIDUAL_GATES)
def test_looping_preserves_causality(residual_gate):
    model = make_config(loop_counts=[2, 3], residual_gate=residual_gate).build()
    model.init_weights(max_seq_len=8)
    inputs, labels = torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[2, 3, 4, 5, 6]])
    original = model(inputs, labels=labels, num_loops=3).logits
    inputs[0, 4] = 7
    changed = model(inputs, labels=labels, num_loops=3).logits
    torch.testing.assert_close(changed[:, :4], original[:, :4])


@pytest.mark.parametrize("residual_gate", RESIDUAL_GATES)
@pytest.mark.parametrize("num_loops", [1, 2, 4])
@pytest.mark.parametrize(("prelude", "coda"), [(0, 0), (1, 1)])
@pytest.mark.parametrize("left_padding", [False, True])
@torch.inference_mode()
def test_cached_loop_iterations_match_full_forward(
    num_loops, prelude, coda, left_padding, residual_gate
):
    model = make_config(
        loop_counts=[num_loops], prelude=prelude, coda=coda, residual_gate=residual_gate
    ).build()
    model.init_weights(max_seq_len=6)
    if isinstance(residual_gate, DynamicSigmoidResidualGateConfig):
        torch.nn.init.normal_(model.loop_residual_gate.up_weight, std=0.1)
    model.eval()
    inputs = torch.tensor([[1, 2, 3, 4, 5, 6], [5, 6, 7, 8, 9, 10]])
    pads = [2, 0] if left_padding else [0, 0]
    inputs[0, : pads[0]] = 0
    expected = [model(row[None, pad:]) for row, pad in zip(inputs, pads, strict=False)]
    checkpoint_keys = set(model.state_dict())
    for block in model.blocks.values():
        block.attention.init_kv_cache_manager(2, 6)

    start = 0
    for width in (3, 1, 2):
        end = start + width
        actual = model(
            inputs[:, start:end],
            cache_leftpad=torch.tensor(pads, dtype=torch.int32) if start == 0 else None,
        )
        for row, pad in enumerate(pads):
            valid_start = max(start, pad)
            torch.testing.assert_close(
                actual[row : row + 1, valid_start - start :],
                expected[row][:, valid_start - pad : end - pad],
                atol=1e-6,
                rtol=1e-5,
            )
        for block_key, block in model.blocks.items():
            cache = block.attention.kv_cache_manager
            iterations = (
                num_loops if prelude <= int(block_key) < prelude + model.loop.num_loop_blocks else 1
            )
            for loop_index in range(iterations):
                assert cache.get_loop_cache(loop_index).current_position() == end
        start = end
    assert set(model.state_dict()) == checkpoint_keys


@torch.inference_mode()
def test_cached_loop_iterations_preserve_causality_and_reset():
    model = make_config(loop_counts=[2, 3]).build()
    model.init_weights(max_seq_len=4)
    model.eval()
    inputs = torch.tensor([[1, 2, 3, 4]])
    for block in model.blocks.values():
        block.attention.init_kv_cache_manager(1, 4)
    original = model(inputs, num_loops=2)
    with pytest.raises(ValueError, match="Reset the KV cache"):
        model(inputs[:, :1], num_loops=3)
    for block in model.blocks.values():
        block.attention.kv_cache_manager.reset(1, 4)
    inputs[0, -1] = 7
    changed = model(inputs, num_loops=2)
    torch.testing.assert_close(changed[:, :-1], original[:, :-1])
    for block in model.blocks.values():
        block.attention.kv_cache_manager.reset(1, 4)
    model(inputs, num_loops=3)


@torch.inference_mode()
def test_looped_generation_cache_lifecycle():
    module = TransformerGenerationModule(
        make_config(loop_counts=[2, 3]).build(init_device="meta"),
        GenerationConfig(
            pad_token_id=0, eos_token_id=31, max_new_tokens=3, do_sample=False, use_cache=True
        ),
        device=torch.device("cpu"),
    )
    module.model.eval()
    # Reuse the cache, then change both batch size and required capacity.
    input_batches = (
        torch.tensor([[1, 2, 3]]),
        torch.tensor([[1, 2, 3]]),
        torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
    )
    cached_outputs = [
        module.generate_batch(inputs, return_logits=True, return_logprobs=True, log_timing=False)
        for inputs in input_batches
    ]
    for inputs, cached in zip(input_batches, cached_outputs, strict=False):
        uncached = module.generate_batch(
            inputs, use_cache=False, return_logits=True, return_logprobs=True, log_timing=False
        )
        for actual, expected in zip(cached, uncached, strict=False):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        assert not any(isinstance(child, KVCacheManager) for child in module.model.modules())


@pytest.mark.parametrize(
    "options",
    [
        {"loop_counts": []},
        {"loop_counts": [0]},
        {"loop_counts": [2, 2]},
        {"loop_counts": [2, 2.5]},
        {"loop_counts": [2], "num_prelude_blocks": -1},
        {"loop_counts": [2], "num_loop_blocks": 0},
        {"loop_counts": [2], "num_coda_blocks": -1},
        {"loop_counts": [2], "loop_count_weights": [1.0, 2.0]},
        {"loop_counts": [2], "loop_count_weights": [-1.0]},
        {"loop_counts": [2], "loop_count_weights": [0.0]},
        {"loop_counts": [2], "eval_loop_counts": [0]},
    ],
)
def test_invalid_loop_config(options):
    with pytest.raises(OLMoConfigurationError):
        LoopConfig(**options)


def test_invalid_transformer_loop_config():
    config = make_config(prelude=1, looped=1, coda=1)
    config.n_layers = 4
    with pytest.raises(OLMoConfigurationError):
        config._validate()

    config = make_config()
    config.engram = MagicMock()
    with pytest.raises(OLMoConfigurationError):
        config._validate()

    config = make_config()
    config.loop.loop_block = deepcopy(config.block)
    config.loop.loop_block.name = TransformerBlockType.normalized
    with pytest.raises(OLMoConfigurationError):
        config._validate()

    with pytest.raises(OLMoConfigurationError):
        TransformerConfig.llama_like(
            d_model=16,
            vocab_size=32,
            n_layers=3,
            n_heads=2,
            feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
            loop=LoopConfig(loop_counts=[2]),
        )


@pytest.mark.parametrize("method", ["apply_pp", "apply_tp", "apply_cp"])
def test_unsupported_parallelism_is_rejected(method):
    with pytest.raises(NotImplementedError, match="Looped"):
        getattr(make_config().build(), method)(MagicMock())


def test_pipeline_split_rejects_loop_before_building_stages():
    from lobotomy.train.train_module.transformer.config import (
        TransformerPipelineParallelConfig,
    )

    config = TransformerPipelineParallelConfig(degree=1, split_points=[1])
    mesh = MagicMock()
    with pytest.raises(NotImplementedError, match="Looped"):
        config.split_model(make_config().build(), pp_mesh=mesh, device=torch.device("cpu"))
    mesh.get_local_rank.assert_not_called()


def test_num_flops_scale_with_expected_loop_count():
    config = make_config(loop_counts=[2, 4], prelude=1, looped=1, coda=1)
    model = config.build()
    one_loop = make_config(loop_counts=[1], prelude=1, looped=1, coda=1).build()
    loop_flops = model.blocks["1"].num_flops_per_token(8)
    assert model.num_flops_per_token(8) == one_loop.num_flops_per_token(8) + 2 * loop_flops


def run_looped_with_fsdp():
    device = get_default_device()
    config = make_config(loop_counts=[2, 3])
    reference = config.build()
    reference.init_weights(device=device, max_seq_len=4)
    sharded = config.build(init_device="meta")
    sharded.apply_fsdp()
    sharded.init_weights(device=device, max_seq_len=4)
    inputs = torch.tensor([[1, 2, 3, 4]], device=device)
    labels = torch.tensor([[2, 3, 4, 5]], device=device)
    for num_loops in (2, 3):
        expected = reference(inputs, labels=labels, num_loops=num_loops)
        actual = sharded(inputs, labels=labels, num_loops=num_loops)
        torch.testing.assert_close(actual.loss, expected.loss)
        expected.loss.backward()
        actual.loss.backward()
        for p, q in zip(sharded.parameters(), reference.parameters(), strict=False):
            torch.testing.assert_close(p.grad.full_tensor(), q.grad, atol=1e-6, rtol=1e-4)
        reference.zero_grad()
        sharded.zero_grad()


@requires_multi_gpu
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_looped_with_fsdp():
    run_distributed_test(run_looped_with_fsdp, backend="nccl", start_method="spawn")


@pytest.mark.parametrize("weights", [None, [0.2, 0.8]])
def test_loop_sampling_uses_cpu_generator_with_other_default_device(weights):
    model = make_config().build(init_device="meta")
    model.loop.loop_count_weights = weights
    generator = torch.Generator().manual_seed(9)
    expected = [model.sample_num_loops(generator) for _ in range(10)]
    generator.manual_seed(9)
    with torch.device("meta"):
        actual = [model.sample_num_loops(generator) for _ in range(10)]
    assert actual == expected
