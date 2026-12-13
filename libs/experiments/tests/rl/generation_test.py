from unittest.mock import MagicMock

import pytest
import torch

from lobotomy.experiments.rl import OPDTrainModuleConfig
from lobotomy.modeling.generate import GenerationConfig
from lobotomy.modeling.nn.attention import (
    AttentionBackendName,
    FlexAttentionBackend,
    SlidingWindowAttentionConfig,
)
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import AttentionResidualConfig, TransformerConfig
from lobotomy.modeling.testing import GPU_MARKS
from lobotomy.modeling.testing.flex import flex_math_backend  # noqa: F401
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import AdamWConfig

from .opd_test import Tokenizer


@pytest.mark.parametrize("backend_name", ["torch", "flex"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=GPU_MARKS)])
@pytest.mark.parametrize("depth_attention", [False, True])
def test_batched_cached_rollouts_and_backward(request, backend_name, device, depth_attention):
    if device == "cpu" and backend_name == "flex":
        request.getfixturevalue("flex_math_backend")
    config = TransformerConfig.llama_like(
        d_model=32,
        vocab_size=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8 if device == "cpu" else 32,
        feed_forward=FeedForwardConfig(hidden_size=64, bias=False),
        attn_backend=AttentionBackendName(backend_name),
        dtype=DType.bfloat16 if device == "cuda" else DType.float32,
        sliding_window=SlidingWindowAttentionConfig(
            pattern=[4, -1], force_full_attention_on_first_layer=False
        ),
        attention_residual=AttentionResidualConfig(block_size=1) if depth_attention else None,
    )
    assert not isinstance(config.block, dict)
    config.block.sequence_mixer.use_attention_sink = True
    student, teacher = (config.build(init_device="meta") for _ in range(2))
    for model in (student, teacher):
        if device == "cpu" and backend_name == "flex":
            # Model builders select Torch on CPU. Explicitly exercise real Flex
            # math/autograd rather than letting that fallback hide cache errors.
            for block in model.blocks.values():
                previous = block.attention.backend
                block.attention.backend = FlexAttentionBackend(
                    head_dim=previous.head_dim,
                    n_heads=previous.n_heads,
                    n_kv_heads=previous.n_kv_heads,
                    window_size=previous.window_size,
                )
        model.init_weights(device=torch.device(device), max_seq_len=12)
    module = OPDTrainModuleConfig(
        optim=AdamWConfig(lr=1e-3),
        max_sequence_length=12,
        microbatch_size=1,
        generation_batch_size=3,
        generation=GenerationConfig(
            pad_token_id=0, eos_token_id=1, max_new_tokens=3, temperature=0.8, use_cache=True
        ),
    ).build(student, teacher_model=teacher, tokenizer=Tokenizer(), device=torch.device(device))
    module._trainer = MagicMock()
    forwards = []
    hook = student.register_forward_pre_hook(lambda _, args: forwards.append(tuple(args[0].shape)))
    original = module._generator.generate_batch_with_stats
    generated = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        generated.append(result)
        return result

    module._generator.generate_batch_with_stats = capture
    prompts = [[2, 3, 4], [5], [6, 7]]
    rollout = module.collect_rollouts({"prompts": [{"input_ids": p} for p in prompts]})
    hook.remove()
    assert len(generated) == 1
    assert forwards[0] == (3, 3)
    tokens, logprobs, _ = generated[0]
    # Each decode step forwards one token per still-running sequence, and the batch
    # shrinks as sequences reach a stop token rather than padding them out. Nothing
    # else runs the policy during a rollout, so these are all of its forwards.
    assert len(forwards) == tokens.shape[1]
    assert all(shape[1] == 1 and 0 < shape[0] <= 3 for shape in forwards[1:])
    assert all(block.attention.kv_cache_manager is None for block in student.blocks.values())
    reference_config = config.copy()
    assert not isinstance(reference_config.block, dict)
    reference_config.block.sequence_mixer.backend = AttentionBackendName.torch
    reference = reference_config.build(init_device="meta")
    reference.init_weights(device=torch.device(device), max_seq_len=12)
    reference.float()
    reference.load_state_dict(student.state_dict())
    reference.eval()
    eos = module.config.generation.eos_token_id
    temperature = module.config.generation.temperature
    with torch.no_grad(), module._autocast():
        for row, prompt in enumerate(prompts):
            stops = (tokens[row] == eos).nonzero().flatten().tolist()
            # A sequence that stopped is not decoded again, so its later positions keep
            # the zero the statistics buffer was allocated with.
            steps = tokens.shape[1] if not stops else stops[0] + 1
            assert not logprobs[row, steps:].any()
            for pos in range(steps):
                ids = torch.tensor([prompt + tokens[row, :pos].tolist()], device=device)
                # The reported statistic must be the policy's own tempered distribution
                # for this position, which is what the importance ratio consumes.
                expected = (reference(ids)[:, -1].float() / temperature).log_softmax(-1)
                torch.testing.assert_close(
                    logprobs[row, pos],
                    expected[0, tokens[row, pos]],
                    atol=2e-2 if device == "cuda" else 2e-6,
                    rtol=2e-2 if device == "cuda" else 2e-5,
                )
    assert all(value >= 0 for value in module.rollout_timings.values())
    module.train_batch({"rollout": rollout})
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in student.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    # Reuse the same compiled functions across changing context lengths and
    # inference/backward transitions, as a real OPD run does.
    for prompt in ([2, 3, 4, 5], [2, 3]):
        module.zero_grads()
        rollout = module.collect_rollouts({"prompts": [{"input_ids": prompt}]})
        module.train_batch({"rollout": rollout})


def test_heterogeneous_flex_opd_reuses_graphs_across_random_contexts(request):
    compile_counters = request.getfixturevalue("flex_math_backend")
    models = []
    for width, heads, kv_heads in ((32, 4, 2), (48, 6, 2)):
        config = TransformerConfig.llama_like(
            d_model=width,
            vocab_size=32,
            n_layers=2,
            n_heads=heads,
            n_kv_heads=kv_heads,
            head_dim=8,
            feed_forward=FeedForwardConfig(hidden_size=64, bias=False),
            attn_backend=AttentionBackendName.torch,
            sliding_window=SlidingWindowAttentionConfig(
                pattern=[4, -1], force_full_attention_on_first_layer=False
            ),
        )
        assert not isinstance(config.block, dict)
        config.block.sequence_mixer.use_attention_sink = True
        model = config.build(init_device="meta")
        for block in model.blocks.values():
            previous = block.attention.backend
            block.attention.backend = FlexAttentionBackend(
                head_dim=8, n_heads=heads, n_kv_heads=kv_heads, window_size=previous.window_size
            )
        model.init_weights(device=torch.device("cpu"), max_seq_len=280)
        models.append(model)
    module = OPDTrainModuleConfig(
        optim=AdamWConfig(lr=1e-3),
        max_sequence_length=280,
        microbatch_size=1,
        generation_batch_size=3,
        generation=GenerationConfig(
            pad_token_id=0, eos_token_id=1, max_new_tokens=2, temperature=0.8, use_cache=True
        ),
    ).build(models[0], teacher_model=models[1], tokenizer=Tokenizer(), device=torch.device("cpu"))
    module._trainer = MagicMock()
    counts = []
    for _repeat in range(2):
        torch.manual_seed(42)
        for length in (3, 130, 257, 193, 129, 65, 4, 135, 260, 131):
            module.zero_grads()
            prompts = [[2 + i % 30 for i in range(n)] for n in (length, max(1, length // 2), 1)]
            rollout = module.collect_rollouts({"prompts": [{"input_ids": p} for p in prompts]})
            module.train_batch({"rollout": rollout})
        counts.append(sum(counter.frame_count for counter in compile_counters))
    # One program per compiled kernel and execution context (inference, no-grad scoring,
    # backward); the point is that both models compiled and then stopped recompiling.
    assert len(compile_counters) >= 8
    assert all(counter.frame_count <= 4 for counter in compile_counters)
    assert counts[0] == counts[1], "warmed-up contexts must reuse their compiled graphs"
