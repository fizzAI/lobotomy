from copy import deepcopy
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import (
    MTPConfig,
    TransformerActivationCheckpointingMode,
    TransformerConfig,
)
from lobotomy.modeling.testing import requires_multi_gpu, run_distributed_test
from lobotomy.runtime.device import get_default_device


def make_config(depth=1, **kwargs):
    return TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        mtp=MTPConfig(num_layers=depth),
        **kwargs,
    )


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("embedding_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
def test_mtp_projection_dtype_and_gradients(autocast, embedding_dtype, compiled):
    """Avoid an FP32 fusion buffer under autocast while preserving outputs and gradients."""
    model = make_config().build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    module = model.mtp_modules["0"]
    module.block = torch.nn.Identity()
    reference = deepcopy(module)
    hidden = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    embeddings = torch.randn(2, 5, 16, dtype=embedding_dtype, requires_grad=True)
    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_embeddings = embeddings.detach().clone().requires_grad_()
    projection_inputs = []
    handle = module.proj.register_forward_pre_hook(
        lambda _, args: projection_inputs.append(args[0].dtype)
    )
    forward = torch.compile(module, backend="eager", fullgraph=True) if compiled else module
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        actual = forward(hidden, embeddings)
        combined = torch.cat(
            (reference.hidden_norm(ref_hidden), reference.embedding_norm(ref_embeddings)), dim=-1
        )
        expected = reference.proj(combined.to(reference.proj.weight.dtype))
    handle.remove()
    assert projection_inputs == [torch.bfloat16 if autocast else torch.float32]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    for actual_grad, expected_grad in [
        (hidden.grad, ref_hidden.grad),
        (embeddings.grad, ref_embeddings.grad),
        *[
            (p.grad, q.grad)
            for p, q in zip(module.parameters(), reference.parameters(), strict=False)
        ],
    ]:
        torch.testing.assert_close(actual_grad, expected_grad)


def reference_loss(model, inputs, labels, reduction, divisor=None, ignore_index=-100):
    h = model.embeddings(inputs)
    for block in model.blocks.values():
        h = block(h)
    main_logits = model.lm_head(h)
    main_loss = F.cross_entropy(
        main_logits.flatten(0, 1),
        labels.flatten(),
        ignore_index=ignore_index,
        reduction="none",
    ).view_as(labels)
    auxiliary = torch.zeros_like(main_loss)
    for depth, module in enumerate(model.mtp_modules.values(), 1):
        # A shorter causal sequence is an independent reference for tail padding.
        length = inputs.shape[1] - depth
        if length <= 0:
            break
        h = h[:, :length]
        embeddings = model.embeddings(inputs[:, depth:])
        combined = torch.cat((module.hidden_norm(h), module.embedding_norm(embeddings)), -1)
        h = module.block(F.linear(combined, module.proj.weight))
        logits = model.lm_head(h)
        loss = F.cross_entropy(
            logits.flatten(0, 1),
            labels[:, depth:].flatten(),
            ignore_index=ignore_index,
            reduction="none",
        ).view(inputs.shape[0], length)
        auxiliary[:, :length] += loss
    auxiliary = auxiliary * model.mtp.loss_weight / model.mtp.num_layers
    if reduction != "none":
        main_loss, auxiliary = main_loss.sum(), auxiliary.sum()
        if reduction == "mean":
            denominator = (labels != ignore_index).sum().clamp_min(1)
            main_loss, auxiliary = main_loss / denominator, auxiliary / denominator
    if divisor is not None:
        main_loss, auxiliary = main_loss / divisor, auxiliary / divisor
    return main_loss + auxiliary, main_loss, auxiliary


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize(("reduction", "divisor"), [("mean", None), ("sum", 11.0), ("none", 2.0)])
def test_loss_alignment_and_gradients(depth, reduction, divisor):
    model = make_config(depth).build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    inputs = torch.tensor([[1, 2, 3, 4, 5], [7, 8, 9, 10, 11]])
    labels = torch.tensor([[2, 3, -1, 5, 6], [8, 9, 10, 11, -1]])
    expected, main, auxiliary = reference_loss(model, inputs, labels, reduction, divisor, -1)
    output = model(
        inputs,
        labels=labels,
        ignore_index=-1,
        loss_reduction=reduction,
        loss_div_factor=divisor,
        return_logits=True,
    )
    torch.testing.assert_close(output.loss, expected)
    torch.testing.assert_close(output.ce_loss, main.detach())
    expected_grads = torch.autograd.grad(expected.sum(), tuple(model.parameters()))
    output.loss.sum().backward()
    for parameter, expected_grad in zip(model.parameters(), expected_grads, strict=False):
        torch.testing.assert_close(parameter.grad, expected_grad, atol=1e-6, rtol=1e-4)
    assert model.embeddings.weight.grad.abs().sum() > 0
    if reduction != "none":
        metrics = model.compute_auxiliary_metrics()
        torch.testing.assert_close(metrics["MTP loss"][0], auxiliary.detach())
        assert model.compute_auxiliary_metrics() == {}


@pytest.mark.parametrize("tied", [False, True])
def test_config_counts_serialization_and_checkpoint(tied):
    config = make_config(2, tie_word_embeddings=tied)
    config.mtp.block = deepcopy(config.block)
    config.mtp.block.feed_forward.hidden_size = 48
    restored_config = TransformerConfig.from_dict(config.as_config_dict())
    assert restored_config == config
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    assert config.num_params == config.num_active_params == model.num_params
    assert model.num_params == sum(p.numel() for p in model.parameters())
    assert not any(
        "embeddings" in name or "lm_head" in name for name in model.mtp_modules.state_dict()
    )
    restored = restored_config.build()
    restored.load_state_dict(model.state_dict())
    inputs, labels = torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]])
    torch.testing.assert_close(
        model(inputs, labels=labels).loss, restored(inputs, labels=labels).loss
    )
    if tied:
        assert model.lm_head.w_out.weight is model.embeddings.weight


def test_inference_and_eval_skip_mtp():
    model = make_config().build()
    model.init_weights()
    inputs, labels = torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]])
    calls = []
    handle = model.mtp_modules["0"].register_forward_hook(lambda *args: calls.append(True))
    training_logits = model(inputs)
    assert calls == []
    model.eval()
    output = model(inputs, labels=labels)
    assert calls == []
    torch.testing.assert_close(output.loss, output.ce_loss)
    torch.testing.assert_close(output.logits, training_logits)
    model(inputs, labels=labels, compute_mtp=True)
    assert calls == [True]
    handle.remove()


@pytest.mark.parametrize("length", [1, 2])
def test_depths_beyond_sequence_and_ignored_targets_are_finite(length):
    model = make_config(3).build()
    model.init_weights()
    inputs = torch.ones((2, length), dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    output = model(inputs, labels=labels, loss_reduction="sum")
    assert output.loss.item() == 0
    output.loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("mode", ["full", "selected_blocks", "selected_ops"])
def test_activation_checkpointing(mode):
    model = make_config(2).build()
    model.init_weights(max_seq_len=4)
    checkpointed = deepcopy(model)
    checkpointed.apply_activation_checkpointing(
        TransformerActivationCheckpointingMode(mode),
        block_interval=2,
    )
    inputs, labels = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 3, 4, 5]])
    expected, actual = model(inputs, labels=labels), checkpointed(inputs, labels=labels)
    torch.testing.assert_close(actual.loss, expected.loss)
    expected.loss.backward()
    actual.loss.backward()
    for p, q in zip(model.parameters(), checkpointed.parameters(), strict=False):
        torch.testing.assert_close(p.grad, q.grad)


def test_packed_document_targets_do_not_cross_boundaries():
    model = make_config(2).build()
    model.init_weights()
    inputs = torch.tensor([[1, 2, 3, 4, 5, 6]])
    labels = torch.tensor([[2, 3, 4, 5, 6, 7]])
    # Isolate shifting/masking from the GPU-only variable-length attention backend.
    for module in model.mtp_modules.values():
        module.block.forward = MagicMock(side_effect=lambda h, **kwargs: h)
    captured = []
    handle = model.lm_head.register_forward_pre_hook(
        lambda module, args, kwargs: captured.append(kwargs["labels"].clone()),
        with_kwargs=True,
    )
    kwargs = {"ignore_index": -100, "loss_reduction": "sum", "logits_to_keep": 0}
    model._mtp_loss(
        torch.randn(1, 6, 16), inputs, labels, {"cu_doc_lens": torch.tensor([0, 3, 6])}, kwargs
    )
    handle.remove()
    assert captured[0].tolist() == [[3, -100, -100, 6, -100, -100]]
    assert captured[1].tolist() == [[-100] * 6]


@pytest.mark.parametrize(
    "options",
    [
        {"num_layers": 0},
        {"num_layers": 1.5},
        {"loss_weight": -1},
        {"loss_weight": float("nan")},
        {"norm_eps": 0},
    ],
)
def test_invalid_mtp_config(options):
    with pytest.raises(OLMoConfigurationError):
        MTPConfig(**options)


@pytest.mark.parametrize("method", ["apply_pp", "apply_tp", "apply_cp"])
def test_unsupported_parallelism_is_rejected(method):
    with pytest.raises(NotImplementedError, match="MTP"):
        getattr(make_config().build(), method)(MagicMock())


def test_moe_parameter_counts_and_metrics_include_mtp():
    from lobotomy.modeling.metrics import ReduceType

    config = TransformerConfig.llama_like_moe(
        d_model=16,
        vocab_size=32,
        n_layers=2,
        n_heads=2,
        num_experts=4,
        top_k=2,
        expert_hidden_size=32,
        mtp=MTPConfig(),
    )
    model = config.build(init_device="meta")
    assert config.num_params == model.num_params
    assert config.num_active_params < config.num_params
    for block in model._all_blocks():
        block.compute_metrics = MagicMock(
            return_value={"test metric": (torch.tensor(1.0), ReduceType.sum)}
        )
    model._mtp_metrics["MTP loss"] = torch.tensor(0.3)
    metrics = model.compute_auxiliary_metrics()
    assert metrics["test metric"][0].item() == 3
    assert metrics["block 02/test metric"][0].item() == 1
    assert metrics["MTP loss"][0].item() == pytest.approx(0.3)


def test_pipeline_split_rejects_mtp_before_building_stages():
    from lobotomy.train.train_module.transformer.config import (
        TransformerPipelineParallelConfig,
    )

    config = TransformerPipelineParallelConfig(degree=1, split_points=[1])
    mesh = MagicMock()
    with pytest.raises(NotImplementedError, match="MTP"):
        config.split_model(make_config().build(), pp_mesh=mesh, device=torch.device("cpu"))
    mesh.get_local_rank.assert_not_called()


def test_mtp_preserves_causality():
    model = make_config(2).build()
    model.init_weights()
    inputs, labels = torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[2, 3, 4, 5, 6]])
    logits = []
    handle = model.lm_head.register_forward_hook(
        lambda module, args, output: logits.append(output.logits.detach().clone())
    )
    # Capture logits from every head call without changing the MTP objective.
    original = model.lm_head.forward
    model.lm_head.forward = lambda *args, **kwargs: original(
        *args, **dict(kwargs, return_logits=True)
    )
    model(inputs, labels=labels)
    inputs[0, 4] = 7
    model(inputs, labels=labels)
    handle.remove()
    for depth in range(3):
        torch.testing.assert_close(logits[depth][:, : 4 - depth], logits[3 + depth][:, : 4 - depth])


def run_mtp_with_fsdp():
    device = get_default_device()
    config = make_config(2, tie_word_embeddings=True)
    reference = config.build()
    reference.init_weights(device=device, max_seq_len=4)
    sharded = config.build(init_device="meta")
    sharded.apply_fsdp()
    sharded.init_weights(device=device, max_seq_len=4)
    assert sharded.embeddings.weight is sharded.lm_head.w_out.weight
    inputs = torch.tensor([[1, 2, 3, 4]], device=device)
    labels = torch.tensor([[2, 3, 4, 5]], device=device)
    expected, actual = reference(inputs, labels=labels), sharded(inputs, labels=labels)
    torch.testing.assert_close(actual.loss, expected.loss)
    expected.loss.backward()
    actual.loss.backward()
    for p, q in zip(sharded.parameters(), reference.parameters(), strict=False):
        torch.testing.assert_close(p.grad.full_tensor(), q.grad, atol=1e-6, rtol=1e-4)


@requires_multi_gpu
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_mtp_with_fsdp():
    run_distributed_test(run_mtp_with_fsdp, backend="nccl", start_method="spawn")
