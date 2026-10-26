"""FlexAttention forward/gradient parity and Fizz configuration coverage."""

from importlib import import_module
from itertools import product
from unittest.mock import Mock

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from lobotomy.modeling.nn.attention import (
    AttentionBackendName,
    FlexAttentionBackend,
    FlexFlashAttentionBackend,
    SlidingWindowAttentionConfig,
    TorchAttentionBackend,
)
from lobotomy.modeling.nn.attention import backend as backend_module
from lobotomy.modeling.nn.rope import HoPEConfig
from lobotomy.modeling.nn.transformer import (
    AttentionResidualConfig,
    MTPConfig,
    TransformerConfig,
)
from lobotomy.modeling.testing import GPU_MARKS
from lobotomy.modeling.testing.flex import flex_math_backend  # noqa: F401
from lobotomy.cli.scripts.fizz.fizz_training.cli import get_parser
from lobotomy.cli.scripts.fizz.fizz_training.config import build_config


@pytest.mark.parametrize("heads,kv_heads", [(4, 1), (4, 2), (4, 4), (6, 2), (28, 7)])
@pytest.mark.parametrize("window_size", [(-1, -1), (0, 0), (3, 0)])
@pytest.mark.parametrize("sinks", [False, True])
def test_flex_attention_math_gradients(flex_math_backend, heads, kv_heads, window_size, sinks):
    torch.manual_seed(0)
    inputs = [
        torch.randn(2, 9, n_heads, 8, requires_grad=True) for n_heads in (heads, kv_heads, kv_heads)
    ]
    kwargs = {
        "head_dim": 8,
        "n_heads": heads,
        "n_kv_heads": kv_heads,
        "window_size": window_size,
        "scale": 0.7,
    }
    flex, reference = FlexAttentionBackend(**kwargs), TorchAttentionBackend(**kwargs)
    sink = torch.linspace(-3, 3, heads, requires_grad=True) if sinks else None
    flex._compiled_attention = Mock(wraps=flex._compiled_attention)
    actual = flex(tuple(inputs), sink_bias=sink)
    if (heads, kv_heads) == (28, 7):
        kernel_q, kernel_k, kernel_v = flex._compiled_attention.call_args.args[:3]
        assert kernel_q.shape[:2] == (14, 4)
        assert kernel_k.shape[:2] == kernel_v.shape[:2] == (14, 1)
        assert kernel_k.numel() == inputs[1].numel()
        assert kernel_v.numel() == inputs[2].numel()
    expected = reference(tuple(inputs), sink_bias=sink)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    params = [*inputs, *([sink] if sink is not None else [])]
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, params, grad)
    expected_grads = torch.autograd.grad(expected, params, grad)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=2e-6)


def test_flex_sink_extremes(flex_math_backend):
    flex = FlexAttentionBackend(head_dim=8, n_heads=3)
    inputs = [torch.randn(1, 5, 3, 8, requires_grad=True) for _ in range(3)]
    sink = torch.tensor([-10_000.0, 0.0, 10_000.0], requires_grad=True)
    actual = flex(tuple(inputs), sink_bias=sink)
    expected = TorchAttentionBackend(head_dim=8, n_heads=3)(tuple(inputs), sink_bias=sink)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    actual.sum().backward()
    for tensor in [*inputs, sink]:
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize("native_isolation", [True, False])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=GPU_MARKS)])
def test_flex_different_programs_do_not_share_recompile_budget(
    request, monkeypatch, native_isolation, device
):
    """Student/teacher and layer-specific masks must not exhaust one shared cache."""
    if device == "cpu":
        request.getfixturevalue("flex_math_backend")
    elif not native_isolation:
        pytest.skip("Code-object compatibility is covered on CPU")
    if native_isolation and not backend_module._FLEX_NATIVE_ISOLATION:
        pytest.skip("This PyTorch version uses code-object isolation")
    monkeypatch.setattr(backend_module, "_FLEX_NATIVE_ISOLATION", native_isolation)
    limit = torch._dynamo.config.recompile_limit
    head_dim = 8 if device == "cpu" else 32
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    for (heads, kv_heads), window, sinks, mode in product(
        ((4, 2), (28, 7)), ((-1, -1), (2, 0)), (False, True), ("train", "score", "generate")
    ):
        backend = FlexAttentionBackend(
            head_dim=head_dim, n_heads=heads, n_kv_heads=kv_heads, window_size=window
        )
        reference = TorchAttentionBackend(
            head_dim=head_dim, n_heads=heads, n_kv_heads=kv_heads, window_size=window
        )
        ctx = (
            torch.enable_grad
            if mode == "train"
            else torch.no_grad if mode == "score" else torch.inference_mode
        )
        with ctx():
            inputs = tuple(
                torch.randn(
                    1, 7, n, head_dim, device=device, dtype=dtype, requires_grad=mode == "train"
                )
                for n in (heads, kv_heads, kv_heads)
            )
            sink = (
                torch.zeros(heads, device=device, requires_grad=mode == "train") if sinks else None
            )
            actual = backend(inputs, sink_bias=sink)
            expected = reference(inputs, sink_bias=sink)
            torch.testing.assert_close(
                actual,
                expected,
                atol=1e-2 if device == "cuda" else 2e-6,
                rtol=2e-2 if device == "cuda" else 2e-5,
            )
            if mode == "train":
                actual.sum().backward()
    assert torch._dynamo.config.recompile_limit == limit


@pytest.mark.parametrize("kwargs", [{"dropout_p": 0.1}, {"cu_doc_lens_q": torch.tensor([0, 4])}])
def test_flex_unsupported_execution(kwargs):
    if "dropout_p" in kwargs:
        with pytest.raises(RuntimeError, match="dropout"):
            FlexAttentionBackend(head_dim=8, n_heads=2, **kwargs)
    else:
        backend = FlexAttentionBackend(head_dim=8, n_heads=2)
        with pytest.raises(RuntimeError, match="shared Q/K"):
            backend(tuple(torch.randn(1, 4, 2, 8) for _ in range(3)), **kwargs)


@pytest.mark.parametrize("heads,kv_heads", [(4, 1), (6, 2), (28, 7)])
@pytest.mark.parametrize("window_size", [(-1, -1), (0, 0), (2, 0)])
@pytest.mark.parametrize("sinks", [False, True])
def test_flex_packed_document_gradients(flex_math_backend, heads, kv_heads, window_size, sinks):
    """Packed attention matches separately processed documents in outputs and gradients."""
    torch.manual_seed(0)
    inputs = [
        torch.randn(2, 9, count, 8, requires_grad=True) for count in (heads, kv_heads, kv_heads)
    ]
    sink = torch.linspace(-3, 3, heads, requires_grad=True) if sinks else None
    kwargs = {
        "head_dim": 8,
        "n_heads": heads,
        "n_kv_heads": kv_heads,
        "window_size": window_size,
        "scale": 0.7,
    }
    backend = FlexAttentionBackend(**kwargs)
    reference = TorchAttentionBackend(**kwargs)
    # Different layouts in each batch row, including a one-token document.
    lengths = [[3, 6], [1, 4, 4]]
    boundaries = torch.tensor([0, 3, 9, 10, 14, 18], dtype=torch.int32)
    actual = backend(tuple(inputs), cu_doc_lens=boundaries, max_doc_len=6, sink_bias=sink)
    rows = []
    for row, documents in enumerate(lengths):
        offset = 0
        outputs = []
        for length in documents:
            slices = tuple(x[row : row + 1, offset : offset + length] for x in inputs)
            outputs.append(reference(slices, sink_bias=sink))
            offset += length
        rows.append(torch.cat(outputs, dim=1))
    expected = torch.cat(rows, dim=0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    params = [*inputs, *([sink] if sink is not None else [])]
    grad = torch.randn_like(actual)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad)
    ):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=2e-6)


def test_flex_packed_masks_follow_changing_boundaries(flex_math_backend):
    """Changing a boundary tensor must not reuse a mask from a previous batch."""
    backend = FlexAttentionBackend(head_dim=8, n_heads=2)
    inputs = tuple(torch.randn(1, 8, 2, 8) for _ in range(3))
    boundaries = torch.tensor([0, 3, 8], dtype=torch.int32)
    before = backend(inputs, cu_doc_lens=boundaries)
    changed = tuple(x.clone() for x in inputs)
    for x in changed:
        x[:, :3] += 100
    isolated = backend(changed, cu_doc_lens=boundaries)
    torch.testing.assert_close(before[:, 3:], isolated[:, 3:])
    boundaries[1] = 5
    after = backend(inputs, cu_doc_lens=boundaries)
    reference = TorchAttentionBackend(head_dim=8, n_heads=2)
    expected = torch.cat(
        [reference(tuple(x[:, :5] for x in inputs)), reference(tuple(x[:, 5:] for x in inputs))],
        dim=1,
    )
    torch.testing.assert_close(after, expected)


@pytest.mark.parametrize("mtp", [False, True])
def test_flex_packed_model_loss_matches_separate_documents(flex_math_backend, mtp):
    """Attention and next-token/MTP loss match independent documents, excluding padding."""
    from lobotomy.data.utils import get_labels

    config = TransformerConfig.llama_like(
        d_model=32,
        vocab_size=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        hidden_size_multiple_of=32,
        qk_norm=True,
        attn_backend=AttentionBackendName.torch,
        sliding_window=SlidingWindowAttentionConfig(
            pattern=[4, -1], force_full_attention_on_first_layer=False
        ),
        tie_word_embeddings=True,
        mtp=MTPConfig(num_layers=2) if mtp else None,
    )
    config.block.sequence_mixer.use_attention_sink = True
    config.block.sequence_mixer.rope.hope = HoPEConfig(training_sequence_length=8)
    model, reference = config.build(), config.build()
    model.init_weights()
    reference.load_state_dict(model.state_dict())
    for block in model._all_blocks():
        previous = block.attention.backend
        block.attention.backend = FlexAttentionBackend(
            head_dim=previous.head_dim,
            n_heads=previous.n_heads,
            n_kv_heads=previous.n_kv_heads,
            window_size=previous.window_size,
        )
    batch = {
        "input_ids": torch.tensor([[1, 2, 0, 3, 4, 5, 0, 31, 31]]),
        "label_mask": torch.tensor([[True] * 7 + [False, False]]),
        "doc_lens": torch.tensor([[3, 4, 2]], dtype=torch.int32),
    }
    actual = model(
        batch["input_ids"],
        labels=get_labels(batch),
        doc_lens=batch["doc_lens"],
        max_doc_lens=[4],
        loss_reduction="sum",
    ).loss
    expected = sum(
        reference(
            (ids := batch["input_ids"][:, start:end]),
            labels=get_labels({"input_ids": ids}),
            loss_reduction="sum",
        ).loss
        for start, end in [(0, 3), (3, 7)]
    )
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("depth_attention", [False, True])
def test_flex_model_mtp_training(flex_math_backend, depth_attention):
    """Exercise HoPE, sliding windows, sinks, and MTP through real model loss/backward."""
    config = TransformerConfig.llama_like(
        d_model=32,
        vocab_size=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        hidden_size_multiple_of=32,
        qk_norm=True,
        attn_backend=AttentionBackendName.torch,
        sliding_window=SlidingWindowAttentionConfig(
            pattern=[4, -1], force_full_attention_on_first_layer=False
        ),
        tie_word_embeddings=True,
        mtp=MTPConfig(num_layers=1),
        attention_residual=AttentionResidualConfig(block_size=1) if depth_attention else None,
    )
    config.block.sequence_mixer.use_attention_sink = True
    config.block.sequence_mixer.rope.hope = HoPEConfig(training_sequence_length=8)
    model, reference = config.build(), config.build()
    model.init_weights()
    reference.load_state_dict(model.state_dict())
    for block in model._all_blocks():
        previous = block.attention.backend
        block.attention.backend = FlexAttentionBackend(
            head_dim=previous.head_dim,
            n_heads=previous.n_heads,
            n_kv_heads=previous.n_kv_heads,
            window_size=previous.window_size,
        )
    ids = torch.randint(0, 64, (2, 9))
    labels = torch.randint(0, 64, (2, 9))
    actual = model(ids, labels=labels)
    expected = reference(ids, labels=labels)
    torch.testing.assert_close(actual.loss, expected.loss, rtol=1e-5, atol=1e-6)
    actual.loss.backward()
    expected.loss.backward()
    reference_params = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None
        torch.testing.assert_close(
            parameter.grad, reference_params[name].grad, rtol=2e-5, atol=2e-6
        )


@pytest.mark.parametrize("custom_mtp", [False, True])
@pytest.mark.parametrize("backend_name", ["flex", "flex_flash"])
def test_fizz_flex_config(custom_mtp, backend_name):
    args = get_parser().parse_args(
        [
            "--dry-run",
            "--trainer.save_folder=/tmp/fizz-flex",
            "--recipe.eval.ppl=false",
            f"--model.block.sequence_mixer.backend={backend_name}",
            "--model.block.sequence_mixer.use_attention_sink=true",
            "--model.mtp.num_layers=1",
            *([f"--model.mtp.block.sequence_mixer.backend={backend_name}"] if custom_mtp else []),
        ]
    )
    config = build_config(args)
    assert config.model.block.sequence_mixer.backend == AttentionBackendName(backend_name)
    assert config.model.block.sequence_mixer.use_attention_sink
    if custom_mtp:
        assert config.model.mtp.block.sequence_mixer.backend == AttentionBackendName(backend_name)


def test_flex_flash_dispatch_and_dtype(monkeypatch):
    """Select FLASH explicitly and reject FP32 before entering the compiled kernel."""
    monkeypatch.setattr(backend_module, "has_flash_attn_4", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    compiled = Mock(side_effect=lambda q, *_: q)
    monkeypatch.setattr(backend_module, "_get_compiled_flex_attention", lambda *_: compiled)
    backend = FlexFlashAttentionBackend(head_dim=32, n_heads=4)
    inputs = tuple(torch.randn(1, 8, 4, 32, dtype=torch.bfloat16) for _ in range(3))
    backend(inputs, sink_bias=torch.zeros(4))
    assert compiled.call_args.args[-1] == "FLASH"
    with pytest.raises(ValueError, match="requires FP16 or BF16"):
        backend(tuple(t.float() for t in inputs))


def test_flex_flash_gpu_guard_and_mask_tiles(monkeypatch):
    monkeypatch.setattr(backend_module, "has_flash_attn_4", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    capability = [9, 0]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: tuple(capability))
    backend = FlexFlashAttentionBackend(head_dim=32, n_heads=4)
    assert backend._mask_block_size(torch.device("cuda")) == (128, 128)
    for major in (10, 11):
        capability[0] = major
        FlexFlashAttentionBackend.assert_supported()
        assert backend._mask_block_size(torch.device("cuda")) == (256, 128)
    capability[0] = 12
    with pytest.raises(RuntimeError, match="SM120 is unsupported.*backend=flex"):
        FlexFlashAttentionBackend.assert_supported()


def test_flex_flash_missing_api_or_package(monkeypatch):
    monkeypatch.setattr(backend_module, "FlexKernelOptions", None)
    with pytest.raises(RuntimeError, match="BACKEND='FLASH'"):
        FlexFlashAttentionBackend.assert_supported()
    monkeypatch.undo()
    monkeypatch.setattr(backend_module, "has_flash_attn_4", lambda: False)
    with pytest.raises(RuntimeError, match="compatible flash-attn-4"):
        FlexFlashAttentionBackend.assert_supported()


def test_fizz_flex_flash_rejects_fp32():
    args = get_parser().parse_args(
        [
            "--trainer.save_folder=/tmp/fizz-flex-flash",
            "--recipe.eval.ppl=false",
            "--recipe.precision=fp32",
            "--model.block.sequence_mixer.backend=flex_flash",
        ]
    )
    with pytest.raises(ValueError, match="FP32 computation requires the torch or flex"):
        build_config(args)


@pytest.mark.gpu
@pytest.mark.parametrize("backend_name", ["flex", "flex_flash"])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=GPU_MARKS)])
@pytest.mark.parametrize("heads,kv_heads", [(4, 2), (28, 7)])
def test_flex_cuda_packed_document_gradients(backend_name, device, heads, kv_heads):
    """Check compiled packed masks across sparse-block edges against independent documents."""
    if backend_name == "flex_flash":
        try:
            FlexFlashAttentionBackend.assert_supported()
        except RuntimeError as e:
            pytest.skip(str(e))
    inputs = [
        torch.randn(2, 257, heads, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
        for heads in (heads, kv_heads, kv_heads)
    ]
    reference_inputs = [x.float().detach().requires_grad_() for x in inputs]
    sink = torch.linspace(-3, 3, heads, device=device, requires_grad=True)
    reference_sink = sink.detach().clone().requires_grad_()
    kwargs = {"head_dim": 32, "n_heads": heads, "n_kv_heads": kv_heads, "window_size": (31, 0)}
    backend = AttentionBackendName(backend_name).build(**kwargs)
    boundaries = torch.tensor([0, 1, 129, 257, 321, 386, 514], device=device, dtype=torch.int32)
    actual = backend(tuple(inputs), cu_doc_lens=boundaries, max_doc_len=128, sink_bias=sink)
    reference = TorchAttentionBackend(**kwargs)
    rows = []
    for row, lengths in enumerate([[1, 128, 128], [64, 65, 128]]):
        offset = 0
        outputs = []
        for length in lengths:
            slices = tuple(x[row : row + 1, offset : offset + length] for x in reference_inputs)
            outputs.append(reference(slices, sink_bias=reference_sink))
            offset += length
        rows.append(torch.cat(outputs, dim=1))
    expected = torch.cat(rows, dim=0)
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=1e-2)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, [*inputs, sink], grad)
    expected_grads = torch.autograd.grad(
        expected, [*reference_inputs, reference_sink], grad.float()
    )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad.float(), expected_grad, rtol=3e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("window_size", [(-1, -1), (31, 0)])
@pytest.mark.parametrize("sinks", [False, True])
@pytest.mark.parametrize("heads,kv_heads", [(4, 1), (6, 2), (28, 7)])
@pytest.mark.parametrize("device", [pytest.param("cuda", marks=GPU_MARKS)])
@pytest.mark.parametrize("backend_name", ["flex", "flex_flash"])
def test_flex_cuda_compiled_gradients(
    dtype, window_size, sinks, heads, kv_heads, device, backend_name
):
    """Run actual Inductor/Triton forward and backward, including SM120 when available."""
    torch.manual_seed(0)
    torch._dynamo.reset()
    if backend_name == "flex_flash":
        if dtype == torch.float32:
            pytest.skip("flex_flash supports FP16/BF16")
        try:
            FlexFlashAttentionBackend.assert_supported()
        except RuntimeError as e:
            pytest.skip(str(e))
    inputs = [
        torch.randn(2, 129, n_heads, 32, device=device, dtype=dtype, requires_grad=True)
        for n_heads in (heads, kv_heads, kv_heads)
    ]
    ref_inputs = [tensor.float().detach().requires_grad_() for tensor in inputs]
    sink = torch.linspace(-3, 3, heads, device=device, requires_grad=True) if sinks else None
    ref_sink = sink.detach().clone().requires_grad_() if sinks else None
    kwargs = {"head_dim": 32, "n_heads": heads, "n_kv_heads": kv_heads, "window_size": window_size}
    actual = AttentionBackendName(backend_name).build(**kwargs)(tuple(inputs), sink_bias=sink)
    expected = TorchAttentionBackend(**kwargs)(tuple(ref_inputs), sink_bias=ref_sink)
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=1e-2)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, [*inputs, *([sink] if sinks else [])], grad)
    expected_grads = torch.autograd.grad(
        expected, [*ref_inputs, *([ref_sink] if sinks else [])], grad.float()
    )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad.float(), expected_grad, rtol=3e-2, atol=1e-2)
