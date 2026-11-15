import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width,streams", [(48, 4), (896, 3)])
def test_scalar_read(dtype, width, streams):
    from lobotomy.modeling.kernels.hyper_mix import scalar_read

    x = torch.randn(
        2, 7, streams, width, device="cuda", dtype=dtype, requires_grad=True
    )
    gate = torch.randn(2, 7, streams, 1, device="cuda", dtype=dtype, requires_grad=True)
    actual = scalar_read(x, gate)
    expected = (x * gate).sum(-2)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, gate), grad, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (x, gate), grad)
    tol = 0.04 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("heads,width,rank", [(8, 48, 2), (28, 32, 2)])
@pytest.mark.parametrize("strided", [False, True])
def test_postmix(dtype, heads, width, rank, strided):
    from lobotomy.modeling.kernels.hyper_mix import postmix

    x = torch.randn(2, 7, heads, width, device="cuda", dtype=dtype, requires_grad=True)
    if strided:
        x = x.transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_()
    a = torch.randn(heads, rank, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(heads, rank, device="cuda", dtype=dtype, requires_grad=True)
    actual = postmix(x, a, b)
    expected = x + torch.einsum("btrd,hr->bthd", torch.einsum("bthd,hr->btrd", x, a), b)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, a, b), grad, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (x, a, b), grad)
    tol = 0.2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=tol, rtol=tol)


@pytest.mark.parametrize("residual_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("output_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("write_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("elementwise", [False, True])
def test_stream_update(residual_dtype, output_dtype, write_dtype, elementwise):
    from lobotomy.modeling.kernels.hyper_mix import stream_update

    x = torch.randn(
        2, 7, 4 * 384, device="cuda", dtype=residual_dtype, requires_grad=True
    )
    output = torch.randn(
        2, 7, 384, device="cuda", dtype=output_dtype, requires_grad=True
    )
    write = torch.randn(
        2,
        7,
        4,
        384 if elementwise else 1,
        device="cuda",
        dtype=write_dtype,
        requires_grad=True,
    )
    actual = stream_update(x, output, write)
    expected = (
        x.unflatten(-1, (4, 384)) + (write * output.unsqueeze(-2)).to(x.dtype)
    ).flatten(-2)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(
        actual, (x, output, write), grad, retain_graph=True
    )
    expected_grads = torch.autograd.grad(expected, (x, output, write), grad)
    tol = (
        0.02 if torch.bfloat16 in (residual_dtype, output_dtype, write_dtype) else 1e-5
    )
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "dtype,autocast", [(torch.float32, True), (torch.bfloat16, False)]
)
def test_virtual_postmix_module_mixed_precision(dtype, autocast):
    import contextlib

    from lobotomy.modeling.nn.attention import VirtualHeadAttention

    torch.manual_seed(7)
    module = VirtualHeadAttention(
        d_model=256,
        n_heads=8,
        n_kv_heads=2,
        head_dim=32,
        init_device="cuda",
        dtype=dtype,
    )
    with torch.no_grad():
        module.postmix_b.normal_(std=0.1)
    x = torch.randn(
        2, 7, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    a, b = module.postmix_a, module.postmix_b
    with (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if autocast
        else contextlib.nullcontext()
    ):
        actual = module._mix_attention(x)
        expected = x + torch.einsum(
            "btrd,hr->bthd", torch.einsum("bthd,hr->btrd", x, a), b
        )
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, a, b), grad, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (x, a, b), grad)
    torch.testing.assert_close(actual, expected, atol=0.015, rtol=0.015)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=0.04, rtol=0.04)


@pytest.mark.parametrize(
    "state_dtype,projection_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("width,streams", [(384, 4), (896, 3)])
def test_identity_read(state_dtype, projection_dtype, width, streams):
    from lobotomy.modeling.kernels.hyper_mix import identity_read

    torch.manual_seed(19)
    x = torch.randn(
        2, 7, streams * width, device="cuda", dtype=state_dtype, requires_grad=True
    )
    proj = torch.randn(
        2, 7, 2 * streams, device="cuda", dtype=projection_dtype, requires_grad=True
    )
    rb = torch.randn(streams, 1, device="cuda", dtype=state_dtype, requires_grad=True)
    wb = torch.randn_like(rb, requires_grad=True)
    rs = torch.full((1,), 0.3, device="cuda", dtype=state_dtype, requires_grad=True)
    ws = torch.full((1,), 0.2, device="cuda", dtype=state_dtype, requires_grad=True)
    inputs = (x, proj, rb, wb, rs, ws)
    actual = identity_read(*inputs)
    read_proj, write_proj = proj.split(streams, dim=-1)
    gate = (read_proj.unflatten(-1, (streams, 1)) * rs + rb).sigmoid()
    write = 2 * (write_proj.unflatten(-1, (streams, 1)) * ws + wb).sigmoid()
    expected = ((x.unflatten(-1, (streams, width)) * gate).sum(-2), write)
    grad = tuple(torch.randn_like(t) for t in actual)
    actual_grads = torch.autograd.grad(actual, inputs, grad, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    tol = 0.04 if torch.bfloat16 in (state_dtype, projection_dtype) else 2e-5
    for got, want in zip(actual + actual_grads, expected + expected_grads):
        torch.testing.assert_close(got, want, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width,streams", [(384, 4), (896, 3)])
def test_identity_mix(dtype, width, streams):
    import torch.nn.functional as F

    from lobotomy.modeling.kernels.hyper_mix import identity_mix

    torch.manual_seed(23)
    x = torch.randn(
        2, 7, streams * width, device="cuda", dtype=dtype, requires_grad=True
    )
    weights = torch.randn(
        2 * streams, streams * width, device="cuda", dtype=dtype, requires_grad=True
    ) * 0.02
    rb = torch.randn(streams, device="cuda", dtype=dtype, requires_grad=True)
    wb = torch.randn(streams, device="cuda", dtype=dtype, requires_grad=True)
    rs = torch.full((1,), 0.3, device="cuda", dtype=dtype, requires_grad=True)
    ws = torch.full((1,), 0.2, device="cuda", dtype=dtype, requires_grad=True)
    eps = 1e-6
    inputs = (x, weights, rb, wb, rs, ws, eps)
    mixed, write = identity_mix(*inputs)
    normalized = F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(dtype)
    projections = F.linear(normalized, weights)
    read_proj, write_proj = projections.split(streams, dim=-1)
    gate = (read_proj * rs + rb).sigmoid()
    expected_write = (2 * (write_proj * ws + wb).sigmoid()).unsqueeze(-1)
    expected_mixed = (x.unflatten(-1, (streams, width)) * gate.unsqueeze(-1)).sum(-2)
    grad_mixed = torch.randn_like(mixed)
    grad_write = torch.randn_like(write)
    actual_grads = torch.autograd.grad(
        (mixed, write), inputs[:-1], (grad_mixed, grad_write), retain_graph=True
    )
    expected_grads = torch.autograd.grad(
        (expected_mixed, expected_write), inputs[:-1], (grad_mixed, grad_write)
    )
    tol = 0.04 if dtype == torch.bfloat16 else 2e-5
    for got, want in zip(
        (mixed, write) + actual_grads, (expected_mixed, expected_write) + expected_grads
    ):
        torch.testing.assert_close(got, want, atol=tol, rtol=tol)


@pytest.mark.parametrize("native", [False, True])
def test_identity_hyperconnection_training_gradients(native, monkeypatch):
    import contextlib
    from copy import deepcopy

    import lobotomy.modeling.kernels.hyper_mix as kernels
    from lobotomy.modeling.nn.hyper_connection import (
        HyperConnection,
        HyperConnectionConfig,
    )

    torch.manual_seed(29)
    dtype = torch.bfloat16 if native else torch.float32
    module = HyperConnection(
        384,
        HyperConnectionConfig.preset("identity_hc"),
        init_device="cuda",
        dtype=dtype,
    )
    reference = deepcopy(module)
    with torch.no_grad():
        module.read.base.normal_(std=0.2)
        module.write_gate.base.normal_(std=0.2)
        module.read.scale.fill_(0.2)
        module.write_gate.scale.fill_(0.2)
        reference.load_state_dict(module.state_dict())
    residual = torch.randn(2, 7, 1536, device="cuda", dtype=dtype, requires_grad=True)
    output = torch.randn(
        2, 7, 384, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    ref_residual = residual.detach().clone().requires_grad_()
    ref_output = output.detach().clone().requires_grad_()
    with (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if not native
        else contextlib.nullcontext()
    ):
        mixed, write, matrix = module(residual)
        updated = module.update(residual, output, write, matrix)
    grad_mixed, grad_updated = torch.randn_like(mixed), torch.randn_like(updated)
    actual = torch.autograd.grad(
        (mixed, updated),
        (residual, output, *module.parameters()),
        (grad_mixed, grad_updated),
    )

    def reference_read(x, projections, rb, wb, rs, ws):
        n = rb.numel()
        rp, wp = projections.split(n, -1)
        gate = (rp.unflatten(-1, (n, 1)) * rs + rb).sigmoid()
        write = 2 * (wp.unflatten(-1, (n, 1)) * ws + wb).sigmoid()
        return (x.unflatten(-1, (n, x.shape[-1] // n)) * gate).sum(-2), write

    def reference_update(x, branch, write):
        n = write.shape[-2]
        return (
            x.unflatten(-1, (n, branch.shape[-1]))
            + (write * branch.unsqueeze(-2)).to(x.dtype)
        ).flatten(-2)

    monkeypatch.setattr(kernels, "identity_read", reference_read)
    monkeypatch.setattr(kernels, "stream_update", reference_update)
    with (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if not native
        else contextlib.nullcontext()
    ):
        ref_mixed, ref_write, ref_matrix = reference(ref_residual)
        ref_updated = reference.update(ref_residual, ref_output, ref_write, ref_matrix)
    expected = torch.autograd.grad(
        (ref_mixed, ref_updated),
        (ref_residual, ref_output, *reference.parameters()),
        (grad_mixed, grad_updated),
    )
    for got, want in zip(
        (mixed, updated) + actual, (ref_mixed, ref_updated) + expected
    ):
        torch.testing.assert_close(got, want, atol=0.04, rtol=0.04)


@pytest.mark.parametrize("heads,expansion", [(4, 2), (4, 7), (20, 2)])
def test_expand_queries(heads, expansion):
    from lobotomy.modeling.kernels.hyper_mix import expand_queries

    torch.manual_seed(43)
    q = torch.randn(
        2, 7, heads, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    w = torch.randn(
        expansion, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    actual = expand_queries(q, w)
    expected = torch.einsum("btid,gde->btgie", q, w)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (q, w), grad, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (q, w), grad)
    for got, want in zip((actual,) + actual_grads, (expected,) + expected_grads):
        torch.testing.assert_close(got, want, atol=0.05, rtol=0.05)


def test_identity_read_higher_order_gradients():
    from lobotomy.modeling.kernels.hyper_mix import identity_read

    torch.manual_seed(53)
    n, d = 3, 32
    x = torch.randn(2, 4, n * d, device="cuda", requires_grad=True)
    projections = torch.randn(2, 4, 2 * n, device="cuda", requires_grad=True)
    rb = torch.randn(n, 1, device="cuda", requires_grad=True)
    wb = torch.randn(n, 1, device="cuda", requires_grad=True)
    rs = torch.randn(1, device="cuda", requires_grad=True)
    ws = torch.randn(1, device="cuda", requires_grad=True)
    inputs = (x, projections, rb, wb, rs, ws)
    actual = identity_read(*inputs)
    rp, wp = projections.split(n, -1)
    gate = (rp.unflatten(-1, (n, 1)) * rs + rb).sigmoid()
    write = 2 * (wp.unflatten(-1, (n, 1)) * ws + wb).sigmoid()
    expected = ((x.unflatten(-1, (n, d)) * gate).sum(-2), write)
    actual_grad = torch.autograd.grad(
        sum(t.square().sum() for t in actual), inputs, create_graph=True
    )
    expected_grad = torch.autograd.grad(
        sum(t.square().sum() for t in expected), inputs, create_graph=True
    )
    actual_second = torch.autograd.grad(sum(t.sum() for t in actual_grad), inputs)
    expected_second = torch.autograd.grad(sum(t.sum() for t in expected_grad), inputs)
    for got, want in zip(actual_second, expected_second):
        torch.testing.assert_close(got, want, atol=5e-4, rtol=5e-4)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("backend", ["torch", "flex"])
def test_virtual_attention_training_gradients(native, backend, monkeypatch):
    import contextlib
    from copy import deepcopy

    import lobotomy.modeling.kernels.hyper_mix as kernels
    from lobotomy.modeling.nn.attention import (
        AttentionBackendName,
        VirtualHeadAttention,
    )

    torch.manual_seed(71)
    dtype = torch.bfloat16 if native else torch.float32
    module = VirtualHeadAttention(
        d_model=256,
        n_heads=8,
        n_kv_heads=2,
        head_dim=32,
        backend=AttentionBackendName(backend),
        dtype=dtype,
        init_device="cuda",
    )
    with torch.no_grad():
        module.postmix_b.normal_(std=0.1)
    reference = deepcopy(module)
    x = torch.randn(2, 16, 256, device="cuda", dtype=dtype, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    with (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if not native
        else contextlib.nullcontext()
    ):
        actual = module(x)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, *module.parameters()), grad)
    monkeypatch.setattr(
        kernels, "expand_queries", lambda q, w: torch.einsum("btid,gde->btgie", q, w)
    )
    monkeypatch.setattr(
        kernels,
        "postmix",
        lambda x, a, b: (
            x + torch.einsum("btrd,hr->bthd", torch.einsum("bthd,hr->btrd", x, a), b)
        ),
    )
    with (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if not native
        else contextlib.nullcontext()
    ):
        expected = reference(ref_x)
    expected_grads = torch.autograd.grad(
        expected, (ref_x, *reference.parameters()), grad
    )
    for got, want in zip((actual,) + actual_grads, (expected,) + expected_grads):
        torch.testing.assert_close(got, want, atol=0.02, rtol=0.04)


def test_virtual_attention_float8_flex_ablation(monkeypatch):
    from copy import deepcopy

    pytest.importorskip("torchao")
    import lobotomy.modeling.kernels.hyper_mix as kernels
    from lobotomy.modeling.float8 import AOFloat8LinearRecipe, Float8Config
    from lobotomy.modeling.nn.attention import (
        AttentionBackendName,
        GateConfig,
        VirtualHeadAttention,
    )
    from lobotomy.modeling.nn.layer_norm import LayerNormConfig, LayerNormType
    from lobotomy.modeling.nn.rope import RoPEConfig
    from lobotomy.runtime.dtypes import DType

    torch.manual_seed(79)
    module = VirtualHeadAttention(
        d_model=384,
        n_heads=32,
        n_kv_heads=2,
        head_dim=32,
        virtual_expansion=4,
        bias=False,
        backend=AttentionBackendName.flex,
        gate=GateConfig(),
        window_size=128,
        use_attention_sink=True,
        rope=RoPEConfig(),
        qk_norm=LayerNormConfig(name=LayerNormType.rms, eps=1e-6, dtype=DType.bfloat16),
        dtype=torch.bfloat16,
        init_device="cuda",
    )
    with torch.no_grad():
        module.postmix_b.normal_(std=0.1)
    Float8Config(ao_recipe=AOFloat8LinearRecipe.tensorwise).apply_float8_linear(module)
    reference = deepcopy(module)
    x = torch.randn(
        1, 128, 384, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    ref_x = x.detach().clone().requires_grad_()
    actual = module(x)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, *module.parameters()), grad)
    monkeypatch.setattr(
        kernels, "expand_queries", lambda q, w: torch.einsum("btid,gde->btgie", q, w)
    )
    monkeypatch.setattr(
        kernels,
        "postmix",
        lambda x, a, b: (
            x + torch.einsum("btrd,hr->bthd", torch.einsum("bthd,hr->btrd", x, a), b)
        ),
    )
    expected = reference(ref_x)
    expected_grads = torch.autograd.grad(
        expected, (ref_x, *reference.parameters()), grad
    )
    for got, want in zip((actual,) + actual_grads, (expected,) + expected_grads):
        torch.testing.assert_close(got, want, atol=0.05, rtol=0.08)


def test_torch_kernel_backends_skip_triton(monkeypatch):
    import lobotomy.modeling.kernels.hyper_mix as kernels
    from lobotomy.modeling.nn.attention import VirtualHeadAttention
    from lobotomy.modeling.nn.hyper_connection import (
        HyperConnection,
        HyperConnectionConfig,
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("Triton kernel was called")

    for name in (
        "expand_queries",
        "postmix",
        "identity_read",
        "scalar_read",
        "stream_update",
    ):
        monkeypatch.setattr(kernels, name, unexpected)
    attention = VirtualHeadAttention(
        d_model=256,
        n_heads=8,
        n_kv_heads=2,
        head_dim=32,
        dtype=torch.bfloat16,
        init_device="cuda",
        virtual_kernel_backend="torch",
    )
    q = torch.randn(
        2, 4, attention.n_physical_heads * 32, device="cuda", dtype=torch.bfloat16
    )
    att = torch.randn(2, 4, 8, 32, device="cuda", dtype=torch.bfloat16)
    attention._expand_queries(q, 2, 4).sum().backward()
    attention._mix_attention(att).sum().backward()
    config = HyperConnectionConfig.preset("identity_hc")
    config.kernel_backend = "torch"
    hc = HyperConnection(256, config, init_device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(2, 4, 4 * 256, device="cuda", dtype=torch.bfloat16)
    output = torch.randn(2, 4, 256, device="cuda", dtype=torch.bfloat16)
    mixed, write, matrix = hc(residual)
    (mixed.sum() + hc.update(residual, output, write, matrix).sum()).backward()


def test_auto_kernel_backends_dispatch(monkeypatch):
    import lobotomy.modeling.kernels.hyper_mix as kernels
    from lobotomy.modeling.nn.attention import VirtualHeadAttention
    from lobotomy.modeling.nn.hyper_connection import (
        HyperConnection,
        HyperConnectionConfig,
    )

    calls = []
    for name in ("expand_queries", "postmix", "identity_mix", "stream_update"):
        original = getattr(kernels, name)

        def record(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(kernels, name, record)
    attention = VirtualHeadAttention(
        d_model=256,
        n_heads=8,
        n_kv_heads=2,
        head_dim=32,
        dtype=torch.bfloat16,
        init_device="cuda",
    )
    q = torch.randn(
        2, 4, attention.n_physical_heads * 32, device="cuda", dtype=torch.bfloat16
    )
    att = torch.randn(2, 4, 8, 32, device="cuda", dtype=torch.bfloat16)
    attention._expand_queries(q, 2, 4)
    attention._mix_attention(att)
    hc = HyperConnection(
        256,
        HyperConnectionConfig.preset("identity_hc"),
        init_device="cuda",
        dtype=torch.bfloat16,
    )
    residual = torch.randn(2, 4, 4 * 256, device="cuda", dtype=torch.bfloat16)
    output = torch.randn(2, 4, 256, device="cuda", dtype=torch.bfloat16)
    _, write, matrix = hc(residual)
    hc.update(residual, output, write, matrix)
    assert calls == ["expand_queries", "postmix", "identity_mix", "stream_update"]
