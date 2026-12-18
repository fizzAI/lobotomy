"""Mousse lifecycle, numerical edge cases, and existing-policy compatibility."""

import copy

import pytest
import torch

from lobotomy.optimizer import AdamW, Mousse, Muon
from lobotomy.optimizer.algorithms.mousse import init_mousse_state, mousse_direction


@pytest.mark.parametrize("weight_decay_mode", ["adamw", "adamc", "none"])
def test_zero_curvature_strength_matches_muon(weight_decay_mode):
    torch.manual_seed(2)
    p = torch.nn.Parameter(torch.randn(3, 5))
    q = torch.nn.Parameter(p.detach().clone())
    mousse = Mousse(
        [p],
        curvature_exponent=0,
        ns_method="gram",
        nesterov=True,
        weight_decay_mode=weight_decay_mode,
    )
    muon = Muon(
        [q],
        ns_method="gram",
        nesterov=True,
        weight_decay=0.01,
        weight_decay_mode=weight_decay_mode,
    )
    for _ in range(4):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
        mousse.step()
        muon.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (1, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
def test_zero_and_rank_deficient_gradients_stay_finite(shape, dtype):
    p = torch.nn.Parameter(torch.ones(shape, dtype=dtype))
    optimizer = Mousse([p], weight_decay=0, precondition_frequency=1)
    p.grad = torch.zeros_like(p)
    optimizer.step()
    torch.testing.assert_close(p, torch.ones_like(p), rtol=0, atol=0)
    p.grad = torch.ones_like(p)
    optimizer.step()
    assert torch.isfinite(p).all()
    assert optimizer.state[p]["left_covariance"].dtype == (
        torch.float64 if dtype == torch.float64 else torch.float32
    )


def test_refresh_and_missing_gradient_and_new_parameter():
    p = torch.nn.Parameter(torch.randn(3, 5))
    optimizer = Mousse([p], precondition_frequency=3)
    p.grad = torch.randn_like(p)
    optimizer.step()
    state = optimizer.state[p]
    first_basis = state["left_basis"]
    p.grad = None
    optimizer.step()
    assert state["_mousse_step"] == 1
    for step in (2, 3, 4):
        p.grad = torch.randn_like(p)
        optimizer.step()
        assert state["_mousse_step"] == step
        assert (state["left_basis"] is first_basis) == (step < 4)
    q = torch.nn.Parameter(torch.randn(3, 5))
    optimizer.add_param_group({"params": [q]})
    q.grad = torch.randn_like(q)
    optimizer.step()
    assert optimizer.state[q]["_mousse_step"] == 1


@pytest.mark.parametrize("explicit", [False, True])
def test_adamw_fallback_matches_existing_optimizer(explicit):
    torch.manual_seed(8)
    p = torch.nn.Parameter(torch.randn((3, 4) if explicit else (4,)))
    q = torch.nn.Parameter(p.detach().clone())
    params = [{"params": [p], "algorithm": "adamw"}] if explicit else [p]
    optimizer = Mousse(params, lr=0.01, weight_decay=0.02)
    adam = AdamW([q], lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.02)
    for _ in range(3):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
        optimizer.step()
        adam.step()
        torch.testing.assert_close(p, q)
    assert "left_covariance" not in optimizer.state[p]


@pytest.mark.parametrize("side", ["both", "left", "right"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_resume_preserves_precision_and_updates(side, dtype):
    torch.manual_seed(3)
    p = torch.nn.Parameter(torch.randn(3, 5).to(dtype))
    optimizer = Mousse([p], dtype=torch.float32, precondition_side=side, precondition_frequency=3)
    for _ in range(2):
        p.grad = torch.randn_like(p)
        optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    q = torch.nn.Parameter(p.detach().clone())
    restored = Mousse([q])
    restored.load_state_dict(saved)
    for key, value in optimizer.state[p].items():
        if isinstance(value, torch.Tensor):
            assert restored.state[q][key].dtype == value.dtype
            torch.testing.assert_close(restored.state[q][key], value, rtol=0, atol=0)
    for _ in range(4):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
        optimizer.step()
        restored.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_graft_preserves_ns_norm(monkeypatch):
    captured = []
    from lobotomy.optimizer.algorithms import mousse as module

    original = module.mousse_newton_schulz

    def capture(*args, **kwargs):
        value = original(*args, **kwargs)
        captured.append(value.norm())
        return value

    monkeypatch.setattr(module, "mousse_newton_schulz", capture)
    p = torch.randn(3, 5, dtype=torch.float64)
    state = {}
    init_mousse_state(state, p)
    direction = mousse_direction(
        p,
        state,
        mu=0.95,
        nesterov=False,
        preconditioner_beta=0.95,
        precondition_frequency=10,
        preconditioner_epsilon=1e-5,
        curvature_exponent=0.125,
        graft=True,
        ns_steps=5,
        epsilon=1e-8,
        ns_method="reference",
    )
    torch.testing.assert_close(direction.norm(), captured[0].double(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "options",
    [
        {"precondition_frequency": 0},
        {"precondition_frequency": 1.5},
        {"preconditioner_beta": 1},
        {"mu": -0.1},
        {"curvature_exponent": -0.1},
        {"preconditioner_epsilon": 0},
        {"epsilon": float("nan")},
        {"ns_steps": 6},
        {"ns_steps": 2.5},
        {"ns_method": "invalid"},
        {"betas": (0.9, 1)},
        {"precondition_side": "invalid"},
        {"graft": "yes"},
        {"dtype": torch.float16},
        {"lr": float("inf")},
    ],
)
def test_invalid_options_fail_at_construction(options):
    with pytest.raises((ValueError, TypeError)):
        Mousse([torch.nn.Parameter(torch.ones(2, 3))], **options)


def test_sparse_gradient_rejected_before_any_state_changes():
    p = torch.nn.Parameter(torch.ones(2, 3))
    q = torch.nn.Parameter(torch.ones(2, 3))
    optimizer = Mousse([p, q])
    p.grad = torch.ones_like(p)
    q.grad = torch.ones_like(q).to_sparse()
    with pytest.raises(ValueError, match="sparse"):
        optimizer.step()
    assert not optimizer.state
    torch.testing.assert_close(p, torch.ones_like(p))


def test_autocast_does_not_reduce_factor_precision():
    p = torch.nn.Parameter(torch.randn(3, 5))
    q = torch.nn.Parameter(p.detach().clone())
    first, second = Mousse([p]), Mousse([q])
    p.grad = torch.randn_like(p)
    q.grad = p.grad.clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        first.step()
    second.step()
    torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_closure_runs_with_grad_and_returns_loss():
    p = torch.nn.Parameter(torch.randn(3, 5))
    optimizer = Mousse([p])
    losses = []

    def closure():
        optimizer.zero_grad()
        loss = p.square().sum()
        loss.backward()
        losses.append(loss)
        return loss

    assert optimizer.step(closure) is losses[0]


@pytest.mark.parametrize("side", ["both", "left", "right"])
@pytest.mark.parametrize("backend", ["reference", "gram"])
@pytest.mark.parametrize("method", ["eigh", "qr"])
def test_batched_updates_match_single_with_missing_gradients(side, backend, method):
    torch.manual_seed(41)
    params = [torch.nn.Parameter(torch.randn(4, 7, dtype=torch.float64)) for _ in range(5)]
    singles = [torch.nn.Parameter(p.detach().clone()) for p in params]
    options = {
        "precondition_side": side,
        "ns_method": backend,
        "factor_method": method,
        "precondition_frequency": 2,
        "nesterov": True,
    }
    batch = Mousse(params, batch_size=3, **options)
    single = Mousse(singles, batch_size=1, **options)
    for step in range(7):
        for index, (p, q) in enumerate(zip(params, singles)):
            p.grad = None if step == 2 and index % 2 else torch.randn_like(p)
            q.grad = None if p.grad is None else p.grad.clone()
        before_batch = [p.detach().clone() for p in params]
        before_single = [p.detach().clone() for p in singles]
        batch.step()
        single.step()
        for p, q, before_p, before_q in zip(params, singles, before_batch, before_single):
            # Batched BLAS can rotate the numerically degenerate null eigenspace
            # of a rectangular Gram matrix. BF16 NS is only approximately
            # rotation equivariant, so compare directions as well as statistics.
            if p.grad is not None:
                first, second = (p - before_p).flatten(), (q - before_q).flatten()
                assert torch.nn.functional.cosine_similarity(first, second, dim=0) > 0.999
                assert (first - second).norm() / second.norm() < 0.04
            torch.testing.assert_close(p, q, rtol=1e-3, atol=3e-4)
            assert batch.state[p]["_mousse_step"] == single.state[q]["_mousse_step"]
            for axis in ("left", "right") if side == "both" else (side,):
                torch.testing.assert_close(
                    batch.state[p][f"{axis}_covariance"],
                    single.state[q][f"{axis}_covariance"],
                    rtol=1e-14,
                    atol=1e-14,
                )
            if method == "qr" and step == 0:
                # QR tracking depends on the cold-start basis within a
                # degenerate eigenspace. Use the same valid seed to isolate
                # batching from that intentional approximation dependence.
                for axis in ("left", "right") if side == "both" else (side,):
                    for suffix in ("basis", "root", "scale"):
                        key = f"{axis}_{suffix}"
                        batch.state[p][key] = single.state[q][key].clone()


def test_qr_factor_is_exact_for_diagonal_covariance_and_improves_with_iterations():
    from lobotomy.optimizer.algorithms.mousse import _factor

    covariance = torch.diag(torch.tensor([1.0, 4.0, 2.0, 3.0], dtype=torch.float64))
    basis, root = _factor(covariance, 1e-5, 0.125, 0.95, 1)
    qb, qr = _factor(covariance, 1e-5, 0.125, 0.95, 2, basis=basis, root=root, method="qr")
    exact = (basis * root.reciprocal()) @ basis.T
    torch.testing.assert_close((qb * qr.reciprocal()) @ qb.T, exact)
    torch.manual_seed(30)
    rotation, _ = torch.linalg.qr(
        torch.eye(4, dtype=torch.float64) + 0.1 * torch.randn(4, 4, dtype=torch.float64)
    )
    covariance = rotation @ covariance @ rotation.T
    eb, er = _factor(covariance, 1e-5, 0.125, 0.95, 2)
    exact = (eb * er.reciprocal()) @ eb.T
    errors = []
    for iterations in (1, 20):
        qb, qr = _factor(
            covariance,
            1e-5,
            0.125,
            0.95,
            2,
            basis=basis,
            root=root,
            method="qr",
            qr_iterations=iterations,
        )
        torch.testing.assert_close(qb.T @ qb, torch.eye(4, dtype=torch.float64))
        errors.append(((qb * qr.reciprocal()) @ qb.T - exact).norm())
    assert errors[1] < errors[0] / 100


@pytest.mark.parametrize("method", ["eigh", "qr"])
def test_batched_checkpoint_resume_crosses_refresh(method):
    torch.manual_seed(31)
    params = [torch.nn.Parameter(torch.randn(4, 7)) for _ in range(3)]
    opt = Mousse(params, batch_size=2, factor_method=method, precondition_frequency=2)
    for _ in range(3):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
    other = [torch.nn.Parameter(p.detach().clone()) for p in params]
    restored = Mousse(other)
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    for _ in range(4):
        for p, q in zip(params, other):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        opt.step()
        restored.step()
        for p, q in zip(params, other):
            torch.testing.assert_close(p, q, rtol=0, atol=0)


@pytest.mark.parametrize(
    "options",
    [
        {"batch_size": 0},
        {"batch_size": True},
        {"qr_iterations": 1.5},
        {"qr_iterations": 0},
        {"factor_method": "invalid"},
    ],
)
def test_invalid_execution_options(options):
    with pytest.raises(ValueError):
        Mousse([torch.nn.Parameter(torch.ones(2, 3))], **options)


def test_load_older_checkpoint_execution_defaults():
    p = torch.nn.Parameter(torch.randn(3, 5))
    opt = Mousse([p])
    p.grad = torch.randn_like(p)
    opt.step()
    saved = copy.deepcopy(opt.state_dict())
    for group in saved["param_groups"]:
        for key in (
            "batch_size",
            "factor_method",
            "qr_iterations",
            "factor_workers",
            "preconditioner_precision",
        ):
            del group[key]
    other = Mousse([torch.nn.Parameter(p.detach().clone())])
    other.load_state_dict(saved)
    assert other.param_groups[0]["factor_method"] == "eigh"
    assert other.param_groups[0]["batch_size"] is None
    assert other.param_groups[0]["preconditioner_precision"] == "float32"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("method", ["eigh", "qr"])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("side", ["both", "left", "right"])
def test_cuda_parallel_factors_on_nondefault_stream_and_resume(method, precision, side):
    torch.manual_seed(55)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        params = [torch.nn.Parameter(torch.randn(64, 64, device="cuda")) for _ in range(5)]
        other = [torch.nn.Parameter(p.detach().clone()) for p in params]
        options = {
            "factor_method": method,
            "precondition_side": side,
            "preconditioner_precision": precision,
            "precondition_frequency": 2,
            "nesterov": True,
            "weight_decay": 0,
        }
        optimizer = Mousse(params, batch_size=3, factor_workers=3, **options)
        single = Mousse(other, batch_size=1, factor_workers=1, **options)
        for step in range(5):
            for index, (p, q) in enumerate(zip(params, other)):
                p.grad = (
                    None
                    if step == 2 and index % 2
                    else torch.diag(
                        torch.linspace(0.2, 2.0, 64, device="cuda")
                        * (1 + 0.1 * index + 0.01 * step)
                    )
                )
                q.grad = None if p.grad is None else p.grad.clone()
            optimizer.step()
            single.step()
            for p, q in zip(params, other):
                torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-5)
        saved = copy.deepcopy(optimizer.state_dict())
        restored_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
        restored = Mousse(restored_params)
        restored.load_state_dict(saved)
        for p, q in zip(params, restored_params):
            p.grad = torch.eye(64, device="cuda")
            q.grad = p.grad.clone()
        optimizer.step()
        restored.step()
        for p, q in zip(params, restored_params):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            if precision == "bfloat16":
                axis = "right" if side == "right" else "left"
                assert restored.state[q][f"{axis}_basis_low"].dtype == torch.bfloat16
        # Allocate/release temporary buffers before synchronizing to exercise
        # the allocator's cross-stream lifetime tracking.
        scratch = torch.empty(1_000_000, device="cuda")
        scratch.zero_()
        del scratch
    stream.synchronize()


def test_bf16_precision_rejects_cpu_and_invalid_precision():
    p = torch.nn.Parameter(torch.ones(2, 3))
    with pytest.raises(ValueError, match="requires CUDA"):
        Mousse([p], preconditioner_precision="bfloat16")
    with pytest.raises(ValueError, match="preconditioner_precision"):
        Mousse([p], preconditioner_precision="float16")
    with pytest.raises(ValueError, match="factor_workers"):
        Mousse([p], factor_workers=0)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_fast_defaults_select_device_precision(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    p = torch.nn.Parameter(torch.randn(8, 12, device=device))
    opt = Mousse([p], precondition_frequency=1)
    assert opt.param_groups[0]["factor_method"] == "qr"
    assert opt.param_groups[0]["preconditioner_precision"] == "auto"
    assert opt.param_groups[0]["factor_workers"] == 8
    for _ in range(2):
        p.grad = torch.randn_like(p)
        opt.step()
    assert torch.isfinite(p).all()
    assert ("left_basis_low" in opt.state[p]) == (device == "cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_auto_precision_preserves_fp64_cuda_state():
    p = torch.nn.Parameter(torch.randn(8, 12, device="cuda"))
    opt = Mousse([p], dtype=torch.float64)
    p.grad = torch.randn_like(p)
    opt.step()
    assert opt.state[p]["left_covariance"].dtype == torch.float64
    assert "left_basis_low" not in opt.state[p]
