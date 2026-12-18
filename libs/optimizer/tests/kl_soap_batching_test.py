"""KL-SOAP batching, cache invalidation, and checkpoint continuation checks."""

import copy

import pytest
import torch

from lobotomy.optimizer import KLSOAP, SkipStepKLSOAP
from lobotomy.optimizer.algorithms import kl_soap as algorithm
from lobotomy.optimizer.runtime.batching import stack_state_tensors

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    ),
]
DTYPES = [
    (torch.float64, None, None),
    (torch.float32, None, None),
    (torch.bfloat16, torch.float32, None),
    (torch.bfloat16, None, None),
    (torch.float32, torch.float32, torch.float64),
    (torch.float32, torch.float64, torch.float64),
]


def assert_core_state(first, second, *, low_precision=False):
    assert first.keys() == second.keys()
    for key, value in first.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(
                value,
                second[key],
                rtol=0.02 if low_precision else 3e-5,
                atol=0.003 if low_precision else 3e-6,
            )
        else:
            assert value == second[key]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtypes", DTYPES)
@pytest.mark.parametrize("decay", ["none", "adamw", "adamc", "hyperball"])
@pytest.mark.parametrize("correct_bias,frequency", [(False, 1), (True, 3)])
def test_batches_match_serial_updates_with_missing_gradients(
    device, dtypes, decay, correct_bias, frequency
):
    torch.manual_seed(13)
    dtype, state_dtype, factor_dtype = dtypes
    shapes = [(3, 5)] * 4 + [(5, 3)] * 2 + [(), (4,)]
    params = [torch.nn.Parameter(torch.randn(shape, device=device).to(dtype)) for shape in shapes]
    copies = [torch.nn.Parameter(p.detach().clone()) for p in params]
    options = {
        "lr": 0.03,
        "betas": (0.8, 0.9),
        "shampoo_beta": 0.7,
        "weight_decay": 0.1,
        "weight_decay_mode": decay,
        "dtype": state_dtype,
        "preconditioner_dtype": factor_dtype,
        "precondition_frequency": frequency,
        "correct_bias": correct_bias,
    }

    batched = KLSOAP(params, batch_size=3, factor_workers=2, **options)
    serial = KLSOAP(copies, batch_size=1, cache_momentum=False, **options)
    for step in range(9):
        for index, (p, q) in enumerate(zip(params, copies)):
            # Exercise delayed initialization, changing cohorts, and skewed counters.
            missing = (step in (0, 1, 4) and index == 0) or (step == 5 and index == 2)
            p.grad = None if missing else torch.randn_like(p)
            q.grad = None if missing else p.grad.clone()
        before = [copy.deepcopy(batched.state.get(p, {})) for p in params]
        batched.step()
        serial.step()
        for p, q, old in zip(params, copies, before):
            torch.testing.assert_close(
                p,
                q,
                rtol=0.02 if dtype == torch.bfloat16 else 3e-5,
                atol=0.003 if dtype == torch.bfloat16 else 3e-6,
            )
            assert_core_state(
                batched.state.get(p, {}),
                serial.state.get(q, {}),
                low_precision=state_dtype is None and dtype == torch.bfloat16,
            )
            if p.grad is None:
                assert_core_state(batched.state.get(p, {}), old)


@pytest.mark.parametrize("optimizer_type", [KLSOAP, SkipStepKLSOAP])
@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_cache_rebuild_and_same_optimizer_reload(optimizer_type, legacy):
    torch.manual_seed(17)
    params = [torch.nn.Parameter(torch.randn(3, 5, dtype=torch.float64)) for _ in range(4)]
    opt = optimizer_type(
        params, batch_size=3, precondition_frequency=3, weight_decay_mode="hyperball"
    )
    for _ in range(3):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
    saved_params = [p.detach().clone() for p in params]
    saved = copy.deepcopy(opt.state_dict())
    assert all("kl_soap_projected_momentum" not in state for state in saved["state"].values())
    if legacy:
        for group in saved["param_groups"]:
            for name in ("batch_size", "cache_momentum", "factor_workers"):
                group.pop(name)
    copies = [torch.nn.Parameter(p.clone()) for p in saved_params]
    restored = optimizer_type(copies, batch_size=2)
    restored.load_state_dict(copy.deepcopy(saved))
    # Leave valid caches on the original optimizer, then reload older state into it.
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()
    for p, saved_p in zip(params, saved_params):
        p.data.copy_(saved_p)
    opt.load_state_dict(copy.deepcopy(saved))
    for _ in range(5):
        for p, q in zip(params, copies):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        opt.step()
        restored.step()
        for p, q in zip(params, copies):
            torch.testing.assert_close(p, q, rtol=1e-10, atol=1e-10)
            assert_core_state(opt.state[p], restored.state[q])


def test_persistent_state_and_cache_avoid_repeated_momentum_projection(monkeypatch):
    torch.manual_seed(3)
    params = [torch.nn.Parameter(torch.randn(3, 5)) for _ in range(3)]
    opt = KLSOAP(params, batch_size=3, precondition_frequency=3)
    calls = []
    original = algorithm._project

    def project(x, state, *, back=False):
        calls.append(back)
        return original(x, state, back=back)

    monkeypatch.setattr(algorithm, "_project", project)
    allocations = []
    for step in range(5):
        calls.clear()
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
        if step == 0:
            assert not calls  # Basis initialization skips the parameter update.
        elif step in (1, 4):
            assert calls == [False, True]  # Cold cache, or basis changed previously.
        else:
            assert calls == [True]  # Only the direction needs projection back.
        if step >= 1:
            state = opt.state[params[0]]
            allocations.append(
                tuple(
                    state[key].untyped_storage().data_ptr()
                    for key in (
                        "moment1_ema",
                        "moment2_ema",
                        "soap_left_covariance",
                        "soap_right_covariance",
                    )
                )
            )
            for key in (
                "moment1_ema",
                "moment2_ema",
                "soap_left_covariance",
                "soap_right_covariance",
            ):
                assert len({opt.state[p][key].untyped_storage().data_ptr() for p in params}) == 1
    assert len(set(allocations)) == 1


def test_rejected_step_leaves_batched_state_and_cache_unchanged():
    params = [torch.nn.Parameter(torch.randn(3, 5)) for _ in range(3)]
    opt = SkipStepKLSOAP(params, batch_size=3, precondition_frequency=10)
    for _ in range(3):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
    before = copy.deepcopy(opt.state_dict())
    cache = {
        p: (signature, value.clone())
        for p, (signature, value) in opt._kl_soap_momentum_caches.items()
    }
    opt.latest_loss = float("nan")
    opt.step()
    for p, state in zip(params, before["state"].values()):
        assert_core_state(opt.state[p], state)
        signature, value = opt._kl_soap_momentum_caches[p]
        assert signature == cache[p][0]
        torch.testing.assert_close(value, cache[p][1], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("workers", [1, 2])
def test_batched_zero_gradients_and_refresh_remain_finite(device, workers):
    params = [torch.nn.Parameter(torch.ones(3, 5, device=device)) for _ in range(3)]
    opt = KLSOAP(
        params,
        batch_size=3,
        factor_workers=workers,
        precondition_frequency=1,
        betas=(0, 0),
        shampoo_beta=0,
        eps=0,
        weight_decay_mode="hyperball",
    )
    for value in (0, 0, 1, 0, 1):
        for p in params:
            p.grad = torch.full_like(p, value)
        opt.step()
        for p in params:
            assert torch.isfinite(p).all()
            assert all(
                torch.isfinite(t).all()
                for t in opt.state[p].values()
                if isinstance(t, torch.Tensor)
            )


@pytest.mark.parametrize(
    "options",
    [
        {"batch_size": 0},
        {"batch_size": True},
        {"factor_workers": 0},
        {"factor_workers": 1.5},
        {"cache_momentum": 1},
    ],
)
def test_invalid_execution_options(options):
    with pytest.raises((ValueError, TypeError)):
        KLSOAP([torch.nn.Parameter(torch.ones(3, 5))], **options)


@pytest.mark.parametrize("transpose", [False, True])
def test_state_batch_reuse_and_fragmented_cohorts(transpose):
    storage = torch.randn(4, 3, 5)
    batch = storage.mT if transpose else storage
    packed = stack_state_tensors(list(batch.unbind()))
    assert packed.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
    torch.testing.assert_close(packed, batch, rtol=0, atol=0)
    fragmented = [batch[index] for index in (0, 2, 3)]
    rebuilt = stack_state_tensors(fragmented)
    assert rebuilt.untyped_storage().data_ptr() != storage.untyped_storage().data_ptr()
    torch.testing.assert_close(rebuilt, torch.stack(fragmented), rtol=0, atol=0)


def test_batched_clamp_uses_each_axis_size():
    eigenvalues = torch.full((4, 5), 1e-9)
    eigenvalues[0, 0] = 0
    algorithm._update_eigenvalues(eigenvalues, torch.zeros_like(eigenvalues), 0.1, 4000)
    expected = torch.full_like(eigenvalues, 0.01)
    expected[0, 0] = 0
    torch.testing.assert_close(eigenvalues, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_moment_scalars_keep_original_rounding(dtype):
    torch.manual_seed(17)
    params = [torch.nn.Parameter(torch.zeros(8, 16, dtype=dtype)) for _ in range(2)]
    optimizer = KLSOAP(params, batch_size=2, cache_momentum=False, weight_decay=0)
    expected = []
    for p in params:
        state = optimizer.state[p]
        algorithm.init_kl_soap_state(state, p)
        state["soap_left_orthogonal"] = torch.eye(8)
        state["soap_right_orthogonal"] = torch.eye(16)
        state["kl_soap_left_eigenvalues"] = torch.full((8,), 0.1)
        state["kl_soap_right_eigenvalues"] = torch.full((16,), 0.1)
        state["moment1_ema"].copy_(torch.randn_like(p))
        state["moment2_ema"].copy_(torch.rand_like(p))
        p.grad = torch.randn_like(p)
        first = state["moment1_ema"].clone().lerp_(p.grad, 1 - 0.9)
        second = state["moment2_ema"].clone().mul_(0.98).addcmul_(p.grad, p.grad, value=1 - 0.98)
        expected.append((first, second))
    optimizer.step()
    for p, (first, second) in zip(params, expected):
        torch.testing.assert_close(optimizer.state[p]["moment1_ema"], first, rtol=0, atol=0)
        torch.testing.assert_close(optimizer.state[p]["moment2_ema"], second, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("workers", [2, 4])
def test_qr_solver_streams_complete_on_the_caller_stream(workers):
    torch.manual_seed(42)
    matrices = torch.randn(5, 16, 16, device="cuda", dtype=torch.float64)
    covariance = matrices @ matrices.mT + torch.eye(16, device="cuda", dtype=torch.float64)
    basis = torch.linalg.qr(torch.randn_like(matrices))[0]
    expected = algorithm._refresh_basis(covariance, basis, 1)
    for _ in range(3):
        result = algorithm._refresh_basis(covariance, basis, workers)
        # Consume results immediately on the caller stream; worker events must
        # protect both this use and allocator lifetimes without a host sync.
        gram = result.mT @ result
        torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(
            gram, torch.eye(16, device="cuda", dtype=torch.float64).expand_as(gram)
        )
