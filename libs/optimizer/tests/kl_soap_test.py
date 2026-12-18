"""KL-SOAP equation, basis tracking, and Hyperball lifecycle checks."""

import copy

import pytest
import torch

from lobotomy.optimizer import KLSOAP, SkipStepKLSOAP, SkipStepSOAP
from lobotomy.optimizer.algorithms.kl_soap import init_kl_soap_state
from lobotomy.optimizer.optimizers.kl_soap import kl_soap_step


def assert_state_equal(first, second):
    assert first.keys() == second.keys()
    for key, value in first.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, second[key])
        else:
            assert value == second[key]


@pytest.mark.parametrize("frequency", [1, 3])
def test_matches_coupled_kl_and_adam_equations(frequency):
    torch.manual_seed(42)
    p = torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float64))
    expected = p.detach().clone()
    opt = KLSOAP(
        [p],
        lr=0.03,
        betas=(0.8, 0.9),
        shampoo_beta=0.7,
        weight_decay=0,
        precondition_frequency=frequency,
    )
    first = torch.randn_like(p)
    p.grad = first
    opt.step()
    left_cov = 0.3 * first @ first.T / 4
    right_cov = 0.3 * first.T @ first / 3
    left = torch.linalg.eigh(left_cov)[1].flip(1)
    right = torch.linalg.eigh(right_cov)[1].flip(1)
    left_values = torch.full((3,), 0.1, dtype=p.dtype)
    right_values = torch.full((4,), 0.1, dtype=p.dtype)
    momentum, variance = torch.zeros_like(p), torch.zeros_like(p)
    torch.testing.assert_close(p, expected)
    assert opt.state[p]["_kl_soap_step"] == 0
    for step in range(1, 8):
        gradient = torch.randn_like(p)
        projected = left.T @ gradient @ right
        momentum = 0.8 * momentum + 0.2 * gradient
        variance = 0.9 * variance + 0.1 * projected.square()
        expected -= 0.03 * left @ ((left.T @ momentum @ right) / (variance.sqrt() + 1e-8)) @ right.T
        # Direct inverse matrices provide an independent check of the factored
        # inverse-square-root products used by the implementation.
        left_inverse = left @ torch.diag(1 / left_values) @ left.T
        right_inverse = right @ torch.diag(1 / right_values) @ right.T
        left_target = gradient @ right_inverse @ gradient.T / 4
        right_target = gradient.T @ left_inverse @ gradient / 3
        left_cov = 0.7 * left_cov + 0.3 * left_target
        right_cov = 0.7 * right_cov + 0.3 * right_target
        left_values = (0.7 * left_values + 0.3 * (left.T @ left_target @ left).diag()).clamp(
            min=0.01
        )
        right_values = (0.7 * right_values + 0.3 * (right.T @ right_target @ right).diag()).clamp(
            min=0.01
        )
        if step % frequency == 0:
            left = torch.linalg.qr(left_cov @ left)[0]
            right = torch.linalg.qr(right_cov @ right)[0]
        p.grad = gradient
        opt.step()
        state = opt.state[p]
        torch.testing.assert_close(p, expected, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(state["soap_left_covariance"], left_cov)
        torch.testing.assert_close(state["soap_right_covariance"], right_cov)
        torch.testing.assert_close(state["kl_soap_left_eigenvalues"], left_values)
        torch.testing.assert_close(state["kl_soap_right_eigenvalues"], right_values)
        torch.testing.assert_close(state["moment2_ema"], variance)


@pytest.mark.parametrize("optimizer_type", [KLSOAP, SkipStepKLSOAP])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_hyperball_direction_radius_and_checkpoint(optimizer_type, dtype):
    torch.manual_seed(123)
    p = torch.nn.Parameter(torch.randn(3, 4).to(dtype))
    base = torch.nn.Parameter(p.detach().clone())
    opt = optimizer_type(
        [p],
        lr=0.13,
        dtype=torch.float32 if dtype == torch.bfloat16 else None,
        weight_decay=0.7,
        weight_decay_mode="hyperball",
        precondition_frequency=2,
    )
    ref = optimizer_type([base], lr=1, dtype=opt.dtype, weight_decay_mode="none")
    radius = p.detach().double().norm() if dtype == torch.float64 else p.detach().float().norm()
    for _ in range(5):
        gradient = torch.randn_like(p)
        p.grad = gradient.clone()
        # Evaluate on a zero FP32 target to avoid BF16 subtraction rounding.
        base.data.zero_()
        base.grad = gradient.clone()
        ref.param_groups[0]["precondition_frequency"] = 2
        ref.step()
        direction = -base.detach().to(radius.dtype)
        # For BF16 the reference target rounds its direction. Use the shared
        # FP32 state in a functional call to get the unrounded base direction.
        if dtype == torch.bfloat16:
            probe = torch.zeros(p.shape, dtype=torch.float32)
            if opt.state[p]:
                probe_state = copy.deepcopy(opt.state[p])
            else:
                probe_state = {}
                init_kl_soap_state(probe_state, probe)
            kl_soap_step(
                probe,
                gradient,
                probe_state,
                lr=1,
                betas=(0.9, 0.98),
                shampoo_beta=-1,
                eps=1e-8,
                weight_decay=0,
                precondition_frequency=2,
            )
            direction = -probe
        expected = p.detach().to(radius.dtype).clone()
        if direction.norm() > 0:
            trial = expected - 0.13 * radius * direction / direction.norm()
            expected = radius * trial / trial.norm()
        opt.step()
        torch.testing.assert_close(p, expected.to(dtype))
        torch.testing.assert_close(
            p.detach().to(radius.dtype).norm(),
            radius,
            rtol=0.004 if dtype == torch.bfloat16 else 1e-10,
            atol=1e-10,
        )
    q = torch.nn.Parameter(p.detach().clone())
    restored = optimizer_type([q])
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert_state_equal(opt.state[p], restored.state[q])
    assert (
        restored.state[q]["soap_left_covariance"].dtype
        == opt.state[p]["soap_left_covariance"].dtype
    )
    for _ in range(3):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
        opt.step()
        restored.step()
        torch.testing.assert_close(q, p)
        assert_state_equal(opt.state[p], restored.state[q])


def test_rejected_and_missing_gradients_preserve_state():
    p = torch.nn.Parameter(torch.randn(3, 4))
    opt = SkipStepKLSOAP([p], weight_decay_mode="hyperball")
    p.grad = torch.randn_like(p)
    opt.step()
    before, state = p.detach().clone(), copy.deepcopy(opt.state[p])
    p.grad = torch.full_like(p, 100)
    opt.latest_loss = float("nan")
    opt.step()
    assert opt.step_skipped.item() == 1
    torch.testing.assert_close(p, before)
    assert_state_equal(state, opt.state[p])
    p.grad = None
    opt.latest_loss = 1.0
    opt.step()
    assert_state_equal(state, opt.state[p])


@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (4, 1), (3, 4)])
@pytest.mark.parametrize("correct_bias", [False, True])
def test_zero_gradients_and_rank_deficient_matrices_remain_finite(shape, correct_bias):
    p = torch.nn.Parameter(torch.ones(shape))
    opt = KLSOAP(
        [p],
        betas=(0, 0),
        shampoo_beta=0,
        weight_decay=0,
        precondition_frequency=1,
        eps=0,
        correct_bias=correct_bias,
    )
    for value in (0, 0, 1, 0, 1):
        p.grad = torch.full_like(p, value)
        opt.step()
        assert torch.isfinite(p).all()
        for tensor in opt.state[p].values():
            if isinstance(tensor, torch.Tensor):
                assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("correct_bias", [False, True])
def test_bias_correction_and_per_group_options(correct_bias):
    p = torch.nn.Parameter(torch.randn(2, 3, dtype=torch.float64))
    opt = KLSOAP(
        [{"params": [p], "init_factor": 0.3, "correct_bias": correct_bias}],
        lr=0.2,
        weight_decay=0,
        precondition_frequency=100,
    )
    p.grad = torch.randn_like(p)
    opt.step()
    torch.testing.assert_close(
        opt.state[p]["kl_soap_left_eigenvalues"], torch.full((2,), 0.3, dtype=p.dtype)
    )
    before = p.detach().clone()
    left, right = (
        opt.state[p]["soap_left_orthogonal"],
        opt.state[p]["soap_right_orthogonal"],
    )
    p.grad = torch.randn_like(p)
    projected = left.T @ p.grad @ right
    expected = (
        projected / (projected.abs() + 1e-8)
        if correct_bias
        else 0.1 * projected / ((0.02 * projected.square()).sqrt() + 1e-8)
    )
    opt.step()
    torch.testing.assert_close(p, before - 0.2 * left @ expected @ right.T)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"init_factor": 0},
        {"init_factor": float("nan")},
        {"max_clamp_value": 0},
        {"max_clamp_value": 1.5},
        {"correct_bias": 1},
        {"precondition_frequency": 0},
    ],
)
def test_validates_options(kwargs):
    expected_error = TypeError if "correct_bias" in kwargs else ValueError
    with pytest.raises(expected_error):
        KLSOAP([torch.nn.Parameter(torch.ones(2, 3))], **kwargs)


@pytest.mark.parametrize("shape", [(2, 3, 4), (0,), (2, 0)])
def test_rejects_unsupported_or_empty_parameters(shape):
    with pytest.raises(ValueError):
        KLSOAP([torch.nn.Parameter(torch.ones(shape))])


def test_functional_fractional_hyperball_step_and_zero_factor():
    torch.manual_seed(7)
    p = torch.randn(2, 3, dtype=torch.float64)
    state = {}
    init_kl_soap_state(state, p)
    options = {
        "lr": 0.2,
        "betas": (0.8, 0.9),
        "shampoo_beta": 0.7,
        "eps": 1e-8,
        "weight_decay": 0.5,
        "precondition_frequency": 10,
    }
    before_state = copy.deepcopy(state)
    assert not kl_soap_step(
        p,
        torch.randn_like(p),
        state,
        step_factor=0,
        weight_decay_mode="hyperball",
        **options,
    )
    assert_state_equal(state, before_state)
    kl_soap_step(p, torch.randn_like(p), state, weight_decay_mode="hyperball", **options)
    gradient = torch.randn_like(p)
    target = torch.zeros_like(p)
    probe = copy.deepcopy(state)
    kl_soap_step(
        target,
        gradient,
        probe,
        step_factor=0.5,
        weight_decay_mode="none",
        **{**options, "lr": 1.0, "weight_decay": 0.0},
    )
    direction = -target
    radius = state["hyperball_radius"]
    trial = p - 0.1 * radius * direction / direction.norm()
    expected = radius * trial / trial.norm()
    kl_soap_step(
        p,
        gradient,
        state,
        step_factor=torch.tensor(0.5),
        weight_decay_mode="hyperball",
        **options,
    )
    torch.testing.assert_close(p, expected)


def test_closure_returns_loss_and_missing_gradient_does_not_initialize():
    p = torch.nn.Parameter(torch.randn(2, 3))
    opt = KLSOAP([p])
    opt.step()
    assert not opt.state

    def closure():
        opt.zero_grad()
        loss = p.square().sum()
        loss.backward()
        return loss

    loss = opt.step(closure)
    assert isinstance(loss, torch.Tensor)
    assert opt.state[p]["_kl_soap_step"] == 0


@pytest.mark.parametrize("frequency", [1, 3])
def test_vectors_match_full_covariance_and_rotated_adam(frequency):
    torch.manual_seed(17)
    p = torch.nn.Parameter(torch.randn(2, dtype=torch.float64))
    expected = p.detach().clone()
    opt = KLSOAP(
        [p],
        lr=0.03,
        betas=(0.8, 0.9),
        shampoo_beta=0.7,
        precondition_frequency=frequency,
        weight_decay=0,
        max_clamp_value=None,
    )
    # A two-coordinate vector leaves only one null eigenvector at warmup;
    # its initial basis is unambiguous despite the rank-one covariance.
    p.grad = torch.tensor([1.0, 0.0], dtype=p.dtype)
    covariance = 0.3 * torch.outer(p.grad, p.grad)
    basis = torch.linalg.eigh(covariance)[1].flip(1)
    values = torch.full_like(p, 0.1)
    momentum, variance = torch.zeros_like(p), torch.zeros_like(p)
    opt.step()
    torch.testing.assert_close(p, expected)
    assert "soap_right_covariance" not in opt.state[p]
    for step in range(1, 8):
        p.grad = torch.randn_like(p)
        projected = basis.T @ p.grad
        momentum = 0.8 * momentum + 0.2 * p.grad
        variance = 0.9 * variance + 0.1 * projected.square()
        expected -= 0.03 * basis @ ((basis.T @ momentum) / (variance.sqrt() + 1e-8))
        covariance = 0.7 * covariance + 0.3 * torch.outer(p.grad, p.grad)
        values = 0.7 * values + 0.3 * projected.square()
        if step % frequency == 0:
            basis = torch.linalg.qr(covariance @ basis)[0]
        opt.step()
        torch.testing.assert_close(p, expected, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(opt.state[p]["soap_left_covariance"], covariance)
        torch.testing.assert_close(opt.state[p]["kl_soap_left_eigenvalues"], values)
        torch.testing.assert_close(opt.state[p]["moment2_ema"], variance)


@pytest.mark.parametrize("correct_bias", [False, True])
@pytest.mark.parametrize("weight_decay_mode", ["adamw", "adamc", "hyperball"])
def test_scalar_matches_scalar_adam_without_decompositions(
    monkeypatch, correct_bias, weight_decay_mode
):
    def decomposition_not_needed(*args, **kwargs):
        raise AssertionError("Scalars should never run eigendecomposition or QR")

    monkeypatch.setattr(torch.linalg, "eigh", decomposition_not_needed)
    monkeypatch.setattr(torch.linalg, "qr", decomposition_not_needed)
    p = torch.nn.Parameter(torch.tensor(1.4, dtype=torch.float64))
    expected = p.detach().clone()
    momentum, variance = torch.zeros_like(p), torch.zeros_like(p)
    opt = KLSOAP(
        [p],
        lr=0.03,
        betas=(0.8, 0.9),
        weight_decay=0.2,
        precondition_frequency=1,
        correct_bias=correct_bias,
        weight_decay_mode=weight_decay_mode,
    )
    p.grad = torch.tensor(0.4, dtype=p.dtype)
    opt.step()
    torch.testing.assert_close(p, expected)
    for step, value in enumerate([0.7, -0.2, 1.1, 0.0], start=1):
        p.grad = torch.tensor(value, dtype=p.dtype)
        momentum = 0.8 * momentum + 0.2 * p.grad
        variance = 0.9 * variance + 0.1 * p.grad.square()
        if correct_bias:
            direction = (momentum / (1 - 0.8**step)) / ((variance / (1 - 0.9**step)).sqrt() + 1e-8)
        else:
            direction = momentum / (variance.sqrt() + 1e-8)
        decay = {"adamw": 0.03 * 0.2, "adamc": 0.03**2 * 0.2, "hyperball": 0}[weight_decay_mode]
        expected = expected * (1 - decay) - 0.03 * direction
        opt.step()
        torch.testing.assert_close(p, expected)
        assert p.ndim == 0
        assert opt.state[p]["moment1_ema"].ndim == 0
        assert "hyperball_radius" not in opt.state[p]


@pytest.mark.parametrize("optimizer_type", [KLSOAP, SkipStepKLSOAP])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_mixed_rank_checkpoint_and_hyperball_routing(optimizer_type, dtype):
    torch.manual_seed(19)
    parameters = [torch.nn.Parameter(torch.randn(shape).to(dtype)) for shape in [(), (4,), (2, 3)]]
    opt = optimizer_type(
        parameters,
        dtype=torch.float32 if dtype == torch.bfloat16 else None,
        precondition_frequency=2,
        weight_decay_mode="hyperball",
    )
    for _ in range(4):
        for p in parameters:
            p.grad = torch.randn_like(p)
        opt.step()
    assert all(("hyperball_radius" in opt.state[p]) == (p.ndim == 2) for p in parameters)
    copies = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
    restored = optimizer_type(copies)
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    for _ in range(3):
        for p, q in zip(parameters, copies):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        opt.step()
        restored.step()
        for p, q in zip(parameters, copies):
            torch.testing.assert_close(p, q)
            assert_state_equal(opt.state[p], restored.state[q])
    if optimizer_type == SkipStepKLSOAP:
        before = [p.detach().clone() for p in parameters]
        states = [copy.deepcopy(opt.state[p]) for p in parameters]
        opt.latest_loss = float("nan")
        opt.step()
        for p, value, state in zip(parameters, before, states):
            torch.testing.assert_close(p, value)
            assert_state_equal(opt.state[p], state)


@pytest.mark.parametrize("optimizer_type", [SkipStepKLSOAP, SkipStepSOAP])
def test_accepted_skip_step_does_not_read_device_step_factor(optimizer_type):
    p = torch.nn.Parameter(torch.randn(3, 4))
    opt = optimizer_type([p], precondition_frequency=10)
    p.grad = torch.randn_like(p)
    opt.step()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        opt.step()
    assert "aten::item" not in {event.key for event in profile.key_averages()}
