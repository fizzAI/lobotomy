"""KL-SOAP for matrices, vectors, and scalars (arXiv:2509.03378v10).

The coupled covariance and eigenvalue EMAs use the *previous* estimates of
both factors. Adam runs in that basis before the preconditioner is updated.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from ..runtime.batching import stack_state_tensors
from .adam import StepFactor, adam_bias_corrections, adam_denominator, init_adam_state
from .soap import (
    _soap_eigenbasis,
    init_soap_state,
    initialize_soap_basis,
)

_QR_READY: set[tuple] = set()
_QR_LOCK = threading.Lock()
_MOMENTUM_CACHE = "kl_soap_projected_momentum"
_MOMENTUM_CACHE_STEP = "_kl_soap_projected_momentum_step"


def init_kl_soap_state(state, p, *, dtype=None, preconditioner_dtype=None):
    """Initialize native KL-SOAP state, with one covariance factor per axis.

    Vectors use a full n-by-n covariance; scalars use a single scalar factor.
    Their moments retain the parameter's original shape. Matrices use the
    existing two-factor SOAP state layout for checkpoint compatibility.
    """
    if p.ndim > 2:
        raise ValueError("KL-SOAP supports scalars, vectors, and matrices only.")
    if p.ndim == 2:
        init_soap_state(
            state,
            p,
            dtype=dtype,
            preconditioner_dtype=preconditioner_dtype,
            step_key="_kl_soap_step",
        )
        return
    init_adam_state(state, p, dtype=dtype, step_key="_kl_soap_step")
    factor_dtype = preconditioner_dtype or (
        torch.float64 if (dtype or p.dtype) == torch.float64 else torch.float32
    )
    size = p.numel()
    state["soap_left_covariance"] = torch.zeros((size, size), device=p.device, dtype=factor_dtype)
    state["soap_left_orthogonal"] = None


def kl_soap_is_initialized(state):
    return state.get("soap_left_orthogonal") is not None


def _project(x, state, *, back=False):
    left = state["soap_left_orthogonal"]
    if x.ndim >= 2:
        right = state["soap_right_orthogonal"]
        x = x.to(left.dtype)
        return left @ x @ right.mT if back else left.mT @ x @ right
    x_in_basis_dtype = x.to(left.dtype)
    if x.numel() == 1:
        return x_in_basis_dtype
    basis = left if back else left.T
    return (basis @ x_in_basis_dtype).reshape(x.shape)


def kl_soap_gradient_projections(grad, state):
    """Project once and retain products needed by the covariance update."""
    left = state["soap_left_orthogonal"]
    g = grad.to(left.dtype)
    if g.ndim < 2:
        return _project(g, state), None, None
    right = state["soap_right_orthogonal"]
    left_gradient = left.mT @ g
    right_gradient = g @ right
    return left_gradient @ right, left_gradient, right_gradient


def kl_soap_direction(
    grad,
    state,
    *,
    betas,
    step,
    eps,
    correct_bias=False,
    step_factor: StepFactor = 1.0,
    projected_grad=None,
    cache_momentum=False,
):
    """Return the Adam direction in KL-Shampoo's eigenbasis.

    Original-coordinate momentum is always retained. An optional derived cache
    avoids projecting it on every step while the basis is fixed. Cache updates
    require matching FP32/FP64 moment and basis dtypes; lower-precision moments
    retain their original rounding behavior. Bias correction is optional.
    """
    if projected_grad is None:
        projected_grad = _project(grad, state)
    moment1, moment2 = state["moment1_ema"], state["moment2_ema"]
    use_cache = (
        cache_momentum
        and grad.ndim >= 2
        and moment1.dtype == state["soap_left_orthogonal"].dtype
        and moment1.dtype in (torch.float32, torch.float64)
        and isinstance(step_factor, (int, float))
        and step_factor == 1
    )
    if use_cache:
        if _MOMENTUM_CACHE not in state or state.get(_MOMENTUM_CACHE_STEP) != step - 1:
            state[_MOMENTUM_CACHE] = _project(moment1, state)
        momentum = state[_MOMENTUM_CACHE]
    elif _MOMENTUM_CACHE in state:
        state[_MOMENTUM_CACHE_STEP] = -1

    variance_grad = projected_grad.to(moment2.dtype)
    if grad.ndim == 3 and isinstance(step_factor, (int, float)) and step_factor == 1:
        # Batch state retains per-parameter views, enabling multi-tensor EMAs.
        torch._foreach_lerp_(
            list(moment1.unbind()), list(grad.to(moment1.dtype).unbind()), 1 - betas[0]
        )
        if moment2.dtype in (torch.float16, torch.bfloat16):
            # foreach_mul_ rounds beta to the buffer dtype; retain the ordinary
            # FP32 scalar multiplication used for low-precision moment state.
            for value in moment2.unbind():
                value.mul_(betas[1])
        else:
            torch._foreach_mul_(list(moment2.unbind()), betas[1])
        projected_list = list(variance_grad.unbind())
        torch._foreach_addcmul_(
            list(moment2.unbind()), projected_list, projected_list, 1 - betas[1]
        )
    elif isinstance(step_factor, (int, float)) and step_factor == 1:
        moment1.lerp_(grad.to(moment1.dtype), 1 - betas[0])
        moment2.mul_(betas[1]).addcmul_(variance_grad, variance_grad, value=1 - betas[1])
    else:
        moment1.lerp_(grad.to(moment1.dtype), step_factor * (1 - betas[0]))
        moment2.mul_(1 - step_factor * (1 - betas[1]))
        moment2.add_(step_factor * variance_grad.square(), alpha=1 - betas[1])
    if use_cache:
        if grad.ndim == 3:
            torch._foreach_lerp_(
                list(momentum.unbind()), list(projected_grad.unbind()), 1 - betas[0]
            )
        else:
            momentum.lerp_(projected_grad, 1 - betas[0])
        state[_MOMENTUM_CACHE_STEP] = step
    else:
        momentum = _project(moment1, state)
    if correct_bias:
        momentum = momentum / adam_bias_corrections(betas, step)[0]
        denom = adam_denominator(state["moment2_ema"], beta2=betas[1], step=step, eps=eps)
    else:
        denom = state["moment2_ema"].sqrt().add_(eps)
    denom = denom.to(momentum.dtype)
    scaled = momentum / torch.where(denom > 0, denom, torch.ones_like(denom))
    return _project(scaled, state, back=True).to(moment1.dtype)


def _update_eigenvalues(values, diagonal, weight, max_clamp_value):
    values.lerp_(diagonal, weight)
    if max_clamp_value is not None:
        cap = max(10, min(values.shape[-1], max_clamp_value))
        # Directly clamp eigenvalues rather than round-tripping through an
        # inverse square root and reciprocal. Zero keeps the reference's
        # pseudoinverse behavior and can recover on later nonzero gradients.
        values.copy_(torch.where(values > 0, values.clamp_min(1 / cap**2), values))


def update_kl_soap_preconditioner(
    grad,
    state,
    *,
    beta,
    step,
    precondition_frequency,
    init_factor=0.1,
    max_clamp_value=4000,
    step_factor: StepFactor = 1.0,
    projections=None,
):
    """Update coupled factors and eigenvalue EMAs, then periodically run QR.

    Eigenvalues are stored explicitly; after each EMA, the reference inverse
    square-root clamp is reflected back into the stored estimates. QR keeps
    column order, so neither eigenvalues nor Adam variances are permuted.
    Returns True on the first gradient, which only initializes the basis.
    """
    left_cov = state["soap_left_covariance"]
    g = grad.to(left_cov.dtype)
    weight = step_factor * (1.0 - beta)
    if g.ndim < 2:
        vector = g.reshape(-1)
        target = torch.outer(vector, vector)
        if not kl_soap_is_initialized(state):
            left_cov.lerp_(target, weight)
            state["soap_left_orthogonal"] = (
                torch.ones_like(left_cov) if vector.numel() == 1 else _soap_eigenbasis(left_cov)
            )
            state["kl_soap_left_eigenvalues"] = torch.full_like(vector, init_factor)
            return True
        projected = projections[0] if projections is not None else _project(g, state)
        left_cov.lerp_(target, weight)
        _update_eigenvalues(
            state["kl_soap_left_eigenvalues"],
            projected.reshape(-1).square(),
            weight,
            max_clamp_value,
        )
        if vector.numel() > 1 and step > 0 and step % precondition_frequency == 0:
            state["soap_left_orthogonal"] = _refresh_basis(left_cov, state["soap_left_orthogonal"])
        return False

    right_cov = state["soap_right_covariance"]
    rows, cols = g.shape
    if not kl_soap_is_initialized(state):
        left_cov.lerp_(g @ g.T / cols, weight)
        right_cov.lerp_(g.T @ g / rows, weight)
        initialize_soap_basis(state)
        state["kl_soap_left_eigenvalues"] = torch.full(
            (rows,),
            init_factor,
            device=g.device,
            dtype=g.dtype,
        )
        state["kl_soap_right_eigenvalues"] = torch.full(
            (cols,),
            init_factor,
            device=g.device,
            dtype=g.dtype,
        )
        return True

    _update_matrix_preconditioner(
        g,
        state,
        weight=weight,
        step=step,
        precondition_frequency=precondition_frequency,
        max_clamp_value=max_clamp_value,
        projections=projections,
    )
    return False


def _update_covariance(covariance, half, weight, normalizer):
    # Keep tensor/fractional step factors supported by the functional API.
    if isinstance(weight, (int, float)):
        if half.ndim == 3:
            covariance.baddbmm_(half, half.mT, beta=1 - weight, alpha=weight / normalizer)
        else:
            covariance.addmm_(half, half.mT, beta=1 - weight, alpha=weight / normalizer)
    else:
        covariance.lerp_(half @ half.mT / normalizer, weight)


def _update_matrix_preconditioner(
    g,
    state,
    *,
    weight,
    step,
    precondition_frequency,
    max_clamp_value,
    projections=None,
    factor_workers=1,
):
    rows, cols = g.shape[-2:]
    left_cov = state["soap_left_covariance"]
    right_cov = state["soap_right_covariance"]
    left = state["soap_left_orthogonal"]
    right = state["soap_right_orthogonal"]
    left_values = state["kl_soap_left_eigenvalues"]
    right_values = state["kl_soap_right_eigenvalues"]
    # Initial estimates are deliberately not clamped, matching the reference.
    left_inv = left_values.rsqrt().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    right_inv = right_values.rsqrt().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    if projections is None:
        projections = kl_soap_gradient_projections(g, state)
    projected, left_gradient, right_gradient = projections
    left_half = right_gradient * right_inv.unsqueeze(-2)
    right_half = left_gradient * left_inv.unsqueeze(-1)
    left_diag = (projected * right_inv.unsqueeze(-2)).square().mean(dim=-1)
    right_diag = (projected * left_inv.unsqueeze(-1)).square().mean(dim=-2)

    _update_covariance(left_cov, left_half, weight, cols)
    _update_covariance(right_cov, right_half.mT, weight, rows)
    # Compute both targets before mutating either side (simultaneous update).
    for values, diagonal in ((left_values, left_diag), (right_values, right_diag)):
        _update_eigenvalues(values, diagonal, weight, max_clamp_value)

    if step > 0 and step % precondition_frequency == 0:
        for axis, covariance, basis in (
            ("left", left_cov, left),
            ("right", right_cov, right),
        ):
            state[f"soap_{axis}_orthogonal"] = _refresh_basis(covariance, basis, factor_workers)
        if _MOMENTUM_CACHE in state:
            state[_MOMENTUM_CACHE_STEP] = -1


def _refresh_basis(covariance, basis, factor_workers=1):
    matrix = (
        covariance if covariance.dtype in (torch.float32, torch.float64) else covariance.float()
    )
    products = matrix @ basis.to(matrix.dtype)
    if products.ndim != 3 or not products.is_cuda or factor_workers == 1 or len(products) == 1:
        refreshed = torch.linalg.qr(products)[0].to(basis.dtype)
        # QR returns column-major Q. Use one canonical batched layout so a
        # checkpoint reload/repack does not select a different GEMM layout.
        return refreshed.contiguous() if products.ndim == 3 else refreshed

    # Initialize the CUDA solver on the caller before concurrent first use.
    # Keep its first result instead of running a redundant warmup decomposition.
    first = None
    key = (products.device, products.dtype)
    with _QR_LOCK:
        if key not in _QR_READY:
            first = torch.linalg.qr(products[0])[0]
            _QR_READY.add(key)
    current = torch.cuda.current_stream(products.device)
    ready = torch.cuda.Event()
    ready.record(current)

    def solve(indices):
        with torch.cuda.device(products.device), torch.no_grad():
            stream = torch.cuda.Stream(device=products.device)
            stream.wait_event(ready)
            with torch.cuda.stream(stream), torch.autocast("cuda", enabled=False):
                qs = [(index, torch.linalg.qr(products[index])[0]) for index in indices]
                done = torch.cuda.Event()
                done.record(stream)
            products.record_stream(stream)
            for _, q in qs:
                q.record_stream(current)
            return qs, done

    start = 1 if first is not None else 0
    workers = min(factor_workers, len(products) - start)
    indices = [range(start + worker, len(products), workers) for worker in range(workers)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(solve, indices))
    for _, done in results:
        current.wait_event(done)
    qs = {} if first is None else {0: first}
    for values, _ in results:
        qs.update(values)
    return torch.stack([qs[index] for index in range(len(products))]).to(basis.dtype)


def kl_soap_matrix_directions(
    grads,
    states,
    *,
    betas,
    step,
    eps,
    correct_bias,
    cache_momentum,
    momentum_caches=None,
):
    """Compute equal-shaped matrix directions using persistent batched state.

    All states must be initialized and share counters and dtypes. Returned
    working state is committed by :func:`update_kl_soap_matrix_states` after
    the parameter updates. This preserves coupled preconditioner ordering.
    """
    keys = (
        "moment1_ema",
        "moment2_ema",
        "soap_left_covariance",
        "soap_right_covariance",
        "soap_left_orthogonal",
        "soap_right_orthogonal",
        "kl_soap_left_eigenvalues",
        "kl_soap_right_eigenvalues",
    )
    batch = {key: stack_state_tensors([state[key] for state in states]) for key in keys}
    for key in ("soap_left_orthogonal", "soap_right_orthogonal"):
        # DCP loads into its initialized eigenbasis buffers, which can be
        # column-major even when the checkpoint used row-major batched Q.
        batch[key] = batch[key].contiguous()
    if momentum_caches is not None and all(value is not None for value in momentum_caches):
        batch[_MOMENTUM_CACHE] = stack_state_tensors(momentum_caches)
        batch[_MOMENTUM_CACHE_STEP] = step - 1
    # Preserve original gradient precision when moments and factors differ.
    grad = stack_state_tensors(grads)
    projections = kl_soap_gradient_projections(grad, batch)
    directions = kl_soap_direction(
        grad,
        batch,
        betas=betas,
        step=step,
        eps=eps,
        correct_bias=correct_bias,
        projected_grad=projections[0],
        cache_momentum=cache_momentum,
    )
    return directions, (grad, batch, projections)


def update_kl_soap_matrix_states(
    states,
    working,
    *,
    beta,
    step,
    precondition_frequency,
    max_clamp_value,
    factor_workers,
):
    """Update coupled matrix factors and retain per-parameter checkpoint views."""
    grad, batch, projections = working
    _update_matrix_preconditioner(
        grad.to(batch["soap_left_covariance"].dtype),
        batch,
        weight=1 - beta,
        step=step,
        precondition_frequency=precondition_frequency,
        max_clamp_value=max_clamp_value,
        projections=projections,
        factor_workers=factor_workers,
    )
    for index, state in enumerate(states):
        for key, value in batch.items():
            # The derived cache is runtime-only, keeping old native/DCP checkpoint
            # schemas unchanged. Rebuild it after a restore or basis refresh.
            if key in (_MOMENTUM_CACHE, _MOMENTUM_CACHE_STEP):
                continue
            state[key] = value[index] if isinstance(value, torch.Tensor) else value
        state["_kl_soap_step"] = step
