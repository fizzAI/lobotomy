"""Mousse curvature statistics and whitened spectral update directions.

Reference: https://github.com/Anti-Entrophic/Mousse (see NOTICE.md).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import torch

from .orthogonalization import orthogonalize

# The authors' NS5 sequence, distinct from this library's Polar Express backend.
MOUSSE_NS_COEFFICIENTS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def mousse_newton_schulz(source: torch.Tensor, *, steps: int, eps: float):
    """Authors' BF16 NS kernel, with optional truncation of its five steps."""
    x = source.to(torch.bfloat16)
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for a, b, c in MOUSSE_NS_COEFFICIENTS[:steps]:
        gram = x @ x.mT
        polynomial = b * gram + c * (gram @ gram)
        x = a * x + polynomial @ x
    return x.mT if tall else x


def _axes(side: str):
    return ("left", "right") if side == "both" else (side,)


def init_mousse_state(state: dict, p: torch.Tensor, *, dtype=None, side="both") -> None:
    """Allocate original-coordinate momentum and FP32-or-better factors."""
    state_dtype = dtype or p.dtype
    pc_dtype = torch.float64 if state_dtype == torch.float64 else torch.float32
    state["momentum_buffer"] = torch.zeros_like(p, dtype=state_dtype)
    state["_mousse_step"] = 0
    state["_precondition_side_code"] = ("both", "left", "right").index(side)
    for axis in _axes(side):
        size = p.shape[0 if axis == "left" else 1]
        state[f"{axis}_covariance"] = torch.zeros(size, size, dtype=pc_dtype, device=p.device)
        state[f"{axis}_basis"] = None
        state[f"{axis}_scale"] = None
        state[f"{axis}_root"] = None


_CUDA_DECOMPOSITION_READY = set()
_CUDA_DECOMPOSITION_LOCK = Lock()


def _decompose(matrix, basis, root, method, qr_iterations, workers):
    if matrix.ndim == 3 and matrix.is_cuda and workers > 1:
        # eigh synchronizes its calling CPU thread. Independent streams let
        # several solvers overlap without changing any factor's input/algorithm.
        # PyTorch lazily loads CUDA solver wrappers. Initialize each operation
        # on the caller before workers enter it, avoiding first-call races.
        operation = "qr" if method == "qr" and basis is not None else "eigh"
        key = (matrix.device, matrix.dtype, operation)
        with _CUDA_DECOMPOSITION_LOCK:
            if key not in _CUDA_DECOMPOSITION_READY:
                _decompose(
                    matrix[0],
                    None if basis is None else basis[0],
                    None if root is None else root[0],
                    method,
                    qr_iterations,
                    1,
                )
                _CUDA_DECOMPOSITION_READY.add(key)
        current = torch.cuda.current_stream(matrix.device)
        ready = torch.cuda.Event()
        ready.record(current)

        def solve(index):
            with torch.cuda.device(matrix.device), torch.no_grad():
                stream = torch.cuda.Stream(device=matrix.device)
                stream.wait_event(ready)
                with torch.cuda.stream(stream), torch.autocast("cuda", enabled=False):
                    values, vectors = _decompose(
                        matrix[index],
                        None if basis is None else basis[index],
                        None if root is None else root[index],
                        method,
                        qr_iterations,
                        1,
                    )
                    done = torch.cuda.Event()
                    done.record(stream)
                # Inputs were allocated on the parent stream, and outputs on the
                # worker stream. Tell the allocator about both cross-stream uses.
                for value in (matrix, basis, root):
                    if value is not None:
                        value.record_stream(stream)
                values.record_stream(current)
                vectors.record_stream(current)
                return values, vectors, done

        with ThreadPoolExecutor(max_workers=min(workers, len(matrix))) as pool:
            results = list(pool.map(solve, range(len(matrix))))
        for _, _, done in results:
            current.wait_event(done)
        return torch.stack([r[0] for r in results]), torch.stack([r[1] for r in results])
    if method == "qr" and basis is not None:
        # Subspace iteration must start with the largest estimated eigenvalues.
        # The first refresh still uses eigh: an identity seed can miss rotated
        # invariant subspaces and gives a particularly poor cold-start factor.
        order = root.argsort(dim=-1, descending=True)
        basis = basis.gather(-1, order.unsqueeze(-2).expand_as(basis))
        for _ in range(qr_iterations):
            basis, _ = torch.linalg.qr(matrix @ basis)
        eigenvalues = (basis * (matrix @ basis)).sum(dim=-2)
    else:
        eigenvalues, basis = torch.linalg.eigh(matrix)
    return eigenvalues, basis


def _factor(
    covariance: torch.Tensor,
    epsilon: float,
    exponent: float,
    beta,
    step,
    *,
    basis=None,
    root=None,
    method="eigh",
    qr_iterations=1,
    factor_workers=4,
):
    size = covariance.shape[-1]
    corrected = covariance / (1 - beta**step)
    matrix = (corrected + corrected.mT) * 0.5
    # Unlike the pseudocode, upstream divides by trace without adding damping.
    # Guard a zero trace so zero-gradient initialization is well defined.
    trace = (
        matrix.trace()
        if matrix.ndim == 2
        else torch.stack([m.trace() for m in matrix])[:, None, None]
    )
    matrix = matrix * (size / torch.where(trace > 0, trace, torch.ones_like(trace)))
    matrix = matrix + epsilon * torch.eye(size, dtype=matrix.dtype, device=matrix.device)
    eigenvalues, basis = _decompose(matrix, basis, root, method, qr_iterations, factor_workers)
    # Match upstream clean_eigenvalues: shift the whole spectrum, not clamp it.
    eigenvalues = eigenvalues + ((-eigenvalues.amin(dim=-1, keepdim=True)).clamp_min(0) + epsilon)
    return basis, eigenvalues.abs().pow(exponent)


def mousse_direction(
    grad: torch.Tensor,
    state: dict,
    *,
    mu: float,
    nesterov: bool,
    preconditioner_beta: float,
    precondition_frequency: int,
    preconditioner_epsilon: float,
    curvature_exponent: float,
    graft: bool,
    ns_steps: int,
    epsilon: float,
    ns_method: str,
    precondition_side: str = "both",
    factor_method: str = "eigh",
    qr_iterations: int = 1,
    factor_workers: int = 4,
    preconditioner_precision: str = "float32",
) -> torch.Tensor:
    """Update state and compute the authors' grafted Mousse direction.

    Factors are refreshed on updates 1, 1+T, 1+2T, ... . Counters are per
    parameter, so missing gradients and newly added groups initialize safely.
    Momentum remains in parameter coordinates across all refreshes.
    """
    momentum = state["momentum_buffer"]
    momentum.mul_(mu).add_(grad.to(momentum.dtype))
    source = grad.to(momentum.dtype).add(momentum, alpha=mu) if nesterov else momentum
    state["_mousse_step"] += 1
    step = state["_mousse_step"]
    axes = _axes(precondition_side)
    pc_dtype = state[f"{axes[0]}_covariance"].dtype
    # A CPU scalar works with CUDA tensor operations without synchronizing the
    # device to extract add_'s scalar alpha, matching the upstream scalar type.
    beta = torch.as_tensor(preconditioner_beta, dtype=pc_dtype)
    g = grad.to(pc_dtype)
    low_grad = g.to(torch.bfloat16) if preconditioner_precision == "bfloat16" else None
    for axis in axes:
        covariance = state[f"{axis}_covariance"]
        if preconditioner_precision == "bfloat16":
            low = low_grad
            first, second = (low, low.mT) if axis == "left" else (low.mT, low)
            mm = torch.bmm if low.ndim == 3 else torch.mm
            product = mm(first, second, out_dtype=torch.float32)
        else:
            product = g @ g.mT if axis == "left" else g.mT @ g
        if preconditioner_precision == "bfloat16":
            covariance.lerp_(product, float(1 - beta))
        else:
            covariance.mul_(beta).add_(product, alpha=1 - beta)
        if (
            state[f"{axis}_basis"] is None
            or (step - 1) % precondition_frequency == 0
            or state.get("_factor_exponent") != curvature_exponent
        ):
            basis, root = _factor(
                covariance,
                preconditioner_epsilon,
                curvature_exponent,
                beta,
                step,
                basis=state[f"{axis}_basis"],
                root=state[f"{axis}_root"],
                method=factor_method,
                qr_iterations=qr_iterations,
                factor_workers=factor_workers,
            )
            state[f"{axis}_basis"] = basis
            state[f"{axis}_root"] = root
            state[f"{axis}_scale"] = root.reciprocal()
            state.pop(f"{axis}_basis_low", None)
        if preconditioner_precision == "bfloat16" and f"{axis}_basis_low" not in state:
            state[f"{axis}_basis_low"] = state[f"{axis}_basis"].to(torch.bfloat16)
    state["_factor_exponent"] = curvature_exponent

    def spectral(x):
        if ns_method == "reference":
            return mousse_newton_schulz(x, steps=ns_steps, eps=epsilon)
        return orthogonalize(x, steps=ns_steps, eps=epsilon, method=ns_method)

    # Avoid unnecessary rotations for the no-curvature ablation. With the Gram
    # or standard backend this follows the exact existing Muon execution path.
    if curvature_exponent == 0:
        return spectral(source)

    # Match upstream's BF16 communication/update precision for ordinary FP32
    # factors, while allowing FP64 factor math for numerical diagnostics.
    projected = (
        source.to(torch.bfloat16).to(pc_dtype) if pc_dtype == torch.float32 else source.to(pc_dtype)
    )

    def multiply(first, second):
        if preconditioner_precision == "bfloat16":
            mm = torch.bmm if first.ndim == 3 else torch.mm
            return mm(
                first.to(torch.bfloat16),
                second.to(torch.bfloat16),
                out_dtype=torch.float32,
            )
        return first @ second

    basis_suffix = "basis_low" if preconditioner_precision == "bfloat16" else "basis"
    if "left" in axes:
        projected = multiply(state[f"left_{basis_suffix}"].mT, projected)
    if "right" in axes:
        projected = multiply(projected, state[f"right_{basis_suffix}"])
    for axis in axes:
        root = state[f"{axis}_root"]
        projected = projected / (root.unsqueeze(-1) if axis == "left" else root.unsqueeze(-2))
    direction = spectral(projected)
    # Upstream measures the post-NS norm in the kernel's output dtype.
    target_norm = (
        (direction.norm() if direction.ndim == 2 else direction.norm(dim=(-2, -1), keepdim=True))
        if graft
        else None
    )
    direction = direction.to(pc_dtype)
    for axis in axes:
        root = state[f"{axis}_root"]
        direction = direction / (root.unsqueeze(-1) if axis == "left" else root.unsqueeze(-2))
    if "left" in axes:
        direction = multiply(state[f"left_{basis_suffix}"], direction)
    if "right" in axes:
        direction = multiply(direction, state[f"right_{basis_suffix}"].mT)
    if graft:
        norm = (
            direction.norm() if direction.ndim == 2 else direction.norm(dim=(-2, -1), keepdim=True)
        )
        safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
        direction = direction * (target_norm / safe_norm)
    return direction.to(torch.bfloat16) if pc_dtype == torch.float32 else direction


def _stack_state(values: list[torch.Tensor]) -> torch.Tensor:
    """Reuse a shared batch allocation when these states are adjacent views."""
    first = values[0]
    stride = first.numel()
    if all(
        value.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
        and value.stride() == first.stride()
        and value.storage_offset() == first.storage_offset() + index * stride
        for index, value in enumerate(values)
    ):
        return first.as_strided((len(values), *first.shape), (stride, *first.stride()))
    return torch.stack(values)


def mousse_directions(grads: list[torch.Tensor], states: list[dict], **options):
    """Batch equal-shaped directions with matching counters and refresh status.

    State tensors share batch allocations after the first grouped update. Reuse
    those views instead of copying the large covariances on every step. If a
    gradient is missing or a group changes, rebuild only the affected batches.
    Checkpoints retain ordinary per-parameter state and no separate cache.
    """
    if len(grads) == 1:
        return [mousse_direction(grads[0], states[0], **options)]
    axes = _axes(options["precondition_side"])
    batch = {key: states[0][key] for key in ("_mousse_step",)}
    if "_factor_exponent" in states[0]:
        batch["_factor_exponent"] = states[0]["_factor_exponent"]
    batch["momentum_buffer"] = _stack_state([s["momentum_buffer"] for s in states])
    refreshed = {}
    for axis in axes:
        for suffix in ("covariance", "basis", "root"):
            key = f"{axis}_{suffix}"
            values = [s[key] for s in states]
            batch[key] = None if values[0] is None else _stack_state(values)
        if all(f"{axis}_basis_low" in s for s in states):
            batch[f"{axis}_basis_low"] = _stack_state([s[f"{axis}_basis_low"] for s in states])
        refreshed[axis] = batch[f"{axis}_basis"]
    directions = mousse_direction(torch.stack(grads), batch, **options)
    for index, state in enumerate(states):
        state["momentum_buffer"] = batch["momentum_buffer"][index]
        state["_mousse_step"] = batch["_mousse_step"]
        state["_factor_exponent"] = batch["_factor_exponent"]
        for axis in axes:
            state[f"{axis}_covariance"] = batch[f"{axis}_covariance"][index]
            if f"{axis}_basis_low" in batch:
                state[f"{axis}_basis_low"] = batch[f"{axis}_basis_low"][index]
            else:
                state.pop(f"{axis}_basis_low", None)
            # Keeping non-refresh basis objects also preserves lifecycle checks.
            if batch[f"{axis}_basis"] is not refreshed[axis]:
                for suffix in ("basis", "root", "scale"):
                    state[f"{axis}_{suffix}"] = batch[f"{axis}_{suffix}"][index]
    return list(directions.unbind())
