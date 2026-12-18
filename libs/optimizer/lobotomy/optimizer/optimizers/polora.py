"""PoLoRA: preconditioned orthogonalized updates for paired LoRA factors."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch.optim import Optimizer

from ..algorithms.polora import (
    _EIGH_RANK_LIMIT,
    _GRAM_NORM_RANK_LIMIT,
    damped_inverse_sqrt,
    inverse_sqrt,
    matrix_sign,
    spectral_norm_from_gram,
)
from ..runtime.distributed import is_dtensor
from ..runtime.step import with_closure

# Larger batches amortize the small-matrix eigensolves and kernel launches in
# full-linear LoRA training.  The element cap bounds fp32 stack workspace even
# when models expose unusually wide projections.
_MAX_BATCH_PAIRS = 128
_MAX_BATCH_ELEMENTS = 32_000_000


def _validate_pair(a: torch.Tensor, b: torch.Tensor) -> None:
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("Each PoLoRA pair must contain two tensors (A, B).")
    if (
        a is b
        or a.ndim != 2
        or b.ndim != 2
        or min(a.shape) == 0
        or min(b.shape) == 0
        or a.shape[0] != b.shape[1]
    ):
        raise ValueError("PoLoRA expects A=(rank, in) and B=(out, rank).")
    if not a.is_floating_point() or not b.is_floating_point():
        raise TypeError("PoLoRA factors must have real floating-point dtypes.")
    if is_dtensor(a) or is_dtensor(b):
        raise NotImplementedError("PoLoRA requires full local LoRA factors, not DTensors.")
    if a.device != b.device:
        raise ValueError("The A and B factors of a pair must share a device.")
    if not a.requires_grad or not b.requires_grad:
        raise ValueError("Both factors of a PoLoRA pair must require gradients.")


def _validate_group(group: dict) -> None:
    if group["lr"] < 0:
        raise ValueError("lr must be nonnegative.")
    scale = float(group["scale"])
    if not math.isfinite(scale) or scale == 0:
        raise ValueError("scale must be finite and nonzero.")
    if len(group["betas"]) != 2 or not all(0 <= beta < 1 for beta in group["betas"]):
        raise ValueError("betas must contain two values in [0, 1).")
    if group["eps"] <= 0 or group["delta"] <= 0:
        raise ValueError("eps and delta must be positive.")
    if not 1 <= group["ns_steps"] <= 8:
        raise ValueError("ns_steps must be between 1 and 8.")
    if group["power_steps"] < 1:
        raise ValueError("power_steps must be positive.")


def _initialize_pair_state(
    state_a: dict,
    state_b: dict,
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float,
) -> None:
    """Initialize the fp32 state used by either scalar or batched updates."""
    if not state_a:
        state_a["momentum"] = torch.zeros_like(a, dtype=torch.float32)
        state_a["q"] = torch.full((a.shape[1],), eps, device=a.device, dtype=torch.float32)
    if not state_b:
        state_b["momentum"] = torch.zeros_like(b, dtype=torch.float32)
        state_b["p"] = torch.full((b.shape[0],), eps, device=b.device, dtype=torch.float32)


def _batch_power_norm(matrix: torch.Tensor, iterations: int) -> torch.Tensor:
    """Compute batched spectral norms with the legacy power fallback."""
    if matrix.shape[-2] > matrix.shape[-1]:
        matrix = matrix.transpose(-2, -1)
    row_norms = torch.linalg.vector_norm(matrix, dim=-1)
    lower_bound = row_norms.amax(dim=-1)
    vector = matrix.sum(dim=-1)
    vector_norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    vector = torch.where(
        vector_norm == 0,
        row_norms,
        vector,
    )
    vector_norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    vector = vector / vector_norm.clamp_min(1e-30)
    for _ in range(iterations):
        next_vector = matrix @ (matrix.transpose(-2, -1) @ vector.unsqueeze(-1))
        next_vector = next_vector.squeeze(-1)
        vector = next_vector / torch.linalg.vector_norm(
            next_vector, dim=-1, keepdim=True
        ).clamp_min(1e-30)
    return torch.maximum(
        torch.linalg.vector_norm(matrix.transpose(-2, -1) @ vector.unsqueeze(-1), dim=-2).squeeze(
            -1
        ),
        lower_bound,
    )


def _batch_spectral_norm(
    matrix: torch.Tensor,
    *,
    iterations: int,
) -> torch.Tensor:
    """Compute exact spectral norms for a batch of small-rank matrices."""
    rank = min(matrix.shape[-2:])
    if rank > _GRAM_NORM_RANK_LIMIT:
        return _batch_power_norm(matrix, iterations)
    if matrix.shape[-2] > matrix.shape[-1]:
        matrix = matrix.transpose(-2, -1)
    gram = matrix @ matrix.transpose(-2, -1)
    gram = (gram + gram.transpose(-2, -1)) * 0.5
    return torch.linalg.eigvalsh(gram)[..., -1].clamp_min(0).sqrt()


def _batch_symmetric_norm(
    matrix: torch.Tensor,
    *,
    iterations: int,
) -> torch.Tensor:
    """Compute spectral norms for a batch of symmetric PSD matrices."""
    if matrix.shape[-1] > _GRAM_NORM_RANK_LIMIT:
        return _batch_power_norm(matrix, iterations)
    matrix = (matrix + matrix.transpose(-2, -1)) * 0.5
    return torch.linalg.eigvalsh(matrix)[..., -1].clamp_min(0)


def _batch_chunk_size(
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> int:
    """Bound batched workspace size without disabling batching for small pairs."""
    pair_elements = pairs[0][0].numel() + pairs[0][1].numel()
    by_elements = max(1, _MAX_BATCH_ELEMENTS // max(1, pair_elements))
    return min(_MAX_BATCH_PAIRS, by_elements)


def _record_batch_norm_state(
    states: list[dict],
    key: str,
    matrix: torch.Tensor,
) -> None:
    """Retain the historical diagnostic vector in each pair's state."""
    if all(key in state for state in states):
        return
    if matrix.shape[-2] > matrix.shape[-1]:
        matrix = matrix.transpose(-2, -1)
    vectors = matrix.sum(dim=-1)
    norms = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    normalized = vectors / norms.clamp_min(1e-30)
    fallback = torch.zeros_like(vectors)
    fallback[..., 0] = 1
    # Keep this branch on-device; a Python boolean check would synchronize
    # CUDA once for each saved per-pair diagnostic vector.
    normalized = torch.where(norms == 0, fallback, normalized)
    for index, state in enumerate(states):
        state.setdefault(key, normalized[index])


def _record_scalar_norm_state(state: dict, key: str, matrix: torch.Tensor) -> None:
    """Retain a scalar pair's historical diagnostic norm vector."""
    if key in state:
        return
    if matrix.shape[0] > matrix.shape[1]:
        matrix = matrix.T
    vector = matrix.sum(dim=1)
    norm = torch.linalg.vector_norm(vector)
    normalized = vector / norm.clamp_min(1e-30)
    fallback = torch.zeros_like(vector)
    fallback[0] = 1
    # Converting ``norm == 0`` to bool would force a device-to-host sync.
    state[key] = torch.where(norm == 0, fallback, normalized)


def _step_scalar(
    optimizer: PoLoRA,
    group: dict,
    a: torch.Tensor,
    b: torch.Tensor,
) -> None:
    """Run the numerically identical one-pair update."""
    beta1, beta2 = group["betas"]
    eps, delta = group["eps"], group["delta"]
    ns_steps, power_steps = group["ns_steps"], group["power_steps"]
    scale = float(group["scale"])

    ga = a.grad.detach().float().div(scale)
    gb = b.grad.detach().float().div(scale)
    aw, bw = a.detach().float(), b.detach().float()
    sa, sb = optimizer.state[a], optimizer.state[b]
    _initialize_pair_state(sa, sb, a, b, eps)

    # Algorithm 1, line 5: keep the EMA and its look-ahead separate.
    ma = sa["momentum"]
    mb = sb["momentum"]
    ma.mul_(beta1).add_(ga, alpha=1 - beta1)
    mb.mul_(beta1).add_(gb, alpha=1 - beta1)
    look_a = beta1 * ma + (1 - beta1) * ga
    look_b = beta1 * mb + (1 - beta1) * gb

    # Max-normalize and relatively damp the diagonal metrics.  The metric is
    # exactly q / q.max() + delta (and likewise for p); spelling it directly
    # avoids a square/reciprocal pair and a few temporaries on every factor.
    q, p = sa["q"], sb["p"]
    q_metric = q / q.max()
    q_metric.add_(delta)
    p_metric = p / p.max()
    p_metric.add_(delta)
    q_inv_sqrt = q_metric.rsqrt()
    p_inv_sqrt = p_metric.rsqrt()
    cb = bw.T @ (p_metric[:, None] * bw)
    ca = (aw * q_metric[None, :]) @ aw.T

    # Relative damping applies to the small curvature matrices too.  At the
    # default settings the eigensystem can be shared with the inverse square
    # root; custom short power estimates and larger ranks retain the scalar
    # fallback.
    if ns_steps == 8 and power_steps >= 8 and a.shape[0] <= _EIGH_RANK_LIMIT:
        _record_scalar_norm_state(sb, "curvature_vector", cb)
        _record_scalar_norm_state(sa, "curvature_vector", ca)
        cb_inv_sqrt, _ = damped_inverse_sqrt(cb, delta=delta, eps=eps)
        ca_inv_sqrt, _ = damped_inverse_sqrt(ca, delta=delta, eps=eps)
    else:
        lam_b = spectral_norm_from_gram(
            cb,
            sb,
            "curvature_vector",
            iterations=power_steps,
            symmetric=True,
        )
        lam_a = spectral_norm_from_gram(
            ca,
            sa,
            "curvature_vector",
            iterations=power_steps,
            symmetric=True,
        )
        cb.diagonal().add_(torch.clamp(delta * lam_b, min=eps))
        ca.diagonal().add_(torch.clamp(delta * lam_a, min=eps))
        cb_inv_sqrt = inverse_sqrt(cb, steps=ns_steps)
        ca_inv_sqrt = inverse_sqrt(ca, steps=ns_steps)

    whitened_a = (cb_inv_sqrt @ look_a) * q_inv_sqrt[None, :]
    whitened_b = p_inv_sqrt[:, None] * (look_b @ ca_inv_sqrt)
    da = (cb_inv_sqrt @ matrix_sign(whitened_a, steps=ns_steps)) * q_inv_sqrt[None, :]
    db = p_inv_sqrt[:, None] * (matrix_sign(whitened_b, steps=ns_steps) @ ca_inv_sqrt)

    norm_a = spectral_norm_from_gram(aw, sa, "factor_vector", iterations=power_steps)
    norm_b = spectral_norm_from_gram(bw, sb, "factor_vector", iterations=power_steps)
    rho = group["lr"] / (abs(scale) * (norm_a + norm_b)).clamp_min(eps)
    norm_da = spectral_norm_from_gram(da, sa, "direction_vector", iterations=power_steps)
    norm_db = spectral_norm_from_gram(db, sb, "direction_vector", iterations=power_steps)
    update_a = -rho * da / norm_da.clamp_min(eps)
    update_b = -rho * db / norm_db.clamp_min(eps)

    # Use the original gradients and old factors for both EMA updates.
    cb_inv = cb_inv_sqrt @ cb_inv_sqrt
    ca_inv = ca_inv_sqrt @ ca_inv_sqrt
    q.mul_(beta2).add_(
        (ga * (cb_inv @ ga)).sum(dim=0),
        alpha=(1 - beta2) / a.shape[0],
    ).clamp_(min=torch.finfo(torch.float32).tiny)
    p.mul_(beta2).add_(
        (gb * (gb @ ca_inv)).sum(dim=1),
        alpha=(1 - beta2) / a.shape[0],
    ).clamp_(min=torch.finfo(torch.float32).tiny)
    a.add_(update_a.to(dtype=a.dtype))
    b.add_(update_b.to(dtype=b.dtype))


def _step_batch(
    optimizer: PoLoRA,
    group: dict,
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """Run one compatible group of pairs with batched small-rank kernels."""
    beta1, beta2 = group["betas"]
    eps, delta = group["eps"], group["delta"]
    ns_steps = group["ns_steps"]
    scale = float(group["scale"])

    states_a = [optimizer.state[a] for a, _ in pairs]
    states_b = [optimizer.state[b] for _, b in pairs]
    for (a, b), state_a, state_b in zip(pairs, states_a, states_b):
        _initialize_pair_state(state_a, state_b, a, b, eps)

    # Stacking is intentional: it changes repeated rank-sized GEMMs/eigensolves
    # into a small number of batched kernels.  State remains stored per
    # parameter (with CUDA momentum updated in place) so checkpoints retain the
    # normal optimizer layout.
    # Stack in the factor dtype, then cast once per batch. Casting every
    # individual LoRA tensor before stacking launches hundreds of tiny copies
    # for a full-linear model.
    ga = torch.stack([a.grad.detach() for a, _ in pairs]).float()
    gb = torch.stack([b.grad.detach() for _, b in pairs]).float()
    aw = torch.stack([a.detach() for a, _ in pairs]).float()
    bw = torch.stack([b.detach() for _, b in pairs]).float()
    if scale != 1:
        ga.div_(scale)
        gb.div_(scale)
    momentum_a = [state["momentum"] for state in states_a]
    momentum_b = [state["momentum"] for state in states_b]
    q = torch.stack([state["q"] for state in states_a])
    p = torch.stack([state["p"] for state in states_b])

    if ga.is_cuda:
        # Avoid copying large momentum buffers back from the batch on CUDA;
        # foreach kernels update each per-parameter state in place.
        torch._foreach_mul_(momentum_a, beta1)
        torch._foreach_add_(momentum_a, list(ga.unbind(0)), alpha=1 - beta1)
        torch._foreach_mul_(momentum_b, beta1)
        torch._foreach_add_(momentum_b, list(gb.unbind(0)), alpha=1 - beta1)
    ma = torch.stack(momentum_a)
    mb = torch.stack(momentum_b)
    if not ga.is_cuda:
        ma.mul_(beta1).add_(ga, alpha=1 - beta1)
        mb.mul_(beta1).add_(gb, alpha=1 - beta1)
    look_a = beta1 * ma + (1 - beta1) * ga
    look_b = beta1 * mb + (1 - beta1) * gb

    q_metric = q / q.amax(dim=1, keepdim=True)
    q_metric.add_(delta)
    p_metric = p / p.amax(dim=1, keepdim=True)
    p_metric.add_(delta)
    q_inv_sqrt = q_metric.rsqrt()
    p_inv_sqrt = p_metric.rsqrt()
    cb = bw.transpose(1, 2) @ (p_metric.unsqueeze(-1) * bw)
    ca = (aw * q_metric.unsqueeze(1)) @ aw.transpose(1, 2)

    if ns_steps == 8 and pairs[0][0].shape[0] <= _EIGH_RANK_LIMIT:
        _record_batch_norm_state(states_b, "curvature_vector", cb)
        _record_batch_norm_state(states_a, "curvature_vector", ca)
        cb_inv_sqrt, _ = damped_inverse_sqrt(cb, delta=delta, eps=eps)
        ca_inv_sqrt, _ = damped_inverse_sqrt(ca, delta=delta, eps=eps)
    else:
        lam_b = _batch_symmetric_norm(cb, iterations=group["power_steps"])
        lam_a = _batch_symmetric_norm(ca, iterations=group["power_steps"])
        _record_batch_norm_state(states_b, "curvature_vector", cb)
        _record_batch_norm_state(states_a, "curvature_vector", ca)
        cb.diagonal(dim1=1, dim2=2).add_(torch.clamp(delta * lam_b, min=eps).unsqueeze(-1))
        ca.diagonal(dim1=1, dim2=2).add_(torch.clamp(delta * lam_a, min=eps).unsqueeze(-1))
        cb_inv_sqrt = inverse_sqrt(cb, steps=ns_steps)
        ca_inv_sqrt = inverse_sqrt(ca, steps=ns_steps)

    whitened_a = (cb_inv_sqrt @ look_a) * q_inv_sqrt.unsqueeze(1)
    whitened_b = p_inv_sqrt.unsqueeze(2) * (look_b @ ca_inv_sqrt)
    da = (cb_inv_sqrt @ matrix_sign(whitened_a, steps=ns_steps)) * q_inv_sqrt.unsqueeze(1)
    db = p_inv_sqrt.unsqueeze(2) * (matrix_sign(whitened_b, steps=ns_steps) @ ca_inv_sqrt)

    norm_a = _batch_spectral_norm(aw, iterations=group["power_steps"])
    norm_b = _batch_spectral_norm(bw, iterations=group["power_steps"])
    rho = group["lr"] / (abs(scale) * (norm_a + norm_b)).clamp_min(eps)
    norm_da = _batch_spectral_norm(da, iterations=group["power_steps"])
    norm_db = _batch_spectral_norm(db, iterations=group["power_steps"])
    update_a = -rho[:, None, None] * da / norm_da[:, None, None].clamp_min(eps)
    update_b = -rho[:, None, None] * db / norm_db[:, None, None].clamp_min(eps)

    # Use the original gradients and old factors for both EMA updates.
    cb_inv = cb_inv_sqrt @ cb_inv_sqrt
    ca_inv = ca_inv_sqrt @ ca_inv_sqrt
    q.mul_(beta2).add_(
        (ga * (cb_inv @ ga)).sum(dim=1),
        alpha=(1 - beta2) / pairs[0][0].shape[0],
    ).clamp_(min=torch.finfo(torch.float32).tiny)
    p.mul_(beta2).add_(
        (gb * (gb @ ca_inv)).sum(dim=2),
        alpha=(1 - beta2) / pairs[0][0].shape[0],
    ).clamp_(min=torch.finfo(torch.float32).tiny)

    _record_batch_norm_state(states_a, "factor_vector", aw)
    _record_batch_norm_state(states_b, "factor_vector", bw)
    _record_batch_norm_state(states_a, "direction_vector", da)
    _record_batch_norm_state(states_b, "direction_vector", db)
    if ga.is_cuda:
        # Copy the small diagonal states and cast/add the factor updates with
        # foreach kernels instead of launching one operation per factor.
        torch._foreach_copy_([state["q"] for state in states_a], list(q.unbind(0)))
        torch._foreach_copy_([state["p"] for state in states_b], list(p.unbind(0)))
        updates_a = update_a.to(dtype=pairs[0][0].dtype)
        updates_b = update_b.to(dtype=pairs[0][1].dtype)
        torch._foreach_add_([a for a, _ in pairs], list(updates_a.unbind(0)))
        torch._foreach_add_([b for _, b in pairs], list(updates_b.unbind(0)))
    else:
        for index, (a, b) in enumerate(pairs):
            states_a[index]["momentum"].copy_(ma[index])
            states_b[index]["momentum"].copy_(mb[index])
            states_a[index]["q"].copy_(q[index])
            states_b[index]["p"].copy_(p[index])
            a.add_(update_a[index].to(dtype=a.dtype))
            b.add_(update_b[index].to(dtype=b.dtype))


class PoLoRA(Optimizer):
    """Optimize explicitly registered ``(A, B)`` LoRA pairs.

    ``A`` has shape ``(rank, in)`` and ``B`` has shape ``(out, rank)``. Use
    ``PoLoRA([(A, B), ...])`` or parameter groups of the form
    ``{"pairs": [(A, B), ...], "lr": ...}``. Within each PyTorch parameter
    group, factors are stored in adjacent A/B order, so standard optimizer
    checkpoints include their momentum and diagonal curvature state.

    The paper assumes the adapter output is ``B @ A`` (LoRA alpha = rank).
    ``scale`` may be set when the adapter output is ``scale * (B @ A)``;
    gradients are descaled by it and the factor-update budget is adjusted by
    ``abs(scale)``. It defaults to one and can be overridden per group.
    All optimizer arithmetic uses fp32; the resulting updates are cast to
    each factor's dtype. A pair with both gradients absent is skipped, while
    a partially populated pair raises an error. DDP replicas work; sharded
    DTensor factors are unsupported because each step needs both full matrices.
    With the default settings, compatible same-shape pairs in a group are
    processed with batched kernels; heterogeneous groups use the scalar path.
    """

    def __init__(
        self,
        pairs: Iterable,
        lr: float = 2e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-12,
        delta: float = 1e-4,
        ns_steps: int = 8,
        power_steps: int = 8,
        scale: float = 1.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            scale=scale,
            betas=betas,
            eps=eps,
            delta=delta,
            ns_steps=ns_steps,
            power_steps=power_steps,
        )
        _validate_group(defaults)
        self._pair_groups: list[tuple[tuple[torch.Tensor, torch.Tensor], ...]] = []
        self._pair_buckets: list[tuple[tuple[tuple[torch.Tensor, torch.Tensor], ...], ...]] = []
        entries = list(pairs)
        if not entries:
            raise ValueError("PoLoRA requires at least one (A, B) pair.")
        if isinstance(entries[0], dict):
            if not all(isinstance(entry, dict) for entry in entries):
                raise TypeError("Use either pairs or groups containing 'pairs'.")
            groups = entries
        else:
            groups = [{"pairs": entries}]
        super().__init__(groups, defaults)

    def add_param_group(self, param_group: dict) -> None:
        """Register one or more pairs, with optional group hyperparameters."""
        if "pairs" not in param_group or "params" in param_group:
            raise ValueError("PoLoRA parameter groups must use 'pairs', not 'params'.")
        pairs = list(param_group["pairs"])
        if not pairs:
            raise ValueError("A PoLoRA parameter group requires at least one pair.")
        flat = []
        seen = set()
        for pair in pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise TypeError("Each PoLoRA pair must be an (A, B) tuple.")
            a, b = pair
            _validate_pair(a, b)
            if id(a) in seen or id(b) in seen:
                raise ValueError("A factor may belong to only one PoLoRA pair.")
            seen.update((id(a), id(b)))
            flat.extend((a, b))
        group = {key: value for key, value in param_group.items() if key != "pairs"}
        group["params"] = flat
        _validate_group({**self.defaults, **group})
        super().add_param_group(group)
        buckets: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for a, b in pairs:
            key = (tuple(a.shape), tuple(b.shape), a.dtype, b.dtype, a.device, b.device)
            buckets.setdefault(key, []).append((a, b))
        self._pair_groups.append(tuple(pairs))
        self._pair_buckets.append(tuple(tuple(bucket) for bucket in buckets.values()))

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        # Checkpoints written before the scale-aware update have no scale
        # group key. Preserve the current optimizer default for those files.
        for group in self.param_groups:
            group.setdefault("scale", self.defaults["scale"])
        # torch.optim casts floating state to its parameter's dtype on load.
        # Restore from the original checkpoint to avoid losing fp32 bits first.
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups):
            for saved_id, parameter in zip(saved_group["params"], group["params"]):
                saved_state = state_dict["state"].get(saved_id, {})
                for key, value in saved_state.items():
                    if isinstance(value, torch.Tensor) and value.is_floating_point():
                        self.state[parameter][key] = value.to(
                            device=parameter.device, dtype=torch.float32
                        ).clone()

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        # Reject partial pairs before modifying any parameter or optimizer state.
        for pairs in self._pair_groups:
            for a, b in pairs:
                grad_a, grad_b = a.grad, b.grad
                if (grad_a is None) != (grad_b is None):
                    raise ValueError("Both gradients of a PoLoRA pair must be present.")
                if grad_a is not None and (grad_a.is_sparse or grad_b.is_sparse):
                    raise RuntimeError("PoLoRA does not support sparse gradients.")

        for group, buckets in zip(self.param_groups, self._pair_buckets):
            for bucket in buckets:
                active = [(a, b) for a, b in bucket if a.grad is not None]
                if not active:
                    continue

                # Buckets are homogeneous so every stacked operation has one
                # shape, dtype, and device. ``power_steps < 8`` intentionally
                # stays on the scalar path because it requests the legacy power
                # estimate rather than the exact Gram norm.
                if len(active) > 1 and group["power_steps"] >= 8:
                    chunk_size = _batch_chunk_size(active)
                    for start in range(0, len(active), chunk_size):
                        chunk = active[start : start + chunk_size]
                        if len(chunk) > 1:
                            _step_batch(self, group, chunk)
                        else:
                            _step_scalar(self, group, *chunk[0])
                else:
                    for a, b in active:
                        _step_scalar(self, group, a, b)
