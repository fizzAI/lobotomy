"""KL-SOAP with optional Hyperball and spike-based step skipping."""

from __future__ import annotations

import math

import torch

from ..algorithms.adam import StepFactor
from ..algorithms.kl_soap import (
    init_kl_soap_state,
    kl_soap_direction,
    kl_soap_gradient_projections,
    kl_soap_is_initialized,
    kl_soap_matrix_directions,
    update_kl_soap_matrix_states,
    update_kl_soap_preconditioner,
)
from ..algorithms.weight_decay import (
    apply_decay,
    apply_decay_foreach,
    hyperball_update,
    hyperball_update_foreach,
    normalize_weight_decay_groups,
)
from ..algorithms.weight_decay import hyperball_radius as capture_hyperball_radius
from ..runtime.batching import batch_by, tensor_update_key
from ..runtime.distributed import is_dtensor
from ..runtime.step import with_closure
from .soap import SOAP, SkipStepSOAP, _validate_soap_group


def _validate_kl_soap_group(group):
    _validate_soap_group(group)
    if not math.isfinite(group["init_factor"]) or group["init_factor"] <= 0:
        raise ValueError("init_factor must be finite and > 0.")
    clamp = group["max_clamp_value"]
    if clamp is not None and (not isinstance(clamp, int) or clamp < 1):
        raise ValueError("max_clamp_value must be a positive integer or None.")
    if not isinstance(group["correct_bias"], bool):
        raise TypeError("correct_bias must be a boolean.")
    # Older checkpoints lack these execution options.
    group.setdefault("batch_size", None)
    group.setdefault("factor_workers", 4)
    group.setdefault("cache_momentum", True)
    size = group["batch_size"]
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 1):
        raise ValueError("batch_size must be None or a positive integer.")
    workers = group["factor_workers"]
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("factor_workers must be a positive integer.")
    if not isinstance(group["cache_momentum"], bool):
        raise TypeError("cache_momentum must be a boolean.")


def _validate_kl_soap_parameters(params):
    for p in params:
        if is_dtensor(p):
            raise NotImplementedError(
                "KL-SOAP requires full local tensors; DTensors are unsupported."
            )
        if p.ndim > 2:
            raise ValueError("KL-SOAP supports scalars, vectors, and matrices only.")
        if p.numel() == 0:
            raise ValueError("KL-SOAP requires nonempty parameters.")
        if not p.is_floating_point():
            raise TypeError("KL-SOAP parameters must have floating-point dtypes.")


def kl_soap_step(
    p,
    grad,
    state,
    *,
    lr,
    betas,
    shampoo_beta,
    eps,
    weight_decay,
    precondition_frequency,
    init_factor=0.1,
    max_clamp_value=4000,
    correct_bias=False,
    weight_decay_mode="adamw",
    step_factor: StepFactor = 1.0,
    hyperball_radius=None,
):
    """Apply native KL-SOAP to initialized state; return whether it updated.

    The first accepted gradient only initializes the basis. Zero step factors
    leave parameters and state untouched. Hyperball uses this same direction
    and keeps its initial radius in ``state``.
    """
    if isinstance(step_factor, torch.Tensor):
        if step_factor.numel() != 1:
            raise ValueError("KL-SOAP step_factor tensor must be scalar.")
        if step_factor.detach().item() == 0:
            return False
    elif step_factor == 0:
        return False
    # Match the library's Hyperball routing: project matrices; other ranks
    # keep their native optimizer direction with decay disabled.
    if weight_decay_mode == "hyperball" and p.ndim < 2:
        weight_decay_mode = "none"
    if weight_decay_mode == "hyperball" and hyperball_radius is None:
        hyperball_radius = capture_hyperball_radius(p, state, "hyperball")
    current_step = int(state.get("_kl_soap_step", 0))
    beta = betas[1] if shampoo_beta is None or shampoo_beta < 0 else shampoo_beta
    options = {
        "beta": beta,
        "precondition_frequency": precondition_frequency,
        "init_factor": init_factor,
        "max_clamp_value": max_clamp_value,
        "step_factor": step_factor,
    }
    if not kl_soap_is_initialized(state):
        update_kl_soap_preconditioner(grad, state, step=current_step, **options)
        return False
    step = current_step + 1
    projections = kl_soap_gradient_projections(grad, state)
    direction = kl_soap_direction(
        grad,
        state,
        betas=betas,
        step=step,
        eps=eps,
        correct_bias=correct_bias,
        step_factor=step_factor,
        projected_grad=projections[0],
    )
    if weight_decay_mode == "hyperball":
        hyperball_update(p, direction, lr=lr, radius=hyperball_radius, step_factor=step_factor)
    else:
        apply_decay(
            p,
            mode=weight_decay_mode,
            lr=lr,
            weight_decay=weight_decay,
            step_factor=step_factor,
        )
        if isinstance(step_factor, torch.Tensor):
            p.add_(direction * (-lr * step_factor))
        else:
            p.add_(direction, alpha=-lr * step_factor)
    state["_kl_soap_step"] = step
    update_kl_soap_preconditioner(grad, state, step=step, projections=projections, **options)
    return True


def _run_kl_soap_optimizer_step(optimizer, *, step_factor=1.0):
    caches = getattr(optimizer, "_kl_soap_momentum_caches", None)
    if caches is None:
        caches = optimizer._kl_soap_momentum_caches = {}
    normalize_weight_decay_groups(optimizer.param_groups)
    for group in optimizer.param_groups:
        _validate_kl_soap_group(group)
        options = {
            key: group[key]
            for key in (
                "lr",
                "betas",
                "shampoo_beta",
                "eps",
                "weight_decay",
                "precondition_frequency",
                "init_factor",
                "max_clamp_value",
                "correct_bias",
                "weight_decay_mode",
            )
        }
        matrices = []
        accepted = isinstance(step_factor, (int, float)) and step_factor == 1
        for p in group["params"]:
            if p.grad is None:
                continue
            if is_dtensor(p):
                raise NotImplementedError(
                    "KL-SOAP requires full local tensors; DTensors are unsupported."
                )
            if p.grad.is_sparse:
                raise RuntimeError("KL-SOAP does not support sparse gradients.")
            state = optimizer.state[p]
            if not state:
                init_kl_soap_state(
                    state,
                    p,
                    dtype=optimizer.dtype,
                    preconditioner_dtype=optimizer.preconditioner_dtype,
                )
            if p.ndim == 2 and accepted and kl_soap_is_initialized(state):
                matrices.append((p, state))
            else:
                kl_soap_step(p, p.grad.detach(), state, step_factor=step_factor, **options)

        def matrix_key(entry):
            p, state = entry
            return (
                tuple(p.shape),
                tensor_update_key(
                    p,
                    p.grad,
                    state["moment1_ema"],
                    state["moment2_ema"],
                    state["soap_left_covariance"],
                    state["soap_right_covariance"],
                    state["soap_left_orthogonal"],
                    state["soap_right_orthogonal"],
                ),
                state["_kl_soap_step"],
                _valid_momentum_cache(p, state, caches) is not None,
            )

        for entries in batch_by(matrices, key=matrix_key):
            size = group["batch_size"] or (8 if entries[0][0].is_cuda else 1)
            for start in range(0, len(entries), size):
                chunk = entries[start : start + size]
                params, states = map(list, zip(*chunk))
                # A serial, uncached mode is useful for comparison and unusual devices.
                if len(chunk) == 1 and not group["cache_momentum"]:
                    kl_soap_step(params[0], params[0].grad.detach(), states[0], **options)
                    continue
                step = states[0]["_kl_soap_step"] + 1
                with torch.autocast(device_type=params[0].device.type, enabled=False):
                    directions, working = kl_soap_matrix_directions(
                        [p.grad.detach() for p in params],
                        states,
                        betas=group["betas"],
                        step=step,
                        eps=group["eps"],
                        correct_bias=group["correct_bias"],
                        cache_momentum=group["cache_momentum"],
                        momentum_caches=[_valid_momentum_cache(p, s, caches) for p, s in chunk],
                    )
                    updates = list(directions.unbind())
                    if group["weight_decay_mode"] == "hyperball":
                        radii = [capture_hyperball_radius(p, s, "hyperball") for p, s in chunk]
                        hyperball_update_foreach(params, updates, lr=group["lr"], radii=radii)
                    else:
                        decay_options = {
                            "mode": group["weight_decay_mode"],
                            "lr": group["lr"],
                            "weight_decay": group["weight_decay"],
                        }
                        if params[0].dtype in (torch.float16, torch.bfloat16):
                            # foreach_mul_ rounds its scalar to the parameter dtype;
                            # ordinary mul_ retains FP32 scalar precision.
                            for p in params:
                                apply_decay(p, **decay_options)
                        else:
                            apply_decay_foreach(params, **decay_options)
                        # Keep wider directions: casting before add_ would change
                        # BF16/FP16 parameter-update rounding.
                        torch._foreach_add_(params, updates, alpha=-group["lr"])
                    shampoo_beta = group["shampoo_beta"]
                    beta = (
                        group["betas"][1]
                        if shampoo_beta is None or shampoo_beta < 0
                        else shampoo_beta
                    )
                    update_kl_soap_matrix_states(
                        states,
                        working,
                        beta=beta,
                        step=step,
                        precondition_frequency=group["precondition_frequency"],
                        max_clamp_value=group["max_clamp_value"],
                        factor_workers=group["factor_workers"],
                    )
                    batch = working[1]
                    if batch.get("_kl_soap_projected_momentum_step") == step:
                        for index, (p, state) in enumerate(chunk):
                            caches[p] = (
                                _momentum_cache_signature(state),
                                batch["kl_soap_projected_momentum"][index],
                            )
                    else:
                        for p in params:
                            caches.pop(p, None)


def _momentum_cache_signature(state):
    # Detect checkpoint loads, regrouped state allocations, in-place changes,
    # and functional updates performed outside the optimizer's fast path.
    return (state["_kl_soap_step"],) + tuple(
        (tensor.data_ptr(), tensor._version, tensor.dtype, tuple(tensor.stride()))
        for tensor in (
            state["moment1_ema"],
            state["soap_left_orthogonal"],
            state["soap_right_orthogonal"],
        )
    )


def _valid_momentum_cache(parameter, state, caches):
    cached = caches.get(parameter)
    if cached is not None and cached[0] == _momentum_cache_signature(state):
        return cached[1]
    return None


def _configure_kl_soap(
    optimizer,
    init_factor,
    max_clamp_value,
    correct_bias,
    batch_size,
    factor_workers,
    cache_momentum,
):
    extra = {
        "init_factor": init_factor,
        "max_clamp_value": max_clamp_value,
        "correct_bias": correct_bias,
        "batch_size": batch_size,
        "factor_workers": factor_workers,
        "cache_momentum": cache_momentum,
    }
    optimizer.defaults.update(extra)
    for group in optimizer.param_groups:
        for key, value in extra.items():
            group.setdefault(key, value)
        _validate_kl_soap_group(group)


class KLSOAP(SOAP):
    """Adam in KL-Shampoo's eigenbasis (arXiv:2509.03378v10).

    Full local floating-point matrices, vectors, and scalars are supported.
    Vectors learn a full covariance; scalars reduce to scalar Adam without
    basis decompositions. The first gradient initializes state without
    changing weights. Coupled factors
    and eigenvalues update each accepted step; bases refresh via QR every
    ``precondition_frequency`` updates. ``init_factor`` initializes eigenvalues;
    ``max_clamp_value=None`` disables the reference inverse-square-root clamp.
    ``correct_bias=False`` follows the authors' KL-SOAP reference.
    ``weight_decay_mode='hyperball'`` projects matrices at a fixed initial norm;
    vectors and scalars retain their native update with decay disabled.

    Compatible CUDA matrices use batches of eight by default (CPU/MPS use
    one). ``batch_size`` sets a bounded batch size; ``factor_workers`` controls
    independent CUDA QR solvers, with one selecting batched serial execution.
    ``cache_momentum`` retains a derived FP32/FP64 projected-momentum cache
    between basis refreshes. Original-coordinate momentum and ordinary
    per-parameter checkpoint state are preserved. Floating-point reduction
    order may differ from single-matrix execution.
    """

    _validate_parameters = staticmethod(_validate_kl_soap_parameters)

    def __init__(
        self,
        params,
        lr=1e-4,
        betas=(0.9, 0.98),
        shampoo_beta=-1.0,
        eps=1e-8,
        weight_decay=1e-2,
        precondition_frequency=10,
        dtype=None,
        preconditioner_dtype=None,
        weight_decay_mode="adamw",
        *,
        init_factor=0.1,
        max_clamp_value=4000,
        correct_bias=False,
        batch_size=None,
        factor_workers=4,
        cache_momentum=True,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            dtype=dtype,
            preconditioner_dtype=preconditioner_dtype,
            weight_decay_mode=weight_decay_mode,
        )
        _configure_kl_soap(
            self,
            init_factor,
            max_clamp_value,
            correct_bias,
            batch_size,
            factor_workers,
            cache_momentum,
        )

    @with_closure
    @torch.no_grad()
    def step(self):
        _run_kl_soap_optimizer_step(self)


class SkipStepKLSOAP(SkipStepSOAP):
    """KL-SOAP with loss/gradient-norm spike skipping and Hyperball support."""

    _validate_parameters = staticmethod(_validate_kl_soap_parameters)

    def __init__(
        self,
        params,
        lr=1e-4,
        betas=(0.9, 0.98),
        shampoo_beta=-1.0,
        eps=1e-8,
        weight_decay=1e-2,
        precondition_frequency=10,
        rolling_interval_length=128,
        sigma_factor=6,
        dtype=None,
        preconditioner_dtype=None,
        weight_decay_mode="adamw",
        *,
        init_factor=0.1,
        max_clamp_value=4000,
        correct_bias=False,
        batch_size=None,
        factor_workers=4,
        cache_momentum=True,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
            dtype=dtype,
            preconditioner_dtype=preconditioner_dtype,
            weight_decay_mode=weight_decay_mode,
        )
        _configure_kl_soap(
            self,
            init_factor,
            max_clamp_value,
            correct_bias,
            batch_size,
            factor_workers,
            cache_momentum,
        )

    @with_closure
    @torch.no_grad()
    def step(self):
        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        if self._skip_decision:
            return
        # The spike decision already tells us this is an accepted step. Use
        # the float fast path to avoid a device synchronization per parameter.
        _run_kl_soap_optimizer_step(self, step_factor=1.0)


__all__ = ["KLSOAP", "SkipStepKLSOAP", "kl_soap_step"]
