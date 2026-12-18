"""Shared weight decay mutaters.."""

# FIXME: weight decayers need some way to figure out whether the tensor they're optimizing is part of
# a normalized layer or not (for example, "proper" AdamC only applies its squared WD to normalized layers)

from __future__ import annotations

from typing import Literal, Union, cast

import torch

WeightDecayMode = Literal["none", "adamw", "adamc", "hyperball"]
StepFactor = Union[float, torch.Tensor]
_WEIGHT_DECAY_MODES = ("none", "adamw", "adamc", "hyperball")


def normalize_weight_decay_mode(mode: str) -> WeightDecayMode:
    """Validate and normalize a weight-decay mode to a checkpoint-safe string."""
    if mode not in _WEIGHT_DECAY_MODES:
        choices = ", ".join(repr(item) for item in _WEIGHT_DECAY_MODES)
        raise ValueError(f"Unknown weight_decay_mode: {mode!r}. Choose from {choices}.")
    return cast("WeightDecayMode", mode)


def normalize_weight_decay_groups(param_groups) -> None:
    """Normalize per-group decay modes after torch has applied optimizer defaults."""
    for group in param_groups:
        group["weight_decay_mode"] = normalize_weight_decay_mode(
            group.get("weight_decay_mode", "adamw")
        )


def decoupled_decay(
    p: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    step_factor: StepFactor = 1.0,
) -> None:
    """
    Apply AdamW-style decoupled decay: ``p *= 1 - lr * weight_decay``.

    Mutates input tensor ``p``.
    """
    p.mul_(1 - step_factor * (lr * weight_decay))


def adamc_decay(
    p: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    step_factor: StepFactor = 1.0,
    max_lr: float = 1.0,  # FIXME: this should eventually become required
):
    """
    Apply AdamC-style decoupled weight decay: ``p *= 1 - (lr² * weight_decay)``.
    Ref: https://arxiv.org/abs/2506.02285v2

    Mutates input tensor ``p``.
    """
    p.mul_(1 - step_factor * (((lr * lr) / max_lr) * weight_decay))


def separate_iterate_adamc_decay(
    query: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    weight_decay: float,
) -> None:
    """
    Apply AdamC decay to ``target`` using ``query`` and step size ``alpha``.

    Schedule-free optimizers pass their distinct query and base iterates. For a
    conventional optimizer those iterates coincide; :func:`apply_decay` handles
    that case without requiring additional optimizer state.
    """
    target.add_(query, alpha=-(alpha * alpha * weight_decay))


def separate_iterate_adamc_decay_foreach(
    queries: list[torch.Tensor],
    targets: list[torch.Tensor],
    alpha: float,
    weight_decay: float,
) -> None:
    """
    Multi-tensor :func:`separate_iterate_adamc_decay`.

    Mutates each tensor in ``targets``.
    """
    if not targets:
        return
    torch._foreach_add_(targets, queries, alpha=-(alpha * alpha * weight_decay))


def separate_iterate_decay(
    query: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    weight_decay: float,
    mode: str,
) -> None:
    """Decay a Schedule-Free base iterate using its query point."""
    normalize_weight_decay_mode(mode)
    if mode == "adamc":
        separate_iterate_adamc_decay(query, target, alpha, weight_decay)
    elif mode == "adamw":
        target.add_(query, alpha=-(alpha * weight_decay))


def separate_iterate_decay_foreach(
    queries: list[torch.Tensor],
    targets: list[torch.Tensor],
    alpha: float,
    weight_decay: float,
    mode: str,
) -> None:
    """Multi-tensor decay with a selectable Schedule-Free decay rule."""
    normalize_weight_decay_mode(mode)
    if mode == "adamc":
        separate_iterate_adamc_decay_foreach(queries, targets, alpha, weight_decay)
    elif mode == "adamw" and targets:
        torch._foreach_add_(targets, queries, alpha=-(alpha * weight_decay))


def apply_decay(
    p: torch.Tensor,
    *,
    mode: WeightDecayMode,
    lr: float,
    weight_decay: float,
    step_factor: StepFactor = 1.0,
    max_lr: float = 1.0,
) -> None:
    """
    Apply the selected optimizer weight-decay rule.
    """
    if mode not in _WEIGHT_DECAY_MODES:
        normalize_weight_decay_mode(mode)
    if mode == "hyperball":
        raise ValueError("Hyperball requires an optimizer update and radius; use hyperball_update.")
    if weight_decay == 0.0 or mode == "none":
        return

    match mode:
        case "adamw":
            decoupled_decay(p, lr=lr, weight_decay=weight_decay, step_factor=step_factor)
        case "adamc":
            adamc_decay(p, lr=lr, weight_decay=weight_decay, step_factor=step_factor)

    return


def apply_decay_foreach(
    params: list[torch.Tensor],
    *,
    mode: WeightDecayMode,
    lr: float,
    weight_decay: float,
    max_lr: float = 1.0,
) -> None:
    """
    Multi-tensor :func:`apply_decay` for accepted (``step_factor == 1``) steps.

    Mutates every tensor in ``params``.
    """
    if not params:
        return
    if mode not in _WEIGHT_DECAY_MODES:
        normalize_weight_decay_mode(mode)
    if mode == "hyperball":
        raise ValueError("Hyperball requires an optimizer update and radius; use hyperball_update.")
    if weight_decay == 0.0 or mode == "none":
        return

    if mode == "adamw":
        decay = lr * weight_decay
    else:
        decay = ((lr * lr) / max_lr) * weight_decay
    torch._foreach_mul_(params, 1 - decay)


@torch.no_grad()
def hyperball_update(
    p: torch.Tensor,
    update: torch.Tensor,
    *,
    lr: float,
    radius: StepFactor,
    step_factor: StepFactor = 1.0,
    reference: torch.Tensor | None = None,
) -> None:
    """Equation (1) of arXiv:2606.16899v1, with safe zero-direction handling.

    A zero update or a trial point at the origin leaves the parameter unchanged.
    Norms and trial points use at least float32 precision. ``radius`` is the
    fixed initial Frobenius norm, independent of the weight decay coefficient.
    ``reference`` names the DTensor that owns local-shard ``p``/``update``
    tensors (FSDP), so norms reduce across shards instead of normalizing each
    shard independently.
    """
    from ..runtime.distributed import global_norm

    dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
    weights = p.to(dtype)
    direction = update.to(dtype)
    norm = global_norm(direction, reference=reference)
    safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    trial = weights - lr * step_factor * radius * direction / safe_norm
    trial_norm = global_norm(trial, reference=reference)
    safe_trial_norm = torch.where(trial_norm > 0, trial_norm, torch.ones_like(trial_norm))
    projected = trial * (radius / safe_trial_norm)
    active = (norm > 0) & (trial_norm > 0) & (radius > 0) & (step_factor != 0) & (lr != 0)
    p.copy_(torch.where(active, projected, weights))


@torch.no_grad()
def hyperball_update_foreach(
    params: list[torch.Tensor],
    updates: list[torch.Tensor],
    *,
    lr: float,
    radii: list[StepFactor],
    references: list[torch.Tensor | None] | None = None,
) -> None:
    """Project compatible matrices in batches, preserving each fixed radius.

    This is the accepted-step counterpart of :func:`hyperball_update`.
    Shapes, devices, and dtypes are grouped independently; reductions are
    over matrix dimensions only, never across parameters. Entries backed by
    DTensors (FSDP) run one at a time through :func:`hyperball_update` so
    their norms reduce across shards; plain tensors keep the batched path.
    ``references`` pairs local-shard entries with their owning DTensor.
    """
    from ..runtime.batching import batch_by, stack_state_tensors, tensor_update_key
    from ..runtime.distributed import is_dtensor

    if not (len(params) == len(updates) == len(radii)):
        raise ValueError("Parameters, updates, and radii must have equal lengths")
    if references is None:
        references = [None] * len(params)
    elif len(references) != len(params):
        raise ValueError("References must match parameters in length")
    entries = list(zip(params, updates, radii, references))
    if any(p.ndim != 2 or p.shape != u.shape for p, u, _, _ in entries):
        raise ValueError("Hyperball batches require matching matrix parameters and updates")
    sharded, plain = [], []
    for entry in entries:
        parameter, _, _, reference = entry
        target = (
            sharded
            if is_dtensor(parameter) or (reference is not None and is_dtensor(reference))
            else plain
        )
        target.append(entry)
    for parameter, update, radius, reference in sharded:
        hyperball_update(parameter, update, lr=lr, radius=radius, reference=reference)
    entries = [(parameter, update, radius) for parameter, update, radius, _ in plain]
    for batch in batch_by(
        entries, key=lambda entry: tensor_update_key(*entry[:2]) + (tuple(entry[0].shape),)
    ):
        if len(batch) == 1:
            p, update, radius = batch[0]
            hyperball_update(p, update, lr=lr, radius=radius)
            continue
        dtype = torch.float64 if batch[0][0].dtype == torch.float64 else torch.float32
        weights = stack_state_tensors([p for p, _, _ in batch]).to(dtype)
        direction = stack_state_tensors([u for _, u, _ in batch]).to(dtype)
        radius_values = [r for _, _, r in batch]
        if any(isinstance(r, torch.Tensor) for r in radius_values):
            radius = torch.stack(
                [torch.as_tensor(r, device=weights.device, dtype=dtype) for r in radius_values]
            )
        else:
            radius = torch.tensor(radius_values, device=weights.device, dtype=dtype)
        radius = radius.view(-1, 1, 1)
        norm = torch.linalg.vector_norm(direction, dim=(-2, -1), keepdim=True)
        safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
        trial = weights - lr * radius * direction / safe_norm
        trial_norm = torch.linalg.vector_norm(trial, dim=(-2, -1), keepdim=True)
        safe_trial_norm = torch.where(trial_norm > 0, trial_norm, torch.ones_like(trial_norm))
        projected = trial * (radius / safe_trial_norm)
        active = (norm > 0) & (trial_norm > 0) & (radius > 0) & (lr != 0)
        result = torch.where(active, projected, weights).to(batch[0][0].dtype)
        torch._foreach_copy_([p for p, _, _ in batch], list(result.unbind()))


def hyperball_radius(p: torch.Tensor, state: dict, mode: WeightDecayMode):
    """Capture a matrix's radius lazily, storing it in optimizer state.

    DTensor (FSDP) matrices reduce across shards, so every rank stores the
    full matrix's Frobenius norm as a Python scalar.
    """
    if mode != "hyperball" or p.ndim != 2:
        return None
    from ..runtime.distributed import global_norm

    if "hyperball_radius" not in state:
        dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
        # Python scalars survive Optimizer.load_state_dict without being cast
        # to a low-precision parameter dtype.
        state["hyperball_radius"] = global_norm(p.detach().to(dtype)).item()
    return state["hyperball_radius"]


def with_hyperball(fn):
    """Adapt a conventional functional update to the Hyperball rule.

    Evaluate the base update against a zero target at unit learning rate to
    obtain its direction without subtracting nearby, low-precision weights.
    Functional callers pass ``hyperball_radius`` to preserve radius over steps.
    Foreach callers can pair local shards with their owning DTensors through
    ``hyperball_references`` so normalization reduces across shards.
    Non-matrix parameters use the base optimizer without decay.
    """
    import functools
    import inspect

    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        radius = kwargs.pop("hyperball_radius", None)
        references = kwargs.pop("hyperball_references", None)
        if kwargs.get("weight_decay_mode", "adamw") != "hyperball":
            return fn(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        if values.get("weight_decay_mode") != "hyperball":
            return fn(*bound.args, **bound.kwargs)
        values["weight_decay_mode"] = "none"
        if "params" in values:
            params = values["params"]
            radii = radius if radius is not None else [None] * len(params)
            if references is None:
                references = [None] * len(params)
            elif len(references) != len(params):
                raise ValueError("References must match parameters in length")
            targets = [
                torch.zeros_like(
                    p, dtype=torch.float64 if p.dtype == torch.float64 else torch.float32
                )
                for p in params
            ]
            lr = values["lr"]
            values["params"] = targets
            values["lr"] = 1.0
            result = fn(*bound.args, **bound.kwargs)
            matrices, directions, matrix_radii, matrix_references = [], [], [], []
            for p, target, r, reference in zip(params, targets, radii, references):
                if p.ndim != 2:
                    p.add_(target, alpha=lr)
                    continue
                if r is None:
                    from ..runtime.distributed import global_norm

                    r = global_norm(p.to(target.dtype), reference=reference)
                matrices.append(p)
                directions.append(-target)
                matrix_radii.append(r)
                matrix_references.append(reference)
            hyperball_update_foreach(
                matrices,
                directions,
                lr=lr,
                radii=matrix_radii,
                references=matrix_references,
            )
            return result
        p = values["p"]
        if p.ndim != 2:
            return fn(*bound.args, **bound.kwargs)
        if radius is None:
            radius = hyperball_radius(p, values.get("state", {}), "hyperball")
        target = torch.zeros_like(
            p, dtype=torch.float64 if p.dtype == torch.float64 else torch.float32
        )
        values["p"] = target
        lr = values["lr"]
        values["lr"] = 1.0
        if "lr_adjust_ratio" in values:
            values["lr_adjust_ratio"] = 1.0
        result = fn(*bound.args, **bound.kwargs)
        hyperball_update(
            p, -target, lr=lr, radius=radius, step_factor=values.get("step_factor", 1.0)
        )
        return result

    return wrapper
