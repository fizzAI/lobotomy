"""Fixed-LR Schedule-Free AdamW and its ScheduleFree+ variant."""

from __future__ import annotations

import math

import torch

from ...algorithms.adam import (
    adam_direction,
    apply_adam_update,
    apply_adam_update_foreach,
    init_adam_state,
    update_adam_moments,
    update_adam_moments_foreach,
)
from ...algorithms.hyperball import hyperball_scale, hyperball_step
from ...algorithms.weight_decay import (
    normalize_weight_decay_mode,
    separate_iterate_decay,
    separate_iterate_decay_foreach,
)
from ...runtime.batching import batch_by, tensor_update_key
from ...runtime.distributed import get_local_tensor, global_abs_sum, global_dot
from ...runtime.step import with_closure
from .base import (
    ScheduleFreeOptimizer,
    update_schedule_free_iterates,
    update_schedule_free_iterates_foreach,
)
from .plus_base import ScheduleFreePlusOptimizer


def schedule_free_adamw_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    *,
    alpha: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    step: int,
    c: float,
    sf_beta: float,
    moment1_ema: torch.Tensor,
    moment2_ema: torch.Tensor,
    z: torch.Tensor,
    x: torch.Tensor,
    update_query_point: bool = True,
    weight_decay_mode: str = "adamc",
):
    """Apply Adam and conventional query-based decay to the SF iterates."""
    # Decay z using the query point y (= p).
    separate_iterate_decay(p.to(dtype=z.dtype), z, alpha, weight_decay, weight_decay_mode)

    # Adam moment updates
    update_adam_moments(grad, moment1_ema, moment2_ema, betas)

    # Adam step on z
    apply_adam_update(
        z,
        moment1_ema,
        moment2_ema,
        betas=betas,
        step=step,
        eps=eps,
        step_size=alpha,
    )

    update_schedule_free_iterates(
        p,
        z,
        x,
        averaging_weight=c,
        beta=sf_beta,
        update_query_point=update_query_point,
    )


def schedule_free_adamw_step_foreach(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    *,
    alpha: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    step: int,
    c: float,
    sf_beta: float,
    moment1_ema: list[torch.Tensor],
    moment2_ema: list[torch.Tensor],
    z: list[torch.Tensor],
    x: list[torch.Tensor],
    update_query_point: bool = True,
    weight_decay_mode: str = "adamc",
) -> None:
    """Multi-tensor :func:`schedule_free_adamw_step`.

    Every list must line up entry-by-entry (``params`` holds the query
    points y) and share one device and dtype within the list. ``step`` is
    the shared one-based parameter step of every entry.
    """
    decay_queries = [p.to(dtype=base.dtype) for p, base in zip(params, z)]
    separate_iterate_decay_foreach(decay_queries, z, alpha, weight_decay, weight_decay_mode)
    update_adam_moments_foreach(grads, moment1_ema, moment2_ema, betas)
    apply_adam_update_foreach(
        z,
        moment1_ema,
        moment2_ema,
        betas=betas,
        step=step,
        eps=eps,
        step_size=alpha,
    )
    update_schedule_free_iterates_foreach(
        params,
        z,
        x,
        averaging_weight=c,
        beta=sf_beta,
        update_query_point=update_query_point,
    )


def _schedule_free_batch_key(entry) -> tuple:
    """Batch key: everything one Schedule-Free AdamW update shares per entry."""
    param, cached, state = entry
    group = cached["group"]
    return tensor_update_key(
        param,
        cached["g"],
        cached["z"],
        cached["x"],
        state["moment1_ema"],
        state["moment2_ema"],
    ) + (id(group), state["_p_step"])


class ScheduleFreeAdamW(ScheduleFreeOptimizer):
    """Schedule-Free AdamW with FP32 iterates and moments.

    Model parameters retain their dtype. ``dtype`` accepts only ``None`` or
    ``torch.float32``; optimizer updates always use FP32 state.
    ``weight_decay_mode`` selects ``adamc`` (default), ``adamw``, ``none``, or
    experimental ``hyperball`` per parameter group. Hyperball requires 2D
    matrices and zero weight decay; only the base iterate is projected.
    """

    def __init__(
        self,
        params,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        sf_beta: float = 0.9,
        sf_beta_max: float = 0.95,
        anneal_steps: int = 0,
        warmup_steps: int = 0,
        c_warmup_steps: int = 0,
        r: float = 0.0,
        weight_lr_power: float = 2.0,
        dtype: torch.dtype | None = None,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
        weight_decay_mode: str = "adamc",
    ) -> None:
        if dtype is not None and dtype != torch.float32:
            raise ValueError("Schedule-Free optimizer state must use torch.float32.")
        if lr < 0.0:
            raise ValueError(f"lr must be >= 0, got {lr}.")
        if not all(0.0 <= beta < 1.0 for beta in betas):
            raise ValueError(
                f"betas must be in [0, 1), got {betas}. beta=1.0 causes division by zero in bias correction."
            )
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            weight_decay_mode=weight_decay_mode,
        )
        super().__init__(
            params,
            defaults,
            sf_beta=sf_beta,
            sf_beta_max=sf_beta_max,
            anneal_steps=anneal_steps,
            warmup_steps=warmup_steps,
            c_warmup_steps=c_warmup_steps,
            r=r,
            weight_lr_power=weight_lr_power,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
        )
        self.dtype = torch.float32
        self.peak_lr = lr
        self._gamma_max = float(eps)
        self._validate_decay_groups()

    def _validate_decay_groups(self) -> None:
        """Validate explicit Hyperball selection and conventional decay modes."""
        for group in self.param_groups:
            mode = group.setdefault("weight_decay_mode", "adamc")
            if mode != "hyperball":
                normalize_weight_decay_mode(mode)
                continue
            if group["weight_decay"] != 0:
                raise ValueError(
                    "Hyperball replaces weight decay; set weight_decay=0 in its groups."
                )
            if any(p.ndim != 2 for p in group["params"]):
                raise ValueError(
                    f"Hyperball groups must contain only 2D weight matrices; found {group}"
                )

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        self._validate_decay_groups()
        for group in self.param_groups:
            if group["weight_decay_mode"] != "hyperball":
                continue
            for p in group["params"]:
                state = self.state.get(p, {})
                if "z" in state:
                    radius = state.get("hyperball_radius")
                    if radius is None or not math.isfinite(float(radius)) or float(radius) <= 0:
                        raise ValueError(
                            "Hyperball checkpoint must contain a finite positive radius."
                        )

    def _init_state(self, p: torch.Tensor, group: dict) -> None:
        radius = None
        if group["weight_decay_mode"] == "hyperball":
            local = get_local_tensor(p).detach().float()
            radius = float(global_dot(local, local, reference=p).sqrt())
            if not math.isfinite(radius) or radius <= 0:
                raise ValueError("Hyperball requires a finite, nonzero initial matrix norm.")
        self._init_schedule_free_state(p)
        init_adam_state(
            self.state[p],
            p,
            dtype=torch.float32,
            step_key="_p_step",
        )
        if radius is not None:
            self.state[p]["hyperball_radius"] = radius

    def _prepare_hyperball_update(self, cached: dict) -> dict:
        """Preview moments/direction without advancing state on rejected steps."""
        if "hyperball_update" in cached:
            return cached["hyperball_update"]
        p, group = cached["p"], cached["group"]
        state = self.state[p]
        moment1 = get_local_tensor(state["moment1_ema"]).clone()
        moment2 = get_local_tensor(state["moment2_ema"]).clone()
        update_adam_moments(cached["g"], moment1, moment2, group["betas"])
        direction, _ = adam_direction(
            moment1,
            moment2,
            betas=group["betas"],
            step=state["_p_step"] + 1,
            eps=group["eps"],
        )
        scale = hyperball_scale(direction, state["hyperball_radius"], reference=p)
        prepared = dict(moment1=moment1, moment2=moment2, direction=direction, scale=scale)
        cached["hyperball_update"] = prepared
        return prepared

    def _apply_hyperball_update(self, cached: dict, alpha: float, c: float, beta: float) -> None:
        """Commit Hyperball to z, then perform ordinary SF averaging/blending."""
        p = cached["p"]
        state = self.state[p]
        prepared = self._prepare_hyperball_update(cached)
        get_local_tensor(state["moment1_ema"]).copy_(prepared["moment1"])
        get_local_tensor(state["moment2_ema"]).copy_(prepared["moment2"])
        state["_p_step"] += 1
        hyperball_step(
            cached["z"],
            prepared["direction"],
            alpha=alpha,
            radius=state["hyperball_radius"],
            scale=prepared["scale"],
            reference=p,
        )
        update_schedule_free_iterates(
            get_local_tensor(p),
            cached["z"],
            cached["x"],
            averaging_weight=c,
            beta=beta,
        )
        cached.pop("hyperball_update", None)

    def _apply_schedule_free_updates(
        self,
        local_cache: dict,
        alpha: float,
        c: float,
        beta_tilde_t: float,
    ) -> None:
        """Run one Schedule-Free AdamW update over all active parameters.

        Entries share one Schedule-Free step and average and are updated in
        multi-tensor batches; entries only share a batch when their parameter
        step, group, dtypes, and devices match, so the update is bit-identical
        to running :func:`schedule_free_adamw_step` per parameter.
        """
        entries = []
        for cached in local_cache.values():
            if cached["group"]["weight_decay_mode"] == "hyperball":
                self._apply_hyperball_update(cached, alpha, c, beta_tilde_t)
                continue
            state = self.state[cached["p"]]
            state["_p_step"] = state.get("_p_step", 0) + 1
            entries.append((get_local_tensor(cached["p"]), cached, state))

        for batch in batch_by(entries, key=_schedule_free_batch_key):
            params: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            moment1_ema: list[torch.Tensor] = []
            moment2_ema: list[torch.Tensor] = []
            base: list[torch.Tensor] = []
            average: list[torch.Tensor] = []
            for _param, cached, state in batch:
                params.append(_param)
                grads.append(cached["g"])
                moment1_ema.append(get_local_tensor(state["moment1_ema"]))
                moment2_ema.append(get_local_tensor(state["moment2_ema"]))
                base.append(cached["z"])
                average.append(cached["x"])
            group = batch[0][1]["group"]
            schedule_free_adamw_step_foreach(
                params,
                grads,
                alpha=alpha,
                weight_decay=group["weight_decay"],
                weight_decay_mode=group["weight_decay_mode"],
                betas=group["betas"],
                eps=group["eps"],
                step=batch[0][2]["_p_step"],
                c=c,
                sf_beta=beta_tilde_t,
                moment1_ema=moment1_ema,
                moment2_ema=moment2_ema,
                z=base,
                x=average,
            )

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        self._validate_decay_groups()
        self._validate_shared_lr()
        t = self._step_count + 1

        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        if self._skip_decision:
            return
        local_cache = self._collect_schedule_free_state()
        if not local_cache:
            return
        beta_tilde_t = self._compute_beta_tilde(t)
        alpha, c = self._update_schedule_free_coefficients(t)

        # Per-parameter updates share one Schedule-Free step and average.
        self._apply_schedule_free_updates(local_cache, alpha, c, beta_tilde_t)

        self._advance_step(t)
        self._beta_tilde = beta_tilde_t


class ScheduleFreePlusAdamW(ScheduleFreePlusOptimizer, ScheduleFreeAdamW):
    """ScheduleFree+ AdamW with loss-dependent Polyak step sizing."""

    def __init__(
        self,
        params,
        lr: float = 1.0,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        sf_beta: float = 0.9,
        sf_beta_max: float = 0.95,
        anneal_steps: int = 0,
        polyak_beta: float = 0.9,
        warmup_steps: int = 0,
        c_warmup_steps: int = 0,
        r: float = 0.0,
        weight_lr_power: float = 2.0,
        dtype: torch.dtype | None = None,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
        max_eta: float | None = None,
        weight_decay_mode: str = "adamc",
    ) -> None:
        ScheduleFreeAdamW.__init__(
            self,
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            weight_decay_mode=weight_decay_mode,
            sf_beta=sf_beta,
            sf_beta_max=sf_beta_max,
            anneal_steps=anneal_steps,
            warmup_steps=warmup_steps,
            c_warmup_steps=c_warmup_steps,
            r=r,
            weight_lr_power=weight_lr_power,
            dtype=dtype,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
        )
        self._init_schedule_free_plus(
            polyak_beta=polyak_beta,
            max_eta=max_eta,
        )

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        self._validate_decay_groups()
        self._validate_shared_lr()
        if self._latest_loss_report_version == self._consumed_loss_report_version:
            return
        local_cache = self._collect_schedule_free_state()
        if not local_cache:
            return
        self._consumed_loss_report_version = self._latest_loss_report_version
        loss = self.latest_loss
        if loss is None:
            return
        gradient_scale = self._consume_gradient_scale()
        if not torch.isfinite(loss):
            step_factor = self.get_step_factor()
            self._step_skipped = 1 - step_factor
            return
        t = self._step_count + 1
        inner_gpu = self._schedule_free_correction(local_cache)
        l1_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        for cached in local_cache.values():
            contribution = global_abs_sum(cached["g"], reference=cached["p"])
            if cached["group"]["weight_decay_mode"] == "hyperball":
                # Hyperball multiplies Adam's preconditioner by R / ||u||.
                # Apply the same multiplier to SF+'s L1 metric approximation.
                contribution *= self._prepare_hyperball_update(cached)["scale"]
            l1_gpu += contribution.to(device=l1_gpu.device)

        l1, inner = torch.stack([l1_gpu, inner_gpu]).tolist()
        l1 /= gradient_scale
        inner /= gradient_scale

        beta_tilde_t = self._compute_beta_tilde(t)
        eta = self._compute_polyak_step(l1, inner, float(loss), t)
        if eta is None:
            return
        alpha, c = self._update_schedule_free_coefficients(t, eta)

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                cached = local_cache[id(p)]
                if group["weight_decay_mode"] == "hyperball":
                    self._apply_hyperball_update(cached, alpha, c, beta_tilde_t)
                    continue
                state["_p_step"] = state.get("_p_step", 0) + 1
                schedule_free_adamw_step(
                    get_local_tensor(p),
                    cached["g"],
                    alpha=alpha,
                    weight_decay=group["weight_decay"],
                    weight_decay_mode=group["weight_decay_mode"],
                    betas=group["betas"],
                    eps=group["eps"],
                    step=state["_p_step"],
                    c=c,
                    sf_beta=beta_tilde_t,
                    moment1_ema=get_local_tensor(state["moment1_ema"]),
                    moment2_ema=get_local_tensor(state["moment2_ema"]),
                    z=cached["z"],
                    x=cached["x"],
                )

        self._advance_step(t)
        self._beta_tilde = beta_tilde_t
