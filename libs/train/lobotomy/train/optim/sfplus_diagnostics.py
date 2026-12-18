"""Read-only, sampled diagnostics for the pinned prejac ScheduleFree+ Adam optimizer."""

import math

import torch

from lobotomy.optimizer import ScheduleFreePlusAdamW
from lobotomy.optimizer.algorithms.adam import adam_direction, update_adam_moments
from lobotomy.optimizer.runtime.distributed import get_local_tensor, global_abs_sum, global_dot


def _movement(norm_sq: float, delta_sq: float, inner: float) -> dict[str, float]:
    # Use the small displacement rather than subtracting nearly equal cosines.
    valid = norm_sq > 0 and norm_sq + 2 * inner + delta_sq > 0
    return {
        "absolute_norm": math.sqrt(max(delta_sq, 0.0)),
        "relative_norm": math.sqrt(max(delta_sq, 0.0) / norm_sq) if norm_sq > 0 else 0.0,
        "angle_deg": (
            math.degrees(
                math.atan2(math.sqrt(max(norm_sq * delta_sq - inner**2, 0.0)), norm_sq + inner)
            )
            if valid
            else 0.0
        ),
        "angle_defined": float(valid),
    }


class SFPlusDiagnostics:
    """Measure a real optimizer step without changing gradients, moments, or iterates.

    Snapshots require three additional parameter-sized buffers on sampled steps.
    DTensor statistics are reduced over shards using prejac's optimizer semantics;
    replicated DDP parameters are not summed across replicas. The quadratic metric
    uses the updated second moment and epsilon. Both it and the L1 proxy are divided
    by the clipping multiplier once, matching SF+'s gradient-scale convention.
    ``quadratic_raw_gradient`` instead holds that preconditioner fixed and uses the
    unclipped gradient twice; it is deliberately named separately.
    """

    def __init__(self, model: torch.nn.Module, optim: ScheduleFreePlusAdamW):
        self.optim = optim
        self.names = {id(p): name for name, p in model.named_parameters()}
        self.snapshots: list = []
        self.metrics: dict[str, float] = {}
        self.step = 0

    @torch.no_grad()
    def before_step(self) -> bool:
        """Preview the denominator and snapshot initialized active parameters."""
        self.snapshots.clear()
        self.metrics.clear()
        opt = self.optim
        active = [
            (p, group) for group in opt.param_groups for p in group["params"] if p.grad is not None
        ]
        if not active or any("x" not in opt.state.get(p, {}) for p, _ in active):
            return False  # Do not initialize optimizer state just for instrumentation.
        if opt.latest_loss is None:
            return False
        scale = opt.latest_gradient_scale
        # These scheduler internals are the quantities being reported; prejac exposes no
        # readers for them.
        self.step = opt._step_count  # noqa: SLF001
        beta = opt._compute_beta_tilde(self.step + 1)  # noqa: SLF001
        proxy = quadratic = inner = dot_direction = 0.0
        for p, group in active:
            state = opt.state[p]
            g = get_local_tensor(p.grad).detach().float()
            m = get_local_tensor(state["moment1_ema"]).clone()
            v = get_local_tensor(state["moment2_ema"]).clone()
            update_adam_moments(g, m, v, group["betas"])
            direction, denominator = adam_direction(
                m, v, betas=group["betas"], step=state["_p_step"] + 1, eps=group["eps"]
            )
            multiplier = 1.0
            if group["weight_decay_mode"] == "hyperball":
                length = float(global_dot(direction, direction, reference=p).sqrt())
                multiplier = float(state["hyperball_radius"]) / length if length > 0 else 0.0
            dp = math.sqrt(math.pi / 2) * float(global_abs_sum(g, reference=p)) * multiplier / scale
            dq = float(global_dot(g, g / denominator, reference=p)) * multiplier / scale
            proxy += dp
            quadratic += dq
            x, z = get_local_tensor(state["x"]), get_local_tensor(state["z"])
            inner += float(global_dot(g, z - x, reference=p)) / scale
            dot_direction += float(global_dot(g, direction, reference=p)) * multiplier / scale
            name = self.names[id(p)]
            if p.ndim == 2:
                self.metrics[f"parameter/{name}/denominator_proxy"] = dp
                self.metrics[f"parameter/{name}/denominator_quadratic"] = dq
            self.snapshots.append(
                (p, name, {"x": x.clone(), "y": get_local_tensor(p).clone(), "z": z.clone()})
            )
        loss = float(opt.latest_loss)
        self.metrics.update(
            {
                "loss": loss,
                "beta": beta,
                "gradient_scale": scale,
                "correction_inner": inner,
                "correction": beta * inner,
                "numerator_unclamped": loss + beta * inner,
                "numerator": max(0.0, loss + beta * inner),
                "denominator/proxy": proxy,
                "denominator/proxy_clipped": proxy * scale,
                "denominator/quadratic": quadratic,
                "denominator/quadratic_clipped": quadratic * scale,
                "denominator/quadratic_raw_gradient": quadratic / scale,
                "denominator/proxy_over_quadratic": proxy / quadratic if quadratic > 0 else 0.0,
                "gradient_dot_proposed_direction": dot_direction,
            }
        )
        return True

    @torch.no_grad()
    def after_step(self) -> dict[str, float]:
        """Measure realized movement, including zero movement on rejected steps."""
        opt = self.optim
        realized_dot = 0.0
        totals = {key: [0.0, 0.0, 0.0] for key in ("x", "y", "z")}
        for p, name, old in self.snapshots:
            state = opt.state[p]
            for key, before in old.items():
                after = get_local_tensor(p if key == "y" else state[key])
                delta = after - before
                if key == "y":
                    value = float(global_dot(get_local_tensor(p.grad), delta, reference=p))
                    value /= self.metrics["gradient_scale"]
                    realized_dot += value
                    if p.ndim == 2:
                        self.metrics[f"parameter/{name}/gradient_dot_y_update"] = value
                values = (
                    float(global_dot(before, before, reference=p)),
                    float(global_dot(delta, delta, reference=p)),
                    float(global_dot(before, delta, reference=p)),
                )
                totals[key] = [a + b for a, b in zip(totals[key], values, strict=False)]
                if p.ndim == 2:
                    for metric, value in _movement(*values).items():
                        self.metrics[f"parameter/{name}/{key}/{metric}"] = value
        for key, global_values in totals.items():
            for metric, value in _movement(*global_values).items():
                self.metrics[f"movement/{key}/{metric}"] = value
        self.metrics["gradient_dot_realized_y_update"] = realized_dot
        count = opt._polyak_ema_count  # noqa: SLF001
        self.metrics["denominator/ema"] = (
            opt._polyak_ema / (1 - opt.polyak_beta**count) if count else 0.0  # noqa: SLF001
        )
        self.metrics["step_accepted"] = float(opt._step_count > self.step)  # noqa: SLF001
        self.snapshots.clear()
        return dict(self.metrics)


def prediction_metrics(before: torch.Tensor, after: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compare vocabulary logits on the exact same standalone token prefix."""
    before, after = before.float(), after.float()
    log_p, log_q = before.log_softmax(-1), after.log_softmax(-1)
    return {
        "prediction/kl_before_after": (log_p.exp() * (log_p - log_q)).sum(-1).mean(),
        "prediction/top1_changed": (before.argmax(-1) != after.argmax(-1)).float().mean(),
        "prediction/logit_change_rms": (after - before).square().mean().sqrt(),
    }
