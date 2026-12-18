"""SOAP optimizer for matrix parameters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch.optim.optimizer import Optimizer

from ..algorithms.adam import StepFactor
from ..algorithms.soap import (
    apply_soap_update,
    init_soap_state,
    soap_is_initialized,
    update_soap_preconditioner,
)
from ..algorithms.weight_decay import (
    WeightDecayMode,
    apply_decay,
    normalize_weight_decay_groups,
    normalize_weight_decay_mode,
    with_hyperball,
)
from ..runtime.distributed import get_local_tensor, is_dtensor
from ..runtime.step import with_closure
from .skip_step import SkipStepOptimizer


def _validate_betas(betas: tuple[float, float]) -> None:
    if len(betas) != 2 or not all(0.0 <= beta < 1.0 for beta in betas):
        raise ValueError(f"betas must contain two values in [0, 1), got {betas}.")


def _validate_shampoo_beta(shampoo_beta: float | None) -> None:
    if shampoo_beta is None or shampoo_beta < 0.0:
        return
    if shampoo_beta >= 1.0:
        raise ValueError(f"shampoo_beta must be negative or a value in [0, 1), got {shampoo_beta}.")


def _validate_soap_group(group: Mapping[str, Any]) -> None:
    if group["lr"] < 0.0:
        raise ValueError(f"lr must be >= 0, got {group['lr']}.")

    _validate_betas(group["betas"])
    _validate_shampoo_beta(group["shampoo_beta"])

    if group["eps"] < 0.0:
        raise ValueError(f"eps must be >= 0, got {group['eps']}.")
    if group["weight_decay"] < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {group['weight_decay']}.")
    if not isinstance(group["precondition_frequency"], int):
        raise ValueError("precondition_frequency must be an integer.")
    if group["precondition_frequency"] < 1:
        raise ValueError("precondition_frequency must be >= 1.")


def _validate_soap_parameters(params) -> None:
    for p in params:
        if is_dtensor(p):
            raise NotImplementedError(
                "SOAP requires full local matrix parameters; DTensors are unsupported."
            )
        if p.ndim != 2:
            raise ValueError(
                f"Matrix-only SOAP requires every parameter to be 2D, got shape {tuple(p.shape)}."
            )
        if not p.is_floating_point():
            raise TypeError("SOAP parameters must have floating-point dtypes.")


@with_hyperball
def soap_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, object],
    *,
    lr: float,
    betas: tuple[float, float],
    shampoo_beta: float | None,
    eps: float,
    weight_decay: float,
    precondition_frequency: int,
    weight_decay_mode: WeightDecayMode = "adamw",
    step_factor: StepFactor = 1.0,
) -> bool:
    """Run one SOAP update for a single matrix parameter.

    The state step is the number of parameter updates already applied. The
    first accepted gradient initializes SOAP's eigenbasis and is deliberately
    not applied, matching the SOAP algorithm's warm-up sequence.

    Returns ``True`` when a parameter update was applied.
    """
    if "_soap_step" not in state:
        state["_soap_step"] = 0

    current_step = int(state["_soap_step"])
    resolved_beta = betas[1] if shampoo_beta is None or shampoo_beta < 0 else shampoo_beta

    if not soap_is_initialized(state):
        initialized = update_soap_preconditioner(
            grad,
            state,
            beta=resolved_beta,
            step=current_step,
            precondition_frequency=precondition_frequency,
            step_factor=step_factor,
        )
        if initialized:
            return False

    # A rejected step must leave the parameter, moments, covariance estimates,
    # basis, and step counter unchanged.
    if isinstance(step_factor, torch.Tensor):
        if step_factor.numel() != 1:
            raise ValueError("SOAP step_factor tensor must be scalar.")
        if bool(step_factor.detach().item() == 0.0):
            return False
    elif step_factor == 0.0:
        return False

    parameter_step = current_step + 1
    apply_decay(
        p,
        mode=weight_decay_mode,
        lr=lr,
        weight_decay=weight_decay,
        step_factor=step_factor,
    )
    apply_soap_update(
        p,
        grad,
        state,
        betas=betas,
        step=parameter_step,
        eps=eps,
        step_size=lr * step_factor,
        step_factor=step_factor,
    )
    state["_soap_step"] = parameter_step

    # The current gradient updates the Shampoo covariance after the parameter
    # update. Basis refreshes therefore do not affect the update that just ran.
    update_soap_preconditioner(
        grad,
        state,
        beta=resolved_beta,
        step=parameter_step,
        precondition_frequency=precondition_frequency,
        step_factor=step_factor,
    )
    return True


def _run_soap_optimizer_step(optimizer, *, step_factor: StepFactor = 1.0) -> None:
    normalize_weight_decay_groups(optimizer.param_groups)

    for group in optimizer.param_groups:
        _validate_soap_group(group)
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise RuntimeError("SOAP does not support sparse gradients.")
            if is_dtensor(p):
                raise NotImplementedError(
                    "SOAP requires full local matrix parameters; DTensors are unsupported."
                )

            local_p = get_local_tensor(p)
            grad = get_local_tensor(p.grad).detach()
            state = optimizer.state[p]
            if len(state) == 0:
                init_soap_state(
                    state,
                    local_p,
                    dtype=optimizer.dtype,
                    preconditioner_dtype=optimizer.preconditioner_dtype,
                    step_key="_soap_step",
                )

            soap_step(
                local_p,
                grad,
                state,
                lr=group["lr"],
                betas=group["betas"],
                shampoo_beta=group["shampoo_beta"],
                eps=group["eps"],
                weight_decay=group["weight_decay"],
                precondition_frequency=group["precondition_frequency"],
                weight_decay_mode=group["weight_decay_mode"],
                step_factor=step_factor,
            )


def _soap_defaults(
    *,
    lr: float,
    betas: tuple[float, float],
    shampoo_beta: float | None,
    eps: float,
    weight_decay: float,
    precondition_frequency: int,
    weight_decay_mode: WeightDecayMode,
) -> dict[str, Any]:
    defaults = dict(
        lr=lr,
        betas=betas,
        shampoo_beta=shampoo_beta,
        eps=eps,
        weight_decay=weight_decay,
        precondition_frequency=precondition_frequency,
        weight_decay_mode=normalize_weight_decay_mode(weight_decay_mode),
    )
    _validate_soap_group(defaults)
    return defaults


class SOAP(Optimizer):
    """SOAP (Shampoo with Adam in the Preconditioner's eigenbasis).

    This implementation intentionally supports 2D floating-point parameters
    only. The first accepted gradient initializes the left and right Shampoo
    eigenbases and is not used for a parameter update. Subsequent updates run
    Adam in the current SOAP basis, while the Shampoo covariance estimates are
    refreshed after each update and the basis is refreshed periodically.

    ``shampoo_beta=None`` (or ``-1``) reuses Adam's ``beta2`` for the
    covariance estimates. ``dtype`` controls the Adam moment buffers and
    ``preconditioner_dtype`` controls covariance/eigenbasis linear algebra.
    """

    _validate_parameters = staticmethod(_validate_soap_parameters)

    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float | None = -1.0,
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        precondition_frequency: int = 10,
        dtype: torch.dtype | None = None,
        preconditioner_dtype: torch.dtype | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
    ) -> None:
        defaults = _soap_defaults(
            lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            weight_decay_mode=weight_decay_mode,
        )
        super().__init__(params, defaults)
        normalize_weight_decay_groups(self.param_groups)
        for group in self.param_groups:
            _validate_soap_group(group)
        self._validate_parameters(p for group in self.param_groups for p in group["params"])
        self.dtype = dtype
        self.preconditioner_dtype = preconditioner_dtype

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        _run_soap_optimizer_step(self)

    def load_state_dict(self, state_dict: dict) -> None:
        """Load SOAP state without downcasting preconditioner buffers.

        PyTorch normally casts floating optimizer state to the parameter dtype
        while loading. SOAP may deliberately keep its covariance matrices and
        eigenbases in fp32 for bf16/fp16 parameters, so restore the checkpoint
        dtypes after the normal parameter-id remapping.
        """
        super().load_state_dict(state_dict)
        saved_state = state_dict.get("state", {})
        for saved_group, group in zip(
            state_dict["param_groups"],
            self.param_groups,
        ):
            for saved_id, parameter in zip(
                saved_group["params"],
                group["params"],
            ):
                parameter_state = saved_state.get(saved_id, {})
                for key, value in parameter_state.items():
                    if isinstance(value, torch.Tensor) and value.is_floating_point():
                        self.state[parameter][key] = value.to(
                            device=parameter.device,
                            dtype=value.dtype,
                        ).clone()


class SkipStepSOAP(SkipStepOptimizer):
    """SOAP with loss/gradient-norm spike step skipping."""

    _validate_parameters = staticmethod(_validate_soap_parameters)

    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.95, 0.95),
        shampoo_beta: float | None = -1.0,
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        precondition_frequency: int = 10,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
        dtype: torch.dtype | None = None,
        preconditioner_dtype: torch.dtype | None = None,
        weight_decay_mode: WeightDecayMode = "adamw",
    ) -> None:
        defaults = _soap_defaults(
            lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            weight_decay_mode=weight_decay_mode,
        )
        super().__init__(
            params,
            defaults,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
        )
        normalize_weight_decay_groups(self.param_groups)
        for group in self.param_groups:
            _validate_soap_group(group)
        self._validate_parameters(p for group in self.param_groups for p in group["params"])
        self.dtype = dtype
        self.preconditioner_dtype = preconditioner_dtype

    def load_state_dict(self, state_dict: dict) -> None:
        """Load SOAP state while retaining preconditioner buffer dtypes."""
        super().load_state_dict(state_dict)
        saved_state = state_dict.get("state", {})
        for saved_group, group in zip(
            state_dict["param_groups"],
            self.param_groups,
        ):
            for saved_id, parameter in zip(
                saved_group["params"],
                group["params"],
            ):
                parameter_state = saved_state.get(saved_id, {})
                for key, value in parameter_state.items():
                    if isinstance(value, torch.Tensor) and value.is_floating_point():
                        self.state[parameter][key] = value.to(
                            device=parameter.device,
                            dtype=value.dtype,
                        ).clone()

    @with_closure
    @torch.no_grad()
    def step(self) -> None:
        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        if self._skip_decision:
            return
        # The accepted decision is already known on the CPU. Avoid reading
        # the device step-factor tensor again for each matrix.
        _run_soap_optimizer_step(self, step_factor=1.0)


__all__ = ["SOAP", "SkipStepSOAP", "soap_step"]
