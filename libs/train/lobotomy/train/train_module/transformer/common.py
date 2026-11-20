import logging
import math
from dataclasses import replace
from typing import Any, Callable, Dict, Iterable, Optional, Sequence

import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
import torch.nn as nn
from prejac import MechanicOptimizer, ScheduleFreePlusOptimizer
from torch.distributed.checkpoint.metadata import Metadata
from torch.distributed.tensor import DTensor

from lobotomy.modeling.distributed.checkpoint import prune_state_dict, swap_param_keys
from lobotomy.modeling.nn.transformer.legacy import legacy_key_mapping
from lobotomy.train.optim import SkipStepOptimizer

log = logging.getLogger(__name__)


def state_dict_to_load(
    metadata: Metadata,
    load_opts: dist_cp_sd.StateDictOptions,
    get_state_dict: Callable[..., Dict[str, Any]],
    *,
    optim: Optional[bool] = None,
    load_key_mapping: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Prepare checkpoint load state consistently for ordinary and pipeline training."""
    has_optim_state: bool = False
    for key in metadata.state_dict_metadata.keys():
        if key.startswith("optim."):
            has_optim_state = True
            break

    if optim is None:
        if not has_optim_state:
            log.warning("No optimizer state found in checkpoint")
            optim = False
        else:
            optim = True

    if optim:
        if not has_optim_state:
            raise RuntimeError(
                "Checkpoint does not contain optimizer state, but 'optim=True' was requested"
            )

        if "optim.param_groups.0.params" in metadata.state_dict_metadata:
            # unflattened optimizer state
            if load_opts.flatten_optimizer_state_dict:
                log.warning(
                    "Loading checkpoint with an unflattened optimizer state even though "
                    "'flatten_optimizer_state_dict=True' in train module's 'state_dict_load_opts', "
                    "automatically switching to 'flatten_optimizer_state_dict=False'."
                )
                load_opts = replace(load_opts, flatten_optimizer_state_dict=False)
        else:
            # flattened optimizer state
            if not load_opts.flatten_optimizer_state_dict:
                log.warning(
                    "Loading checkpoint with a flattened optimizer state even though "
                    "'flatten_optimizer_state_dict=False' in train module's 'state_dict_load_opts', "
                    "automatically switching to 'flatten_optimizer_state_dict=True'."
                )
                load_opts = replace(load_opts, flatten_optimizer_state_dict=True)

    state_dict = get_state_dict(load_opts, optim=optim)
    # A checkpoint from before the residual connection rework stores those tensors under
    # names the model no longer uses, so ask the distributed planner for the old names and
    # let the model translate them back when it is loaded.
    swap_param_keys(
        state_dict, legacy_key_mapping(state_dict.get("model", {})), metadata=metadata,
        quiet=True,
    )
    if load_key_mapping is not None:
        swap_param_keys(state_dict, load_key_mapping, metadata=metadata)

    if not load_opts.strict:
        # Remove any keys in the 'state_dict' that are not present in the checkpoint.
        pruned_keys = prune_state_dict(state_dict, set(metadata.state_dict_metadata.keys()))
        if pruned_keys:
            log.warning(f"Checkpoint is missing the following keys: {pruned_keys}")

    return state_dict


class CheckpointStateMixin:
    """Checkpoint state methods shared by the ordinary and pipeline train modules.

    Implementers provide ``state_dict_save_opts``, ``state_dict_load_opts``,
    ``_get_state_dict``, and ``load_key_mapping``.
    """

    def state_dict(self, *, optim: Optional[bool] = None) -> Dict[str, Any]:
        if optim is None:
            optim = True
        return self._get_state_dict(self.state_dict_save_opts, optim=optim)

    def state_dict_to_load(
        self, metadata: Metadata, *, optim: Optional[bool] = None
    ) -> Dict[str, Any]:
        return state_dict_to_load(
            metadata,
            self.state_dict_load_opts,
            self._get_state_dict,
            optim=optim,
            load_key_mapping=self.load_key_mapping,
        )

    def state_dict_to_save(self, *, optim: Optional[bool] = None) -> Dict[str, Any]:
        return self.state_dict(optim=optim)

    def migrate_loaded_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Rename loaded tensors that older checkpoints spell differently, in place."""
        mapping = legacy_key_mapping(name for name, _ in self.model.named_parameters())
        if mapping:
            swap_param_keys(state_dict, mapping, reverse=True, quiet=True)


def optimizer_step_metrics(optim: torch.optim.Optimizer) -> Dict[str, Any]:
    """Collect optimizer-specific metrics after a production optimizer step."""
    metrics = {}
    if isinstance(optim, MechanicOptimizer):
        metrics["mechanic scale"] = optim.scale
    if isinstance(optim, SkipStepOptimizer):
        metrics["step skipped"] = optim.step_skipped
    if isinstance(optim, ScheduleFreePlusOptimizer):
        metrics.update(optim.polyak_metrics())
    return metrics


def total_grad_norm(
    parameters: Iterable[torch.nn.Parameter],
    norm_type: float = 2.0,
    foreach: Optional[bool] = None,
) -> torch.Tensor:
    """The norm of every gradient in ``parameters``, as a local tensor.

    Adapted from https://github.com/pytorch/torchtitan/blob/2a4437014e66bcf88a3f0419b816266e6326d539/torchtitan/utils.py#L348
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    norm = nn.utils.get_total_norm(grads, norm_type=norm_type, error_if_nonfinite=False, foreach=foreach)

    # A DTensor norm carries `_NormPartial` placements, so collecting it reduces it within
    # its own process group and returns a local tensor whose value is already the group's.
    if isinstance(norm, DTensor):
        norm = norm.full_tensor()
    return norm


def clip_grads_with_norm_(
    parameters: Iterable[torch.nn.Parameter],
    max_grad_norm: float,
    total_norm: torch.Tensor,
    foreach: Optional[bool] = None,
) -> None:
    """Scale gradients down so that ``total_norm`` fits within ``max_grad_norm``."""
    torch.nn.utils.clip_grads_with_norm_(
        list(parameters), max_grad_norm, total_norm, foreach=foreach
    )


def record_grad_norm(
    trainer,
    optimizers: Sequence[torch.optim.Optimizer],
    grad_norm: torch.Tensor,
    max_grad_norm: float,
) -> None:
    """Report the gradient norm and hand it to the optimizers that adapt their step to it."""
    # NOTE: grad norm is already reduced over ranks, so we set `reduce_type` to `None`.
    trainer.record_metric("total grad norm", grad_norm, reduce_type=None, namespace="optim")
    grad_norm_value: Optional[float] = None
    for optim in optimizers:
        if isinstance(optim, SkipStepOptimizer):
            if grad_norm_value is None:
                grad_norm_value = float(grad_norm)
            optim.latest_grad_norm = grad_norm_value
            if isinstance(optim, ScheduleFreePlusOptimizer) and math.isfinite(grad_norm_value):
                optim.latest_gradient_scale = min(1.0, max_grad_norm / (grad_norm_value + 1e-6))


def apply_scheduler(
    trainer,
    optimizers: Sequence[torch.optim.Optimizer],
    scheduler,
    *,
    scheduler_view=None,
    merge_strategy=None,
) -> None:
    """Set and report the learning rate for every parameter group of every optimizer.

    ``scheduler_view`` points the scheduler at a rebased view of the trainer (the patch
    phase rebases the step counters it reads) while metrics still go to the real trainer.
    """
    view = trainer if scheduler_view is None else scheduler_view
    for optim in optimizers:
        for group_idx, group in enumerate(optim.param_groups):
            new_lr = scheduler.set_lr(group, view)
            trainer.record_metric(
                f"LR (group {group_idx})",
                new_lr,
                namespace="optim",
                merge_strategy=merge_strategy,
            )
