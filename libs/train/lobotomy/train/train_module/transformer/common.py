import logging
from dataclasses import replace
from typing import Any, Callable, Dict, Optional

import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from prejac import MechanicOptimizer, ScheduleFreePlusOptimizer
from torch.distributed.checkpoint.metadata import Metadata

from lobotomy.modeling.distributed.checkpoint import prune_state_dict, swap_param_keys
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
