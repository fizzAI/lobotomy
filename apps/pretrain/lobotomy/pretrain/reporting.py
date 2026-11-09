"""Report actual parameter groups before training and allocated state after the first step."""

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import ClassVar

import torch
from prejac.algorithms.muon import muon_lr_adjust_ratio

from lobotomy.cli.callbacks import Callback

log = logging.getLogger(__name__)


@dataclass
class RuntimeReportCallback(Callback):
    """Inspect constructed objects, including optimizer options restored from checkpoints."""

    priority: ClassVar[int] = 10
    expected_parameter_dtype: str = "torch.float32"
    _reported_state: bool = field(default=False, init=False, repr=False)

    def pre_train(self):
        """Validate parameter precision and report optimizer groups before training."""
        module = self.trainer.train_module
        counts: Counter[str] = Counter()
        for p in module.model.parameters():
            counts[str(p.dtype)] += p.numel()
        if set(counts) != {self.expected_parameter_dtype}:
            raise ValueError(
                f"Actual parameter dtypes {dict(counts)} disagree with selected precision"
            )
        log.info("Actual parameter counts by dtype: %s", dict(counts))
        folded_params = getattr(module.model, "num_params_with_vha_folded", None)
        if folded_params is not None:
            log.info("Estimated total parameters with VHA folded: %s", f"{folded_params:,d}")
        log.info(
            "Execution: parallelism=%s; autocast=%s; global tokens=%s; microbatch tokens=%s",
            module.dp_config.name if module.dp_config else "single",
            module.autocast_precision,
            self.trainer.data_loader.global_batch_size,
            module.rank_microbatch_size,
        )
        if (patch := getattr(module, "patch", None)) is not None:
            log.info(
                "Patch schedule: K=%d; patch steps=%d; token steps=%d; raw tokens=%d; model positions=%d",
                patch.size,
                patch.patch_steps,
                patch.token_steps,
                patch.total_tokens,
                patch.total_steps * patch.batch_size,
            )
        log.info("Residual activation dtype: %s", getattr(module.model, "residual_dtype", None))
        if (mtp := getattr(module.model, "mtp", None)) is not None:
            log.info("MTP: prediction depths=%d; loss weight=%g", mtp.num_layers, mtp.loss_weight)
        for i, group in enumerate(module.optim.param_groups):
            algorithm = group.get("algorithm", type(module.optim).__name__)
            scales = [
                (
                    muon_lr_adjust_ratio(p, group.get("adjust_lr"))
                    if algorithm in ("muon", "mousse") and p.ndim == 2
                    else 1.0
                )
                for p in group["params"]
            ]
            if not scales:
                continue
            lr = float(group["lr"])
            peak_lr = float(group.get("initial_lr", lr))
            log.info(
                "Group %d: algorithm=%s; tensors=%d; elements=%d; configured/current LR=%g; "
                "peak LR=%g; peak shape-adjusted LR range=[%g, %g]; decay=%s %s; betas=%s",
                i,
                algorithm,
                len(scales),
                sum(p.numel() for p in group["params"]),
                lr,
                peak_lr,
                peak_lr * min(scales),
                peak_lr * max(scales),
                group.get(
                    "weight_decay_mode", "adamc" if "ScheduleFree" in algorithm else "unspecified"
                ),
                group.get("weight_decay"),
                group.get("betas"),
            )
            if algorithm == "mousse":
                log.info(
                    "Group %d Mousse: factor=%s; preconditioner precision=%s; NS=%s; exponent=%s",
                    i,
                    group.get("factor_method"),
                    group.get("preconditioner_precision"),
                    group.get("ns_method"),
                    group.get("curvature_exponent"),
                )
        log.info("Optimizer tensor-state dtypes before training: %s", self._state_dtypes())
        log.info(
            "Schedule: %s; gradient clipping: %s",
            module.scheduler or "optimizer-managed",
            module.max_grad_norm,
        )

    def _state_dtypes(self):
        dtypes: dict[str, set[str]] = {}
        for state in self.trainer.train_module.optim.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    dtypes.setdefault(key, set()).add(str(value.dtype))
        return {key: sorted(values) for key, values in sorted(dtypes.items())}

    def post_step(self):
        """Report allocated optimizer state once per callback instance."""
        if not self._reported_state:
            log.info("Allocated optimizer tensor-state dtypes: %s", self._state_dtypes())
            self._reported_state = True
