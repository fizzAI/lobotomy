"""Print the resolved run before training and report constructed state after startup."""

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import rich
import torch

from lobotomy.cli.callbacks import Callback
from lobotomy.cli.common import DurationUnit
from lobotomy.optimizer.algorithms.muon import muon_lr_adjust_ratio

if TYPE_CHECKING:
    from .config import FizzConfig

log = logging.getLogger(__name__)


def report_dry_run(config: "FizzConfig") -> None:
    """Print the resolved experiment and its parameter budget without allocating anything.

    This is the only description of a run that a `--dry-run` produces, so it has to stay
    complete enough to catch a wrong shape or budget before a long job starts.
    """
    rich.print(config)
    model = config.model
    rich.print(f"[b blue]Total parameters:[/] {model.num_params:,d}")
    rich.print(f"[b blue]Non-embedding parameters:[/] {model.num_non_embedding_params:,d}")
    if (folded_params := model.num_params_with_vha_folded) is not None:
        rich.print(f"[b blue]Estimated parameters with VHA folded:[/] {folded_params:,d}")
        folded_non_embedding = model.num_non_embedding_params + folded_params - model.num_params
        rich.print(
            f"[b blue]Estimated non-embedding parameters with VHA folded:[/] "
            f"{folded_non_embedding:,d}"
        )
    if model.mtp is not None:
        rich.print(f"[b blue]MTP parameters:[/] {model.num_mtp_params:,d}")
        rich.print(
            f"[b blue]Parameters without MTP:[/] {model.num_params - model.num_mtp_params:,d}"
        )
        folded_without_mtp = model.num_params_with_vha_folded_without_mtp
        if folded_without_mtp is not None:
            rich.print(
                f"[b blue]Estimated parameters with VHA folded, without MTP:[/] "
                f"{folded_without_mtp:,d}"
            )
    if (distill := config.recipe.distill) is not None:
        rich.print(
            f"[b blue]Distillation:[/] teacher={distill.teacher}, loss={distill.loss}, "
            f"direction={distill.direction}, top_k={distill.top_k}, "
            f"temperature={distill.temperature:g}, kl_coef={distill.kl_coef:g}, "
            f"ce_coef={distill.ce_coef:g}"
        )
    if (gem := config.recipe.gem) is not None:
        rich.print(f"[b blue]GEM:[/] top_k={gem.top_k}, coef={gem.coef:g}")
    duration = config.trainer.max_duration
    if config.train_module.patch is not None and duration.unit == DurationUnit.epochs:
        rich.print(
            f"[b blue]Patch budget:[/] determined from the loaded datamix at startup "
            f"({duration.value} epoch(s), K={config.recipe.patch.size}, "
            f"raw-token fraction={config.recipe.patch.frac:g})"
        )
    elif (patch := config.train_module.patch) is not None:
        rich.print(
            f"[b blue]Patch phase:[/] {patch.patch_steps:,} steps, "
            f"{patch.patch_tokens:,} raw tokens, K={patch.size}"
        )
        rich.print(
            f"[b blue]Token phase:[/] {patch.token_steps:,} steps, "
            f"{patch.total_tokens - patch.patch_tokens:,} raw tokens"
        )
        rich.print(
            f"[b blue]Total:[/] {patch.total_tokens:,} raw tokens, "
            f"{patch.total_steps * patch.batch_size:,} transformer positions"
        )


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
                "Patch schedule: K=%d; patch steps=%d; token steps=%d; raw tokens=%d; "
                "model positions=%d",
                patch.size,
                patch.patch_steps,
                patch.token_steps,
                patch.total_tokens,
                patch.total_steps * patch.batch_size,
            )
        log.info("Residual activation dtype: %s", getattr(module.model, "residual_dtype", None))
        if (distillation := getattr(module, "distillation", None)) is not None:
            teacher = getattr(module, "teacher_model", None)
            log.info(
                "Distillation: loss=%s; direction=%s; top_k=%d; temperature=%g; "
                "kl_coef=%g; ce_coef=%g",
                distillation.loss,
                distillation.direction,
                distillation.top_k,
                distillation.temperature,
                distillation.kl_coef,
                distillation.ce_coef,
            )
            if teacher is not None:
                teacher_dtypes: Counter[str] = Counter()
                for p in teacher.parameters():
                    teacher_dtypes[str(p.dtype)] += p.numel()
                log.info(
                    "Distillation teacher parameters: %d; by dtype: %s",
                    sum(teacher_dtypes.values()),
                    dict(teacher_dtypes),
                )
        if (gem := getattr(module, "gem", None)) is not None:
            log.info("GEM: top_k=%d; coef=%g", gem.top_k, gem.coef)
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
