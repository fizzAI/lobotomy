"""Optim configuration for Fizz pretraining."""

from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import (
    CosWithWarmup,
    FOAMConfig,
    KLFOAMConfig,
    KLSOAPConfig,
    MechanicAdamWConfig,
    MechanicMuonConfig,
    MousseConfig,
    MuonConfig,
    OptimConfig,
    OptimGroupOverride,
    SkipStepAdamWConfig,
    SkipStepKLFOAMConfig,
    SkipStepKLSOAPConfig,
)
from lobotomy.train.optim.config import MatrixAwareOptimConfig
from lobotomy.train.optim.scheduler import Scheduler

from .defaults import (
    DEFAULT_BETA2,
    DEFAULT_LR,
    DEFAULT_MUON_LR,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WD_ADAMC,
    DEFAULT_WD_ADAMW,
)

OPTIMIZERS = (
    "skip_step_adamw",
    "muon",
    "mousse",
    "mechanic_adamw",
    "mechanic_muon",
    "kl_soap",
    "skip_step_kl_soap",
    "foam",
    "kl_foam",
    "skip_step_kl_foam",
)


def build_optim(optim_variant: str) -> tuple[OptimConfig, Scheduler | None]:
    """
    Build the optimizer (and optional scheduler) for the given optimizer variant.

    Note that the Muon-based configs split the parameters into Muon (matrix) and AdamW
    (embeddings, LM head, vectors) groups themselves, with zero weight decay on the embeddings,
    so no group overrides are needed for those.
    """
    if optim_variant == "skip_step_adamw":
        group_overrides = [
            OptimGroupOverride(params=["embeddings.weight"], opts={"weight_decay": 0.0})
        ]
        optim = SkipStepAdamWConfig(
            lr=DEFAULT_LR,
            weight_decay=DEFAULT_WD_ADAMC,
            betas=(0.9, DEFAULT_BETA2),
            group_overrides=group_overrides,
            weight_decay_mode="adamc",
        )
        return optim, CosWithWarmup(warmup=DEFAULT_WARMUP_STEPS)

    if optim_variant == "muon":
        optim = MuonConfig(
            lr=DEFAULT_MUON_LR,
            betas=(0.9, DEFAULT_BETA2),
            weight_decay=DEFAULT_WD_ADAMW,
        )
        return optim, CosWithWarmup(warmup=DEFAULT_WARMUP_STEPS)

    if optim_variant == "mousse":
        defaults = MousseConfig()
        optim = MousseConfig(
            lr=defaults.lr,
            weight_decay=defaults.weight_decay,
            betas=(0.9, DEFAULT_BETA2),
        )
        return optim, CosWithWarmup(warmup=DEFAULT_WARMUP_STEPS)

    if optim_variant == "mechanic_adamw":
        optim = MechanicAdamWConfig(
            betas=(0.9, DEFAULT_BETA2),
            group_overrides=[
                OptimGroupOverride(params=["embeddings.weight"], opts={"weight_decay": 0.0})
            ],
        )
        return optim, CosWithWarmup(warmup=DEFAULT_WARMUP_STEPS)

    if optim_variant == "mechanic_muon":
        optim = MechanicMuonConfig(betas=(0.9, DEFAULT_BETA2))
        return optim, CosWithWarmup(warmup=DEFAULT_WARMUP_STEPS)

    if optim_variant in ("kl_soap", "skip_step_kl_soap"):
        kl_soap_class = KLSOAPConfig if optim_variant == "kl_soap" else SkipStepKLSOAPConfig
        optim = kl_soap_class(aux_lr=DEFAULT_LR, dtype=DType.float32)
        return optim, CosWithWarmup(warmup=DEFAULT_WARMUP_STEPS)

    if optim_variant == "foam":
        optim = FOAMConfig(aux_lr=DEFAULT_LR, dtype=DType.float32)
        return optim, CosWithWarmup(warmup=DEFAULT_WARMUP_STEPS)

    if optim_variant in ("kl_foam", "skip_step_kl_foam"):
        kl_foam_class = KLFOAMConfig if optim_variant == "kl_foam" else SkipStepKLFOAMConfig
        optim = kl_foam_class(aux_lr=DEFAULT_LR, dtype=DType.float32)
        return optim, CosWithWarmup(warmup=DEFAULT_WARMUP_STEPS)

    raise ValueError(f"Unknown train_module.optim.type: {optim_variant}; choose from {OPTIMIZERS}")


def configure_ple_optimizer(config) -> None:
    """Exclude the PLE token table from weight decay on plain optimizers."""
    if config.model.ple is None:
        return
    config.model.ple.__post_init__()
    optim = config.train_module.optim
    if isinstance(optim, MatrixAwareOptimConfig):
        return
    if isinstance(optim, (KLSOAPConfig, SkipStepKLSOAPConfig)) and (
        optim.aux_lr is not None or optim.adam_weight_decay_mode is not None
    ):
        return
    config.train_module.optim.group_overrides = [
        *(config.train_module.optim.group_overrides or []),
        OptimGroupOverride(params=["ple_embeddings.weight"], opts={"weight_decay": 0.0}),
    ]
