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
    ScheduleFreeAdamWConfig,
    ScheduleFreePlusAdamWConfig,
    SkipStepAdamWConfig,
    SkipStepKLFOAMConfig,
    SkipStepKLSOAPConfig,
)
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
    "schedule_free_adamw",
    "schedule_free_plus_adamw",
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

    if optim_variant in ("schedule_free_adamw", "schedule_free_plus_adamw"):
        group_overrides = [
            OptimGroupOverride(
                params=["embeddings.weight"],
                opts={"weight_decay_mode": "adamc", "weight_decay": 0.0},
            ),
            OptimGroupOverride(
                params=[
                    "*.feed_forward_norm.weight",
                    "*.attention_norm.weight",
                    "*.attention.q_norm.weight",
                    "*.attention.k_norm.weight",
                    "lm_head.norm.weight",
                ],
                opts={"weight_decay_mode": "adamc", "weight_decay": 0.0},
            ),
        ]
        config_class = (
            ScheduleFreePlusAdamWConfig
            if optim_variant == "schedule_free_plus_adamw"
            else ScheduleFreeAdamWConfig
        )
        optim = config_class(
            lr=config_class().lr,
            betas=(0.9, DEFAULT_BETA2),
            weight_decay=DEFAULT_WD_ADAMC,
            warmup_steps=DEFAULT_WARMUP_STEPS,
            c_warmup_steps=2 * DEFAULT_WARMUP_STEPS,
            r=1.0,
            group_overrides=group_overrides,
            anneal_steps=-1,
        )
        # Both variants manage their own warmup and averaging.
        return optim, None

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


def configure_attention_residual_optimizer(config) -> None:
    """Exclude AttnRes weight decay only when the model includes its parameters."""
    optim = config.train_module.optim
    if config.model.attention_residual is None or not isinstance(
        optim, (ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig)
    ):
        return
    optim.group_overrides = [
        *(optim.group_overrides or []),
        OptimGroupOverride(
            params=[
                "*.feed_forward_residual.*",
                "*.attention_residual.*",
                "final_attention_residual.*",
            ],
            opts={"weight_decay_mode": "adamc", "weight_decay": 0.0},
        ),
    ]


def configure_mtp_optimizer(config) -> None:
    """Exclude MTP input norms from decay for Fizz's schedule-free optimizers."""
    optim = config.train_module.optim
    if config.model.mtp is None or not isinstance(
        optim, (ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig)
    ):
        return
    optim.group_overrides = [
        *(optim.group_overrides or []),
        OptimGroupOverride(
            params=["mtp_modules.*.hidden_norm.weight", "mtp_modules.*.embedding_norm.weight"],
            opts={"weight_decay_mode": "adamc", "weight_decay": 0.0},
        ),
    ]


def configure_residual_gate_optimizer(config) -> None:
    """Exclude residual gate weight decay only when the model includes its parameters."""
    optim = config.train_module.optim
    loop = config.model.loop
    if (
        loop is None
        or loop.residual_gate is None
        or not isinstance(optim, (ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig))
    ):
        return
    optim.group_overrides = [
        *(optim.group_overrides or []),
        OptimGroupOverride(
            params=["loop_residual_gate.*"],
            opts={"weight_decay_mode": "adamc", "weight_decay": 0.0},
        ),
    ]


def configure_gated_residual_optimizer(config) -> None:
    optim = config.train_module.optim
    hc = config.model.hyper_connection
    if hc is None or not isinstance(optim, (ScheduleFreeAdamWConfig, ScheduleFreePlusAdamWConfig)):
        return
    replacements = {}
    if not hc.branch_norm:
        replacements.update(
            {
                "*.feed_forward_norm.weight": "*.feed_forward_residual_stream.stream_weight"
                if hc.stream_affine
                else None,
                "*.attention_norm.weight": "*.attention_residual_stream.stream_weight"
                if hc.stream_affine
                else None,
            }
        )
    if hc.final_read:
        replacements["lm_head.norm.weight"] = (
            "final_stream_read.stream_weight" if hc.stream_affine else None
        )
    for group in optim.group_overrides or []:
        group.params = [
            replacement
            for name in group.params
            if (replacement := replacements.get(name, name)) is not None
        ]
