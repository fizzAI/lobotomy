"""Base-model OPD with a frozen local teacher and random prefixes from a datamix.

Try it without downloads: uv run python -m lobotomy.experiments.opd --smoke-test
Train real models: uv run python -m lobotomy.experiments.opd --student STUDENT --teacher TEACHER
    --data-root DATA_ROOT --save-folder ./opd-run

STUDENT and TEACHER are OLMo-core checkpoints (or run folders containing step
checkpoints), including config.json. Defaults use the dclm_edu_1b datamix, eight
prompts per update, 2048-token context, and 256 generated tokens. Prompt sampling
stays within single EOS-delimited documents and excludes EOS from prompts. Cached
decoding batches eight sequences together; --generation-batch-size controls this separately
from the training/teacher --microbatch-size. Use --attention-backend flex for
FlexAttention, or --no-kv-cache for architectures requiring full-context decoding.
The optimizer
defaults to Muon with Hyperball, lr=0.02, aux_lr=0.002, betas=[0.9,0.95], and no
decay for auxiliary Adam groups. Override with --train_module.optim.FIELD=VALUE.
Add --wandb-project PROJECT (and optionally --wandb-name NAME) to log to W&B;
install the wandb extra and set WANDB_API_KEY first. Decoded rollouts are printed
and logged as W&B tables at step 1 and every 10 steps. Use --log-rollouts-every
and --log-rollout-samples to tune this (0 disables). Both models must
fit on one device and use the same tokenizer. Rerun with a larger --steps value
to resume from the latest output checkpoint. The smoke test uses random toy
models and synthetic pretraining text; it does not measure language quality.
Training defaults to full-vocabulary forward KL; --opd-loss sampled_reverse_kl
selects the original Tinker recipe. --anchor-ce-coef and/or --anchor-kl-coef add
an off-policy corpus-prompt anchor (CE and/or teacher forward KL) that counters
degeneration into predictable loops; both default to 0 (disabled). Student
weights/optimizer state stay FP32;
--dtype controls autocast computation and the frozen teacher's storage dtype.
"""

import argparse
import logging
import os
from pathlib import Path

import torch

from lobotomy.cli import Duration, prepare_training_environment
from lobotomy.cli.callbacks import (
    CheckpointerCallback,
    ConfigSaverCallback,
    WandBCallback,
)
from lobotomy.cli.checkpoint import Checkpointer
from lobotomy.config.command_line import assignments, merge
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.data import TokenizerConfig
from lobotomy.data.composable import (
    ComposableDataLoaderConfig,
    ConcatAndChunkInstanceSource,
    InMemoryTokenSource,
)
from lobotomy.data.predownload import predownload_data
from lobotomy.data.train_mixes import DATA_MIXES
from lobotomy.experiments.rl import (
    OPDLoss,
    OPDTrainModuleConfig,
    RandomPrefixDataLoader,
    RandomPrefixDataLoaderConfig,
    RewardTokenizer,
    RLTrainerConfig,
    RolloutLoggerCallback,
)
from lobotomy.io import file_exists, join_path
from lobotomy.modeling.distributed.checkpoint import load_experiment_config_from_checkpoint
from lobotomy.modeling.generate import GenerationConfig, TransformerGenerationModule
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import Transformer, TransformerConfig
from lobotomy.runtime.accelerator import resolve
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import MuonConfig, OptimConfig

log = logging.getLogger(__name__)


def _optimizer_config(lr: float | None, overrides: list[str]) -> OptimConfig:
    values = assignments(overrides)
    prefix = "train_module.optim."
    if any(not key.startswith(prefix) for key in values):
        raise ValueError("Only --train_module.optim.FIELD=VALUE dotted overrides are supported")
    values = {key.removeprefix(prefix): value for key, value in values.items()}
    optim_type = values.pop("type", "muon")
    optim = (
        MuonConfig(
            lr=0.02,
            aux_lr=0.002,
            betas=(0.9, 0.95),
            weight_decay_mode="hyperball",
            adam_weight_decay_mode="none",
        )
        if optim_type == "muon"
        else OptimConfig.from_dict({"type": optim_type})
    )
    if lr is not None:
        if "lr" in values:
            raise ValueError("Use either --lr or --train_module.optim.lr, not both")
        values["lr"] = str(lr)
    return merge(optim, values)


class TokenIdsDecoder:
    """Decode synthetic IDs, or skip tokenizer downloads when sample logging is disabled."""

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        """Render token IDs; OPD uses token log probabilities rather than this text."""
        del skip_special_tokens
        return " ".join(map(str, token_ids))


def _text_decoder(identifier: str | None) -> RewardTokenizer:
    from tokenizers import Tokenizer

    if identifier is None:
        raise OLMoConfigurationError("rollout text logging requires a tokenizer identifier")
    path = Path(identifier)
    if path.is_dir():
        return Tokenizer.from_file(str(path / "tokenizer.json"))
    if path.is_file():
        return Tokenizer.from_file(str(path))
    return Tokenizer.from_pretrained(identifier)


def _checkpoint_config(path: str) -> tuple[str, TransformerConfig, TokenizerConfig]:
    if not any(file_exists(join_path(path, p)) for p in (".metadata", "model_and_optim/.metadata")):
        path = Checkpointer.latest_checkpoint(path)
    config = load_experiment_config_from_checkpoint(path)
    return (
        path,
        TransformerConfig.from_dict(config["model"]),
        TokenizerConfig.from_dict(config["dataset"]["tokenizer"]),
    )


def _load_model(
    path: str,
    config: TransformerConfig,
    generation: GenerationConfig,
    device: torch.device,
    work_dir: Path,
    dtype: DType,
    backend: AttentionBackendName,
    *,
    role: str = "model",
) -> Transformer:
    def override(c):
        if hasattr(c, "dtype"):
            c.dtype = dtype
        mixer = getattr(c, "sequence_mixer", None) or getattr(c, "attention", None) or c
        if hasattr(mixer, "backend"):
            mixer.backend = backend

    config.apply(override)
    log.info(
        "Preparing %s model storage before checkpoint restore; initial weights will be replaced",
        role,
    )
    module = TransformerGenerationModule(
        config.build(init_device="meta"), generation, device=device
    )
    log.info("Loading %s weights from %s", role, path)
    module.load_checkpoint(path, work_dir=work_dir)
    log.info("Loaded %s checkpoint weights from %s", role, path)
    return module.model


def main(argv: list[str] | None = None):
    """Run single-device OPD, with checkpoint metadata supplying model/tokenizer configs."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--smoke-test", action="store_true", help="Tiny CPU run, no downloads")
    parser.add_argument("--student", help="Student checkpoint or run folder")
    parser.add_argument("--teacher", help="Frozen teacher checkpoint or run folder")
    parser.add_argument("--data-root", help="Root path/URL of the tokenized datamix")
    parser.add_argument("--data-mix", default="dclm_edu_1b")
    parser.add_argument(
        "--override-data-roots", action="store_true", help="Use data-root for all mix sources"
    )
    parser.add_argument("--save-folder", default="./opd-run")
    parser.add_argument("--work-dir", default="./opd-work", help="Local scratch directory")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--dtype",
        choices=["auto", "float32", "bfloat16"],
        default="auto",
        help="Computation/teacher dtype; student weights and optimizer state stay FP32",
    )
    parser.add_argument("--opd-loss", choices=list(OPDLoss), default=OPDLoss.forward_kl)
    parser.add_argument(
        "--anchor-ce-coef",
        type=float,
        default=0.0,
        help="Per-token corpus-prompt CE anchor weight (default: 0, disabled)",
    )
    parser.add_argument(
        "--anchor-kl-coef",
        type=float,
        default=0.0,
        help="Per-token corpus-prompt teacher forward-KL anchor weight (default: 0, disabled)",
    )
    parser.add_argument("--attention-backend", choices=list(AttentionBackendName), default="torch")
    parser.add_argument("--steps", type=int, help="Total optimizer steps (default: 100; smoke: 4)")
    parser.add_argument("--batch-size", type=int, help="Prompts per update (default: 8; smoke: 2)")
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=8,
        help="Completions decoded together (default: 8)",
    )
    parser.add_argument(
        "--no-kv-cache",
        action="store_true",
        help="Disable cached decoding for unsupported model architectures",
    )
    parser.add_argument(
        "--sequence-length", type=int, help="Context/window length (default: 2048; smoke: 16)"
    )
    parser.add_argument(
        "--max-new-tokens", type=int, help="Completion budget (default: 256; smoke: 8)"
    )
    parser.add_argument(
        "--min-prompt-length", type=int, help="Minimum cutoff (default: 32; smoke: 1)"
    )
    parser.add_argument(
        "--max-prompt-length",
        type=int,
        help="Maximum cutoff (default: context minus completion budget)",
    )
    parser.add_argument(
        "--lr", type=float, help="Shorthand for --train_module.optim.lr (default: 0.02)"
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Enable W&B (default project: olmo-opd)"
    )
    parser.add_argument("--wandb-project", help="W&B project; providing this enables logging")
    parser.add_argument("--wandb-entity", help="W&B user or team")
    parser.add_argument("--wandb-name", help="W&B run name")
    parser.add_argument("--wandb-group", help="W&B run group")
    parser.add_argument(
        "--log-rollouts-every",
        type=int,
        default=10,
        help="Print/log rollouts at step 1 and every N steps; 0 disables (default: 10)",
    )
    parser.add_argument(
        "--log-rollout-samples",
        type=int,
        default=2,
        help="Completions per rollout snapshot; 0 disables (default: 2)",
    )
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args, overrides = parser.parse_known_args(argv)
    try:
        optim_config = _optimizer_config(args.lr, overrides)
    except (ValueError, TypeError, KeyError, OLMoConfigurationError) as exc:
        parser.error(str(exc))
    args.optim_overrides = overrides
    if min(args.log_rollouts_every, args.log_rollout_samples) < 0:
        parser.error("rollout logging limits must be nonnegative")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("OPD currently supports one process/device; run without torchrun")
    if args.smoke_test and (args.student or args.teacher or args.data_root):
        parser.error("--smoke-test supplies its own models and data")
    if not args.smoke_test and not all((args.student, args.teacher, args.data_root)):
        parser.error("provide --student, --teacher, and --data-root, or use --smoke-test")
    for name, normal, smoke in (
        ("steps", 100, 4),
        ("batch_size", 8, 2),
        ("sequence_length", 2048, 16),
        ("max_new_tokens", 256, 8),
        ("min_prompt_length", 32, 1),
    ):
        if getattr(args, name) is None:
            setattr(args, name, smoke if args.smoke_test else normal)
    if args.max_prompt_length is None:
        args.max_prompt_length = args.sequence_length - args.max_new_tokens
    if not 1 <= args.min_prompt_length <= args.max_prompt_length < args.sequence_length:
        parser.error("require 1 <= min-prompt-length <= max-prompt-length < sequence-length")
    if (
        args.max_new_tokens < 1
        or args.max_prompt_length + args.max_new_tokens > args.sequence_length
    ):
        parser.error("prompt plus completion budget must fit in sequence-length")
    if (
        min(
            args.steps,
            args.batch_size,
            args.microbatch_size,
            args.generation_batch_size,
            args.save_every,
        )
        < 1
    ):
        parser.error("steps, batch sizes, and save-every must be positive")

    if args.device == "auto":
        # A smoke test is small enough to want the CPU, and running it there keeps it
        # usable on a machine that has no accelerator at all.
        device = torch.device("cpu") if args.smoke_test else get_default_device()
    else:
        device = torch.device(args.device)

    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = "bfloat16" if resolve(device).supports_reduced_precision else "float32"
    dtype = DType(dtype_name)
    prepare_training_environment(backend=None, seed=args.seed)
    log.info("OPD optimizer: %s", optim_config.as_config_dict())
    torch.set_default_device(device)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        tokenizer = TokenizerConfig(vocab_size=32, eos_token_id=1, pad_token_id=0)
        student_config = TransformerConfig.llama_like(
            d_model=32,
            vocab_size=32,
            n_layers=1,
            n_heads=2,
            feed_forward=FeedForwardConfig(hidden_size=64, bias=False),
        )
        teacher_config = student_config.replace(n_layers=2, init_seed=args.seed + 1)
    else:
        args.student, student_config, tokenizer = _checkpoint_config(args.student)
        args.teacher, teacher_config, teacher_tokenizer = _checkpoint_config(args.teacher)
        if tokenizer != teacher_tokenizer or tokenizer.identifier is None:
            raise OLMoConfigurationError(
                "teacher/student need identical tokenizer metadata, including identifier"
            )
    generation = GenerationConfig(
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=args.max_new_tokens,
        temperature=1.0,
        use_cache=not args.no_kv_cache,
    )
    if args.smoke_test:
        student = student_config.build(init_device="meta")
        teacher = teacher_config.build(init_device="meta")
        teacher.init_weights(device=device, max_seq_len=args.sequence_length)
        tokens = InMemoryTokenSource(
            [2 + i % 30 for i in range(args.sequence_length * args.batch_size * 8)],
            work_dir=work_dir,
        )
        source = ConcatAndChunkInstanceSource(
            tokens, sequence_length=args.sequence_length, work_dir=work_dir
        )
        native_loader = ComposableDataLoaderConfig(
            tokenizer=tokenizer,
            global_batch_size=args.batch_size * args.sequence_length,
            seed=args.seed,
            num_workers=0,
            num_threads=0,
            target_device_type="cpu",
            display_source_visualization=False,
        ).build(source, work_dir=work_dir)
        loader = RandomPrefixDataLoader(
            native_loader,
            sequence_length=args.sequence_length,
            min_prompt_length=args.min_prompt_length,
            max_prompt_length=args.max_prompt_length,
            seed=args.seed,
            eos_token_id=tokenizer.eos_token_id,
        )
    else:
        student = _load_model(
            args.student,
            student_config,
            generation,
            device,
            work_dir,
            DType.float32,
            AttentionBackendName(args.attention_backend),
            role="student",
        )
        teacher = _load_model(
            args.teacher,
            teacher_config,
            generation,
            device,
            work_dir,
            dtype,
            AttentionBackendName(args.attention_backend),
            role="teacher",
        )
        data_mix = DATA_MIXES[args.data_mix]
        data_dir = predownload_data(
            data_mix,
            args.data_root,
            # pyrefly: ignore [bad-argument-type]
            tokenizer.identifier,
            args.work_dir,
        )
        loader = RandomPrefixDataLoaderConfig.from_data_mix(
            data_mix,
            tokenizer=tokenizer,
            mix_base_dir=data_dir,
            mix_override_roots=True,
            sequence_length=args.sequence_length,
            global_batch_size=args.batch_size,
            min_prompt_length=args.min_prompt_length,
            max_prompt_length=args.max_prompt_length,
            seed=args.seed,
            num_workers=args.num_workers,
        ).build(work_dir=work_dir)

    module_config = OPDTrainModuleConfig(
        optim=optim_config,
        generation=generation,
        microbatch_size=args.microbatch_size,
        generation_batch_size=args.generation_batch_size,
        max_sequence_length=args.sequence_length,
        autocast_precision=dtype if dtype != DType.float32 else None,
        loss=OPDLoss(args.opd_loss),
        anchor_ce_coef=args.anchor_ce_coef,
        anchor_kl_coef=args.anchor_kl_coef,
    )
    decoder = (
        _text_decoder(tokenizer.identifier)
        if not args.smoke_test and args.log_rollouts_every and args.log_rollout_samples
        else TokenIdsDecoder()
    )
    module = module_config.build(student, tokenizer=decoder, teacher_model=teacher, device=device)
    config_saver = ConfigSaverCallback(save_data_paths=False)
    wandb = WandBCallback(
        enabled=args.wandb or args.wandb_project is not None,
        project=args.wandb_project or "olmo-opd",
        entity=args.wandb_entity,
        name=args.wandb_name,
        group=args.wandb_group,
    )
    trainer = RLTrainerConfig(
        save_folder=args.save_folder,
        work_dir=str(work_dir),
        device=str(device),
        rollout_prompt_batch_size=args.batch_size,
        updates_per_rollout=1,
        max_duration=Duration.steps(args.steps),
        no_evals=True,
        callbacks={
            "checkpointer": CheckpointerCallback(
                save_interval=args.save_every, pre_train_checkpoint=False, save_async=False
            ),
            "config_saver": config_saver,
            "wandb": wandb,
            "rollout_logger": RolloutLoggerCallback(
                interval=args.log_rollouts_every, num_samples=args.log_rollout_samples
            ),
        },
    ).build(module, loader)
    config_saver.config = {
        "model": student_config.as_config_dict(),
        "dataset": {"tokenizer": tokenizer.as_config_dict()},
        "teacher_model": teacher_config.as_config_dict(),
        "train_module": module_config.as_config_dict(),
        "opd_example": vars(args),
    }
    log.info(
        "OPD loss=%s; student parameters/optimizer=FP32, computation=%s, teacher=%s",
        args.opd_loss,
        dtype,
        next(teacher.parameters()).dtype,
    )
    log.info(
        "OPD on %s: %d prompts/update, prefixes %d–%d, up to %d new tokens, %d steps",
        device,
        args.batch_size,
        args.min_prompt_length,
        args.max_prompt_length,
        args.max_new_tokens,
        args.steps,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
