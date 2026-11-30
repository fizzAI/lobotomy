"""Offline preference optimization of a native lobotomy checkpoint.

The dataset is read as a stream and each pair is tokenized when its batch is built, so
no tokenized copy of the corpus is written. Pairs are compared only through the language
model's own log probabilities, which means the objective needs nothing from the model
beyond a forward pass with labels.

The reference model, where the objective uses one, is a frozen copy of the starting
checkpoint kept on the same device. That doubles weight memory and adds one forward pass
per completion per step, which is the price of not having to cache reference scores
against a corpus that may be re-shuffled or re-tokenized between runs.

Runs are single-device. There is no sharding, no data-parallel split, and no mid-run
resumption; a run either finishes or is repeated.
"""

import argparse
import itertools
import logging
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from lobotomy.cli.checkpoint import Checkpointer
from lobotomy.cli.standalone import (
    LoadedModel,
    MetricsLogger,
    TrainingPhase,
    apply_memory_options,
    copy_for_reference,
    cuda_memory_metrics,
    estimated_steps,
    grad_norm,
    load_model_from_checkpoint,
    require_progress,
    save_checkpoint,
    scheduled_learning_rate,
    source_groups,
)
from lobotomy.config.command_line import (
    assignments,
    float_above,
    float_at_least,
    int_at_least,
)
from lobotomy.io import join_path
from lobotomy.modeling.nn.lm_head import LMOutputWithLoss
from lobotomy.modeling.nn.transformer import Transformer
from lobotomy.preference.data import resolve_split, split_names, stream_splits
from lobotomy.preference.formatting import PaddedBranch, PairCollator, PreferenceBatch
from lobotomy.preference.objectives import (
    METRIC_NAMES,
    Logprobs,
    Objective,
    ObjectiveName,
    ObjectiveSettings,
    build_objective,
    metric_name,
    preference_metrics,
)
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.environment import prepare_cli_environment

log = logging.getLogger(__name__)


def response_logprobs(model: Transformer, branch: PaddedBranch) -> torch.Tensor:
    """Sum of the log probabilities the model assigns to each row's completion.

    Labels outside the completion are ``-100``, which the language-model head skips, so
    the per-token losses sum to exactly the completion's log probability. Passing
    ``compute_mtp=False`` keeps multi-token-prediction heads out of the loss.
    """
    output = model(
        branch.input_ids,
        labels=branch.labels,
        loss_reduction="none",
        compute_mtp=False,
    )
    assert isinstance(output, LMOutputWithLoss)
    return -output.loss.sum(dim=-1)


def logprobs_for(
    model: Transformer, batch: PreferenceBatch, reference: Transformer | None
) -> Logprobs:
    """What the policy, and the reference when there is one, assigns to both completions."""
    chosen = response_logprobs(model, batch.chosen)
    rejected = response_logprobs(model, batch.rejected)
    reference_chosen = reference_rejected = None
    if reference is not None:
        with torch.no_grad():
            reference_chosen = response_logprobs(reference, batch.chosen)
            reference_rejected = response_logprobs(reference, batch.rejected)
    return Logprobs(
        chosen=chosen,
        rejected=rejected,
        chosen_lengths=batch.chosen.response_lengths,
        rejected_lengths=batch.rejected.response_lengths,
        reference_chosen=reference_chosen,
        reference_rejected=reference_rejected,
    )


def has_examples(batch: PreferenceBatch) -> bool:
    """Whether collation left any usable pair in the microbatch."""
    return batch.size > 0


def learning_rate_for_step(args: argparse.Namespace, step: int, horizon: int | None) -> float:
    """Learning rate for a 1-based step, or the constant rate when ``horizon`` is None.

    ``horizon`` is the number of steps the schedule decays over, which is the number of
    steps the run expects to take rather than anything the caller passed as a cap.
    """
    if horizon is None:
        return args.learning_rate
    return scheduled_learning_rate(step, args.learning_rate, args.warmup_steps, horizon)


def planned_steps(args: argparse.Namespace, per_pass: int | None) -> int | None:
    """Steps the run expects to take, from one pass over the data and ``--epochs``.

    ``--steps`` still caps the run, but the estimate is per pass, so the cap is applied
    after multiplying by the epoch count rather than before.

    :param per_pass: Estimated steps in one pass, or ``None`` when the dataset does not
        publish row counts.
    """
    if per_pass is None:
        return args.steps
    planned = per_pass * args.epochs
    return planned if args.steps is None else min(planned, args.steps)


@dataclass
class TrainingSetup:
    """Everything the training loop needs, assembled once in :func:`main`."""

    args: argparse.Namespace
    policy: LoadedModel
    reference: Transformer | None
    objective: Objective
    device: torch.device
    total_steps: int | None
    split: str | None
    """Training split, or None to read every split the dataset publishes."""
    horizon: int | None
    """Steps ``--lr-schedule`` decays over, or None for a constant rate."""
    collate: PairCollator
    evaluation: list[PreferenceBatch]
    config: dict[str, Any]


def evaluate(setup: TrainingSetup, model: Transformer) -> dict[str, float]:
    """How often, and by how much, the policy prefers the chosen completion.

    The same quantities the training loop reports, averaged over held-out pairs, so a run
    read per token in training is read per token here rather than on a scale that mixes
    in the length of the completions. The reference is not scored: none of these
    quantities is relative to it.
    """
    rows = sum(batch.size for batch in setup.evaluation)
    if rows == 0:
        return {}
    totals: dict[str, float] = {}
    with torch.no_grad():
        for held_out in setup.evaluation:
            batch = held_out.to(setup.device)
            logprobs = logprobs_for(model, batch, None)
            if setup.args.average_log_prob:
                logprobs = logprobs.averaged()
            for key, value in preference_metrics(logprobs).items():
                totals[key] = totals.get(key, 0.0) + float(value) * batch.size
    return {metric_name(key, "eval"): value / rows for key, value in totals.items()}


def training_groups(setup: TrainingSetup) -> Iterator[tuple[int, list[PreferenceBatch]]]:
    """Microbatch groups for every epoch, labelled with the epoch they belong to.

    Each epoch reads the same split selection again with a different shuffle seed, so a
    second pass does not replay the first pass in the same order.
    """
    args = setup.args
    for epoch in range(1, args.epochs + 1):
        log.info("Starting epoch %d of %d", epoch, args.epochs)
        sources = stream_splits(
            args.dataset,
            config=args.dataset_config,
            split=setup.split,
            seed=args.seed + epoch,
            shuffle_buffer=args.shuffle_buffer,
        )
        for group in source_groups(
            sources,
            args.batch_size,
            args.gradient_accumulation_steps,
            args.seed + epoch,
            setup.collate,
            keep=has_examples,
        ):
            yield epoch, group


def train(setup: TrainingSetup) -> None:
    args = setup.args
    model = setup.policy.model
    reference = setup.reference
    device = setup.device

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    # Score in eval mode for the whole run. Every objective here is a function of log
    # probabilities, and a checkpoint can carry dropout: in train mode the policy's
    # forward pass would be stochastic while the reference's is not, so the objective
    # would partly measure the dropout mask, and the reward it reads would be a
    # different number from the reward it optimizes.
    model.eval()
    completed = 0
    metrics = MetricsLogger(
        args,
        setup.config,
        loss_name=f"train/{setup.objective.label} loss",
        metric_names=METRIC_NAMES,
        total_steps=setup.total_steps,
    )
    metrics.start()
    phase = TrainingPhase()
    batch_shapes = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        groups = training_groups(setup)
        if args.steps is not None:
            groups = itertools.islice(groups, args.steps)
        phase.current = "loading data"
        for epoch, group in groups:
            metrics.trainer.epoch = epoch
            optimizer.zero_grad(set_to_none=True)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate_for_step(args, completed + 1, setup.horizon)
            pair_count = sum(batch.size for batch in group)
            step_metrics: dict[str, torch.Tensor] = {}
            for microbatch in group:
                batch = microbatch.to(device)
                batch_shapes = {"input_ids": tuple(batch.chosen.input_ids.shape)}
                context = (
                    torch.autocast(device.type, dtype=torch.bfloat16)
                    if args.autocast
                    else nullcontext()
                )
                with phase("forward"), context:
                    logprobs = logprobs_for(model, batch, reference)
                with phase("loss"):
                    loss, batch_metrics = setup.objective.loss(logprobs)
                    batch_metrics["loss"] = loss.detach()
                    weight = batch.size / pair_count
                    weighted_loss = loss * weight
                with phase("backward"):
                    weighted_loss.backward()
                for name, value in batch_metrics.items():
                    step_metrics[name] = step_metrics.get(name, 0) + value * weight
            with phase("gradient norm"):
                step_metrics["grad_norm"] = grad_norm(model.parameters()).detach()
            with phase("optimizer step"):
                optimizer.step()
            completed += 1
            evaluation = {}
            if args.eval_interval and setup.evaluation and completed % args.eval_interval == 0:
                with phase("evaluation"):
                    evaluation = evaluate(setup, model)
            if args.checkpoint_interval and completed % args.checkpoint_interval == 0:
                with phase("checkpoint save"):
                    checkpoint_dir = args.checkpoint_dir or join_path(args.output, "checkpoints")
                    save_checkpoint(
                        join_path(checkpoint_dir, Checkpointer.checkpoint_dirname(completed)),
                        model,
                        setup.config,
                    )
            if evaluation or args.wandb or completed == 1 or completed % args.log_interval == 0:
                memory = cuda_memory_metrics(device)
                metrics.log(
                    completed, step_metrics, optimizer.param_groups[0]["lr"], memory, evaluation
                )
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
            phase.current = "loading data"
        require_progress(completed, dropped_message(setup))
        save_checkpoint(args.output, model, setup.config)
        if args.steps is None or completed < args.steps:
            log.info("Dataset exhausted after %d steps", completed)
        if setup.horizon is not None and completed < setup.horizon:
            log.warning(
                "The cosine schedule planned %d steps and the data ran out at %d, so the "
                "learning rate did not finish decaying; raise --epochs or lower --steps",
                setup.horizon,
                completed,
            )
    except BaseException as exc:
        log.exception("Preference training failed at optimizer step %d", completed + 1)
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            log.exception(
                "CUDA out of memory after %d completed optimizer steps during %s; "
                "batch shapes=%s; memory=%s",
                completed,
                phase.current,
                batch_shapes,
                cuda_memory_metrics(device),
            )
        metrics.close(exc)
        raise
    else:
        metrics.close()
        if setup.collate.dropped:
            log.warning(
                "Dropped %d rows that were not usable preference pairs",
                setup.collate.dropped,
            )


def dropped_message(setup: TrainingSetup) -> str:
    """Explain an empty run in terms of the two things that produce one."""
    return (
        "Dataset did not provide a usable batch; "
        f"{setup.collate.dropped} rows were dropped as unusable preference pairs"
    )


def load_reference(
    args: argparse.Namespace, policy: LoadedModel, device: torch.device
) -> Transformer:
    """The frozen model the objective compares against, on the same device."""
    if args.reference_checkpoint:
        loaded = load_model_from_checkpoint(args.reference_checkpoint, {}, device)
        log.info("Using %s as the reference model", args.reference_checkpoint)
        return loaded.model.eval().requires_grad_(False)
    log.info("Using a frozen copy of the checkpoint as the reference model")
    return copy_for_reference(policy.model, device)


def load_evaluation(args: argparse.Namespace, collate: PairCollator) -> list[PreferenceBatch]:
    """A fixed held-out sample, tokenized once and reused at every evaluation."""
    if not args.eval_split:
        return []
    sources = stream_splits(
        args.dataset,
        config=args.dataset_config,
        split=args.eval_split,
        seed=args.seed,
        shuffle_buffer=args.shuffle_buffer,
    )
    rows = list(itertools.islice(sources[args.eval_split], args.eval_examples))
    batches = []
    for start in range(0, len(rows), args.eval_batch_size):
        batch = collate(rows[start : start + args.eval_batch_size])
        if batch.size:
            batches.append(batch)
    log.info("Evaluating on %d held-out pairs", sum(batch.size for batch in batches))
    return batches


def parse_arguments(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Optimize a lobotomy checkpoint on paired preference data",
        epilog="Override native model settings with --model.field=value, as in Fizz.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "checkpoint", help="lobotomy checkpoint directory (local path or supported URL)"
    )
    parser.add_argument("output", help="Directory for the optimized native checkpoint")
    parser.add_argument(
        "--dataset",
        required=True,
        help="Hugging Face dataset to stream, or a local dataset directory",
    )
    parser.add_argument("--dataset-config", help="Dataset configuration name")
    parser.add_argument("--split", default=None, help="Dataset split (default: all splits)")
    parser.add_argument("--eval-split", help="Held-out split to score every --eval-interval")
    parser.add_argument(
        "--eval-interval",
        type=int_at_least(1, "must be positive"),
        help="Score the held-out split every N steps (requires --eval-split)",
    )
    parser.add_argument(
        "--eval-examples",
        type=int_at_least(1, "must be positive"),
        default=256,
        help="Held-out pairs scored at each evaluation (default: 256)",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int_at_least(1, "must be positive"),
        default=8,
        help="Pairs per evaluation batch (default: 8)",
    )
    parser.add_argument(
        "--objective",
        choices=tuple(ObjectiveName),
        default=ObjectiveName.dpo.value,
        help="Preference objective (default: dpo)",
    )
    parser.add_argument(
        "--beta",
        type=float_above(0.0, "must be positive"),
        default=0.1,
        help="Strength of the preference term (default: 0.1)",
    )
    parser.add_argument(
        "--kl-weight",
        type=float_at_least(0.0, "must be nonnegative"),
        default=0.0,
        help="Charge for moving away from the reference: the squared per-token log ratio, "
        "weighted by this (default: 0, off)",
    )
    parser.add_argument(
        "--average-log-prob",
        action="store_true",
        help="Compare per-token mean log probabilities instead of sums, so a longer "
        "completion does not dominate its pair or its batch",
    )
    parser.add_argument(
        "--simpo-margin",
        type=float_at_least(0.0, "must be nonnegative"),
        default=1.0,
        help="SimPO's target normalized-logprob margin (default: 1.0)",
    )
    parser.add_argument(
        "--orpo-weight",
        type=float_at_least(0.0, "must be nonnegative"),
        default=0.1,
        help="Weight of ORPO's odds-ratio term relative to its SFT term (default: 0.1)",
    )
    parser.add_argument(
        "--reference-checkpoint",
        help="Frozen checkpoint to compare against "
        "(default: a copy of the checkpoint being trained)",
    )
    parser.add_argument(
        "--max-length",
        type=int_at_least(2, "must be at least 2"),
        default=1024,
        help="Tokens per conversation, prompt and completion together (default: 1024)",
    )
    parser.add_argument(
        "--pad-to-multiple-of",
        type=int_at_least(1, "must be positive"),
        default=64,
        help="Round padded microbatch lengths up to this multiple (default: 64; use 1 to disable)",
    )
    parser.add_argument(
        "--batch-size",
        type=int_at_least(1, "must be positive"),
        default=8,
        help="Pairs per microbatch (default: 8)",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int_at_least(1, "must be positive"),
        default=1,
        help="Microbatches per optimizer step (default: 1)",
    )
    parser.add_argument(
        "--epochs",
        type=int_at_least(1, "must be positive"),
        default=1,
        help="Passes over the data, reshuffled between passes (default: 1)",
    )
    parser.add_argument(
        "--steps",
        type=int_at_least(1, "must be positive"),
        default=None,
        help="Maximum steps (default: one pass per --epochs)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float_above(0.0, "must be positive"),
        default=5e-7,
        help="Peak learning rate (default: 5e-7)",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default="constant",
        help="Learning rate over --steps (default: constant)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int_at_least(0, "must be nonnegative"),
        default=0,
        help="Linear warmup steps for the cosine schedule (default: 0)",
    )
    parser.add_argument("--shuffle-buffer", type=int_at_least(1, "must be positive"), default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument(
        "--activation-checkpointing",
        choices=("full", "selected_blocks", "selected_ops", "budget"),
    )
    parser.add_argument("--checkpoint-block-interval", type=int)
    parser.add_argument("--activation-memory-budget", type=float)
    parser.add_argument("--autocast", choices=("bfloat16",))
    parser.add_argument("--log-interval", type=int_at_least(1, "must be positive"), default=10)
    parser.add_argument(
        "--checkpoint-interval",
        type=int_at_least(1, "must be positive"),
        help="Save model weights every N steps",
    )
    parser.add_argument(
        "--checkpoint-dir",
        help="Local path or URL for periodic checkpoints (default: OUTPUT/checkpoints)",
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Enable W&B logging (requires the wandb extra)"
    )
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group")
    args, overrides = parser.parse_known_args(argv)

    try:
        values = assignments(overrides)
    except ValueError as exc:
        parser.error(str(exc))
    if any(not key.startswith("model.") for key in values):
        parser.error("Only --model.* dotted overrides are supported")
    if args.checkpoint_dir and args.checkpoint_interval is None:
        parser.error("--checkpoint-dir requires --checkpoint-interval")
    if args.activation_checkpointing == "budget" and not args.compile_model:
        parser.error("budget activation checkpointing requires --compile-model")
    if args.lr_schedule == "cosine" and args.steps is not None and args.warmup_steps >= args.steps:
        parser.error("warmup steps must be fewer than --steps")
    if args.eval_interval and not args.eval_split:
        parser.error("--eval-interval needs --eval-split to score")
    return args, values


def plan_training_split(args: argparse.Namespace) -> str | None:
    """The split this run trains on, kept strictly apart from the evaluation split.

    Training every split is only safe when a dataset's splits are all training data, so
    the default is the ``train`` split. Scoring the same rows the policy trains on would
    report memorization as progress, so that configuration is refused rather than left
    to produce a good-looking curve.

    :raises SystemExit: If the split is unknown, or is also the evaluation split.
    """
    available = split_names(args.dataset, config=args.dataset_config)
    try:
        split = resolve_split(args.split, available)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    training = (split,) if split is not None else available
    if args.eval_split is not None and args.eval_split in training:
        raise SystemExit(
            f"the evaluation split {args.eval_split!r} is also being trained on; pass "
            "--split or --eval-split to separate them"
        )
    log.info("Training on %s", split if split is not None else "every published split")
    return split


def schedule_horizon(args: argparse.Namespace, total_steps: int | None) -> int | None:
    """Steps a cosine schedule decays over, or None for a constant learning rate.

    The parser cannot check this, because the horizon depends on the dataset's row
    counts and on ``--epochs``. Returning the horizon rather than only validating it
    keeps the schedule's total from having to be re-derived, or re-trusted, later.

    :raises SystemExit: If a cosine schedule has nowhere to decay to.
    """
    if args.lr_schedule != "cosine":
        return None
    if total_steps is None:
        raise SystemExit(
            "--lr-schedule cosine needs a step horizon: pass --steps, or point --dataset at "
            "a dataset that publishes row counts"
        )
    if args.warmup_steps >= total_steps:
        raise SystemExit(
            f"--warmup-steps ({args.warmup_steps}) must be fewer than the {total_steps} steps "
            "this run plans"
        )
    return total_steps


def main() -> None:
    args, values = parse_arguments()
    prepare_cli_environment()
    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device else get_default_device()
    # The run's data and length are decided before the model is read, so that a
    # misconfigured run fails fast rather than after loading a checkpoint.
    split = plan_training_split(args)
    per_pass = estimated_steps(
        args.dataset,
        split,
        args.batch_size,
        None,
        args.gradient_accumulation_steps,
        config=args.dataset_config,
    )
    total_steps = planned_steps(args, per_pass)
    horizon = schedule_horizon(args, total_steps)
    log.info(
        "Estimated total steps: %s across %d epoch(s), before dropping unusable pairs",
        total_steps if total_steps is not None else "unknown",
        args.epochs,
    )
    policy = load_model_from_checkpoint(args.checkpoint, values, device)
    objective = build_objective(
        ObjectiveName(args.objective),
        ObjectiveSettings(
            beta=args.beta,
            average_log_prob=args.average_log_prob,
            kl_weight=args.kl_weight,
            margin=args.simpo_margin,
            sft_weight=args.orpo_weight,
        ),
    )
    # The reference is copied before the policy is compiled or activation-checkpointed,
    # so the copy is a plain model rather than a wrapped one.
    reference = load_reference(args, policy, device) if objective.needs_reference else None
    apply_memory_options(
        policy.model,
        activation_checkpointing=args.activation_checkpointing,
        block_interval=args.checkpoint_block_interval,
        memory_budget=args.activation_memory_budget,
        compile_model=args.compile_model,
        compile_mode=args.compile_mode,
    )
    collate = PairCollator(
        tokenizer=policy.tokenizer,
        max_length=args.max_length,
        pad_token_id=policy.tokenizer_config.pad_token_id,
        pad_to_multiple_of=args.pad_to_multiple_of,
    )
    train(
        TrainingSetup(
            args=args,
            policy=policy,
            reference=reference,
            objective=objective,
            device=device,
            total_steps=total_steps,
            split=split,
            horizon=horizon,
            collate=collate,
            evaluation=load_evaluation(args, collate),
            config={
                "model": policy.config["model"],
                "dataset": policy.config["dataset"],
                "training": vars(args),
            },
        )
    )


if __name__ == "__main__":
    main()
