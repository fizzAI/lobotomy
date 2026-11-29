import argparse
import itertools
import logging
import math
import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lobotomy.cli.checkpoint import Checkpointer
from lobotomy.cli.standalone import (
    LoadedModel,
    MetricsLogger,
    TrainingPhase,
    apply_memory_options,
    cuda_memory_metrics,
    default_cache_dir,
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
    float_below,
    int_at_least,
)
from lobotomy.embedding.evaluation import (
    load_retrieval_task,
    load_sts_pairs,
    nanobeir_ndcg,
    selected_tasks,
    sts_spearman,
)
from lobotomy.io import is_url, join_path
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.environment import prepare_cli_environment
from lobotomy.runtime.tensor import move_to_device

log = logging.getLogger(__name__)


# ``datasets``, ``huggingface_hub``, and ``transformers`` are imported where they are used
# below: they cost seconds to import and only the paths that need them should pay that.


def tokenize_texts(tokenizer, tokenizer_config, texts, max_length, pad_to_multiple_of=1):
    """One padded batch of token IDs, one EOS per text, and each text's own length."""
    encoded = [
        [
            *tokenizer.encode(text, add_special_tokens=False)[: max_length - 1],
            tokenizer_config.eos_token_id,
        ]
        for text in texts
    ]
    length = max(map(len, encoded))
    length = min(
        max_length, ((length + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    )
    return {
        "input_ids": torch.tensor(
            [ids + [tokenizer_config.pad_token_id] * (length - len(ids)) for ids in encoded]
        ),
        "lengths": torch.tensor([len(ids) for ids in encoded]),
    }


def embed(model, batch):
    hidden = model(batch["input_ids"], return_hidden_states=True)
    hidden = hidden[torch.arange(hidden.shape[0], device=hidden.device), batch["lengths"] - 1]
    return F.normalize(hidden.float(), dim=-1)


def contrast_logits(queries, documents, temperature, hard_negatives=None):
    """Similarity of each query to its positive document and to every candidate negative."""
    if hard_negatives is not None:
        documents = torch.cat((documents, hard_negatives), dim=0)
    return queries @ documents.T / temperature


def negative_contrasts(logits):
    """Each query's negative scores minus its positive score.

    Row ``i`` holds query ``i``, whose positive document is column ``i`` and whose
    remaining columns are negatives. The positive column is removed from the row
    because its contrast is zero by construction.
    """
    positives = logits.diagonal().unsqueeze(-1)
    diagonal = torch.eye(*logits.shape, dtype=torch.bool, device=logits.device)
    return logits.masked_fill(diagonal, -torch.inf) - positives


def log_contrast_sum(logits):
    """Log total exponential weight assigned to each query's negatives.

    Subtracting the positive score inside the exponent keeps the large, nearly equal
    positive terms of ``logits`` out of the result, instead of cancelling them after
    the fact as ``F.cross_entropy`` does.
    """
    return torch.logsumexp(negative_contrasts(logits), dim=-1)


def info_nce_loss(logits):
    """Cross-entropy of each query against its positive and its negatives."""
    return F.softplus(log_contrast_sum(logits)).mean()


def flat_nce_loss(logits):
    """FlatNCE (Chen et al., 2021), InfoNCE without the positive sample in the normalizer.

    The paper writes the objective as ``exp(clogits - detach(clogits))``, which is always
    one and whose gradient is exactly that of ``clogits``. Returning ``clogits`` gives the
    same gradients while keeping a value that tracks training progress.
    """
    return log_contrast_sum(logits).mean()


@torch.no_grad()
def effective_sample_size(logits):
    """How evenly a query's negatives share the gradient, in ``[1 / negatives, 1]``.

    Weights are the softmax over negative contrasts, so the value approaches
    ``1 / negatives`` when one negative dominates and one when all are weighted equally.
    """
    weights = torch.softmax(negative_contrasts(logits), dim=-1)
    negatives = logits.shape[-1] - 1  # every row masks out its own positive
    return (1 / (negatives * weights.square().sum(dim=-1))).mean()


CONTRASTIVE_LOSSES = {
    "infonce": ("InfoNCE", info_nce_loss),
    "flatnce": ("FlatNCE", flat_nce_loss),
}

DIAGNOSTIC_METRICS = {
    "ess": "train/ESS",
    "cosine": "train/mean cosine similarity",
    "svr": "train/SVR loss",
    "dimensionality": "train/effective dimensionality",
}


def effective_dimensionality(singular):
    """How many directions the batch's spectrum actually spreads over.

    The exponential of the entropy of the squared singular values, which is one when a
    single direction carries everything and rises toward the number of singular values
    as the spectrum flattens.
    """
    weights = singular.square()
    weights = weights / weights.sum()
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum()
    return float(entropy.exp())


def singular_value_loss(singular, rows, width, leakage=0.0, directions=0):
    """Hinge the batch's singular values up to a floor, SVR from Li et al., 2026.

    Rows of the batch matrix are normalized, so its squared singular values always sum to
    ``rows`` and the spectrum can only be redistributed, never grown. The floor is the
    share of that mass left once ``leakage`` may stay concentrated, divided over
    ``directions``, or over the embedding ``width`` when it is left at zero. Values above
    the floor are untouched, so weak directions are pushed up without flattening strong
    ones.

    The paper assumes more rows than embedding dimensions, which is what puts the margin
    well below the spectrum. Below that only ``min(rows, width)`` singular values exist,
    so the top-N form is the one with teeth, and a full-spectrum margin becomes small
    enough to leave every derivative at zero.
    """
    if directions:
        active = min(directions, len(singular))
        margin = math.sqrt(rows * (1 - leakage) / active)
        return F.relu(margin - singular[:active]).square().mean()
    margin = math.sqrt(rows * (1 - leakage) / width)
    spectrum = torch.cat((singular, singular.new_zeros(width - len(singular))))
    return F.relu(margin - spectrum).square().mean()


def build_objective(name, temperature, svr_weight=0.0, svr_directions=0, svr_leakage=0.0):
    """Training objective: embeddings of queries, documents and negatives to a loss and metrics.

    Objectives that score the embeddings themselves, rather than the pairwise logits the
    contrastive ones share, plug in here without the training loop having to learn about
    them. ``loss`` is the value to report for the step and the rest of the metrics are
    diagnostics, named through :data:`DIAGNOSTIC_METRICS`.

    SVR rides along as an auxiliary term on the spectral geometry of the batch matrix,
    which holds both sides of every pair and no hard negatives.
    """
    loss_fn = CONTRASTIVE_LOSSES[name][1]

    def objective(queries, documents, hard_negatives):
        logits = contrast_logits(queries, documents, temperature, hard_negatives)
        loss = loss_fn(logits)
        metrics = {"loss": loss.detach(), "ess": effective_sample_size(logits)}
        if svr_weight > 0:
            pairs = torch.cat((queries, documents)).float()
            singular = torch.linalg.svdvals(F.normalize(pairs, dim=-1))
            weighted = svr_weight * singular_value_loss(
                singular, len(pairs), pairs.shape[-1], svr_leakage, svr_directions
            )
            loss = loss + weighted
            metrics["svr"] = weighted.detach()
            metrics["dimensionality"] = effective_dimensionality(singular)
        return loss, metrics

    return objective


def default_work_dir():
    """Per-user directory for the downloaded corpus and the held-out data."""
    return str(default_cache_dir("embeddings"))


def parquet_splits(dataset_dir):
    """Split name to parquet files, from the ``<split>-<shard>-of-<count>.parquet`` file names."""
    splits = {}
    for path in sorted(Path(dataset_dir).rglob("*.parquet")):
        shard = re.match(r"(?P<split>.+)-\d{5}-of-\d{5}$", path.stem)
        splits.setdefault(shard.group("split") if shard else path.stem, []).append(str(path))
    return splits


def dataset_repo(dataset_type):
    """Hugging Face dataset holding query/document (and optionally negative) pairs."""
    return f"nomic-ai/nomic-embed-{dataset_type}-data"


def has_text_pairs(row):
    """Whether a corpus row holds a non-empty query and document."""
    return all(isinstance(row[key], str) and row[key].strip() for key in ("query", "document"))


def load_pairs(
    split,
    seed,
    shuffle_buffer,
    dataset_type="unsupervised",
    work_dir=None,
    download_workers=16,
):
    """Query and document streams for training.

    The corpus is read as parquet directly. Converting it to Arrow, which is what
    ``load_dataset`` does without ``streaming=True``, copies hundreds of gigabytes and
    costs far more than it saves.
    """
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    name = dataset_repo(dataset_type)
    dataset_dir = snapshot_download(
        repo_id=name,
        repo_type="dataset",
        local_dir=str(Path(work_dir) / dataset_type),
        max_workers=download_workers,
    )
    files = parquet_splits(dataset_dir)
    log.info(
        "Found %d parquet files across %d splits in %s",
        sum(map(len, files.values())),
        len(files),
        dataset_dir,
    )
    columns = ["query", "document"] + (["negative"] if dataset_type == "supervised" else [])
    splits = load_dataset("parquet", data_files=files, streaming=True)
    if split is not None:
        if split not in splits:
            raise ValueError(f"Unknown split {split!r}; choices: {', '.join(sorted(splits))}")
        splits = {split: splits[split]}
    per_source_buffer = max(1, shuffle_buffer // len(splits))
    sources = {}
    for index, (name, source) in enumerate(splits.items()):
        shuffled = source.select_columns(columns).shuffle(
            seed=seed + index, buffer_size=per_source_buffer
        )
        sources[name] = shuffled.filter(has_text_pairs)
    return sources


def keeps_paired_batch(batch):
    """Whether a microbatch has the pair a contrastive negative needs."""
    if batch[0]["input_ids"].shape[0] < 2:
        log.info("Skipping a final unpaired example; contrastive training needs a negative")
        return False
    return True


@torch.no_grad()
def mean_cosine_similarity(embeddings):
    """Average cosine similarity between distinct embeddings, the anisotropy measure.

    Values near zero mean unrelated texts land in unrelated directions; a value that
    climbs toward one means the space is collapsing into a narrow cone, which keeps
    pairwise ordering (as scored by STS-B) while hurting corpus-wide retrieval.
    """
    embeddings = F.normalize(embeddings, dim=-1)
    similarity = embeddings @ embeddings.T
    distinct_pairs = len(embeddings) * (len(embeddings) - 1)
    return (similarity.sum() - similarity.diagonal().sum()) / distinct_pairs


_hard_negative_count = int_at_least(0, "hard negatives must be a nonnegative integer or 'all'")


def hard_negative_count(value):
    """``all``, or how many hard negatives to sample per query."""
    return None if value == "all" else _hard_negative_count(value)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Train EOS-pooled embeddings from a lobotomy checkpoint",
        epilog="Override native model settings with --model.field=value, as in Fizz.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "checkpoint", help="lobotomy checkpoint directory (local path or supported URL)"
    )
    parser.add_argument("output", help="Directory for the trained native checkpoint")
    parser.add_argument("--dataset", choices=("unsupervised", "supervised"), default="unsupervised")
    parser.add_argument(
        "--hard-negatives",
        type=hard_negative_count,
        default=1,
        metavar="N|all",
        help="Hard negatives per query, or all (default: 1)",
    )
    parser.add_argument("--split", default=None, help="Dataset split (default: all splits)")
    parser.add_argument(
        "--work-dir",
        help="Local directory for the downloaded corpus and evaluation data "
        "(default: $XDG_CACHE_HOME/lobotomy/embeddings)",
    )
    parser.add_argument(
        "--download-workers",
        type=int_at_least(1, "must be positive"),
        default=16,
        help="Parallel dataset download workers (default: 16)",
    )
    parser.add_argument(
        "--steps",
        type=int_at_least(1, "must be positive"),
        default=None,
        help="Maximum steps (default: one pass through the data)",
    )
    parser.add_argument(
        "--batch-size",
        type=int_at_least(2, "must be at least 2"),
        default=32,
        help="Pairs per microbatch",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int_at_least(1, "must be positive"),
        default=1,
        help="Microbatches per optimizer step",
    )
    parser.add_argument("--max-length", type=int_at_least(2, "must be at least 2"), default=512)
    parser.add_argument(
        "--pad-to-multiple-of",
        type=int_at_least(1, "must be positive"),
        default=64,
        help="Round padded microbatch lengths up to this multiple (default: 64; use 1 to disable)",
    )
    parser.add_argument("--learning-rate", type=float_above(0.0, "must be positive"), default=2e-5)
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
    parser.add_argument("--temperature", type=float_above(0.0, "must be positive"), default=0.05)
    parser.add_argument(
        "--loss",
        choices=tuple(CONTRASTIVE_LOSSES),
        default="flatnce",
        help="Contrastive objective (default: flatnce)",
    )
    parser.add_argument(
        "--svr-weight",
        type=float_at_least(0.0, "must be nonnegative"),
        default=0.0,
        help="Weight of the singular value regularization added to the contrastive loss, "
        "0 to disable (default: 0)",
    )
    parser.add_argument(
        "--svr-directions",
        type=int_at_least(0, "must be nonnegative"),
        default=0,
        help="Directions the SVR floor covers, 0 for the whole embedding width (default: 0)",
    )
    parser.add_argument(
        "--svr-leakage",
        type=float_below(0.0, 1.0, "must be in [0, 1)"),
        default=0.0,
        help="Share of spectral mass SVR lets stay concentrated, in [0, 1) (default: 0)",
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
        "--eval-interval",
        type=int_at_least(1, "must be positive"),
        help="Score held-out STS-B pairs every N steps",
    )
    parser.add_argument(
        "--retrieval-interval",
        type=int_at_least(1, "must be positive"),
        help="Score NanoBEIR retrieval nDCG@10 every N steps",
    )
    parser.add_argument(
        "--retrieval-tasks",
        default="all",
        help="Comma-separated NanoBEIR tasks, or all (default: all)",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int_at_least(1, "must be positive"),
        default=32,
        help="Texts per evaluation batch (default: 32)",
    )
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
    if args.lr_schedule == "cosine" and args.steps is None:
        parser.error("the cosine schedule decays over --steps, so it needs an explicit step budget")
    if args.lr_schedule == "cosine" and args.warmup_steps >= args.steps:
        parser.error("warmup steps must be fewer than --steps")
    try:
        retrieval_tasks = selected_tasks(args.retrieval_tasks)
    except ValueError as exc:
        parser.error(str(exc))

    if is_url(args.work_dir or default_work_dir()):
        parser.error("--work-dir must be a local path")
    return args, values, retrieval_tasks


def prepare_model(args, values, device) -> LoadedModel:
    """Load the checkpoint's model and tokenizer, with any ``--model.*`` overrides applied."""
    loaded = load_model_from_checkpoint(args.checkpoint, values, device)
    if loaded.model.lm_head is None or not hasattr(loaded.model.lm_head, "norm"):
        raise ValueError("Checkpoint must have a transformer language model head with a final norm")
    apply_memory_options(
        loaded.model,
        activation_checkpointing=args.activation_checkpointing,
        block_interval=args.checkpoint_block_interval,
        memory_budget=args.activation_memory_budget,
        compile_model=args.compile_model,
        compile_mode=args.compile_mode,
    )
    return loaded


def prepare_evaluation_data(args, work_dir, retrieval_tasks):
    sts_pairs = None
    if args.eval_interval:
        log.info("Loading held-out STS-B pairs")
        sts_pairs = load_sts_pairs(cache_dir=str(Path(work_dir) / "sts"))
    retrieval_data = {}
    if args.retrieval_interval:
        log.info("Loading NanoBEIR tasks: %s", ", ".join(retrieval_tasks))
        retrieval_data = {
            task: load_retrieval_task(task, cache_dir=str(Path(work_dir) / "nanobeir"))
            for task in retrieval_tasks
        }
        log.info(
            "Each NanoBEIR evaluation encodes %d texts",
            sum(len(task.corpus_texts) + len(task.query_texts) for task in retrieval_data.values()),
        )
    return sts_pairs, retrieval_data


def make_collate(args, tokenizer, tokenizer_config):
    negative_rng = np.random.default_rng(args.seed)

    def tokenize(texts):
        return tokenize_texts(
            tokenizer, tokenizer_config, texts, args.max_length, args.pad_to_multiple_of
        )

    def collate(rows):
        batches = [tokenize([row[key] for row in rows]) for key in ("query", "document")]
        if args.dataset == "supervised":
            negatives = []
            for row in rows:
                candidates = [
                    item
                    for item in (row.get("negative") or [])
                    if isinstance(item, str) and item.strip()
                ]
                if args.hard_negatives is None:
                    negatives.extend(candidates)
                else:
                    sample_count = min(args.hard_negatives, len(candidates))
                    negatives.extend(
                        candidates[index]
                        for index in negative_rng.choice(
                            len(candidates), size=sample_count, replace=False
                        )
                    )
            if negatives:
                batches.append(tokenize(negatives))
        return tuple(batches)

    return collate


def make_encode(args, model, tokenizer, tokenizer_config, device):
    def encode(texts):
        with torch.no_grad():
            batch = tokenize_texts(
                tokenizer, tokenizer_config, texts, args.max_length, args.pad_to_multiple_of
            )
            return embed(model, move_to_device(batch, device))

    return encode


def microbatch_shapes(batch):
    shapes = {
        "query": tuple(batch[0]["input_ids"].shape),
        "document": tuple(batch[1]["input_ids"].shape),
    }
    if len(batch) > 2:
        shapes["negative"] = tuple(batch[2]["input_ids"].shape)
    return shapes


def learning_rate_for_step(args, step):
    """Learning rate for a 1-based step, honoring ``--lr-schedule``."""
    if args.lr_schedule == "constant":
        return args.learning_rate
    return scheduled_learning_rate(step, args.learning_rate, args.warmup_steps, args.steps)


def log_svr_configuration(args, d_model):
    if args.svr_weight <= 0:
        return
    rows = 2 * args.batch_size
    if args.svr_directions == 0 and rows < d_model:
        log.warning(
            "SVR over the whole %d-wide embedding with %d rows per microbatch leaves every margin "
            "below the spectrum, so nothing is regularized; set --svr-directions to the number of "
            "directions to hold up, at most %d, and --svr-leakage above 0",
            d_model,
            rows,
            rows,
        )
    touched = min(args.svr_directions or d_model, rows, d_model)
    log.info(
        "Regularizing the batch spectrum at weight %s: %d of %d singular values, leakage %s",
        args.svr_weight,
        touched,
        rows,
        args.svr_leakage,
    )


@dataclass
class TrainingSetup:
    """Everything the training loop needs, assembled once in :func:`main`."""

    args: argparse.Namespace
    checkpoint: LoadedModel
    device: torch.device
    total_steps: int | None
    dataset: dict
    sts_pairs: tuple | None
    retrieval_data: dict


def train(setup: TrainingSetup):
    args = setup.args
    checkpoint = setup.checkpoint
    model = checkpoint.model
    device = setup.device

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    log_svr_configuration(args, checkpoint.model_config.d_model)
    objective = build_objective(
        args.loss, args.temperature, args.svr_weight, args.svr_directions, args.svr_leakage
    )
    collate = make_collate(args, checkpoint.tokenizer, checkpoint.tokenizer_config)
    encode = make_encode(args, model, checkpoint.tokenizer, checkpoint.tokenizer_config, device)

    model.train()
    completed = 0
    metrics = MetricsLogger(
        args,
        {
            "model": checkpoint.config["model"],
            "dataset": checkpoint.config["dataset"],
            "training": vars(args),
            "estimated_total_steps": setup.total_steps,
        },
        loss_name=f"train/{CONTRASTIVE_LOSSES[args.loss][0]} loss",
        metric_names=DIAGNOSTIC_METRICS,
        total_steps=setup.total_steps,
    )
    metrics.start()
    phase = TrainingPhase()
    batch_shapes = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        groups = source_groups(
            setup.dataset,
            args.batch_size,
            args.gradient_accumulation_steps,
            args.seed,
            collate,
            keep=keeps_paired_batch,
        )
        if args.steps is not None:
            groups = itertools.islice(groups, args.steps)
        phase.current = "loading data"
        for group in groups:
            optimizer.zero_grad(set_to_none=True)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate_for_step(args, completed + 1)
            pair_count = sum(batch[0]["input_ids"].shape[0] for batch in group)
            step_metrics = {}
            for batch in group:
                query, document = batch[:2]
                negative = batch[2] if len(batch) > 2 else None
                batch_shapes = microbatch_shapes(batch)
                with phase("transferring batch"):
                    size = query["input_ids"].shape[0]
                    query = move_to_device(query, device)
                    document = move_to_device(document, device)
                    if negative is not None:
                        negative = move_to_device(negative, device)
                context = (
                    torch.autocast(device.type, dtype=torch.bfloat16)
                    if args.autocast
                    else nullcontext()
                )
                with phase("forward"), context:
                    query_embeddings = embed(model, query)
                    document_embeddings = embed(model, document)
                    negative_embeddings = embed(model, negative) if negative is not None else None
                # Scores stay outside the autocast block: bfloat16 logits lose the
                # negative contrasts that carry the learning signal.
                with phase("scoring"):
                    loss, batch_metrics = objective(
                        query_embeddings, document_embeddings, negative_embeddings
                    )
                    batch_metrics["cosine"] = mean_cosine_similarity(
                        torch.cat((query_embeddings, document_embeddings))
                    )
                    weight = size / pair_count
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
            sts_due = bool(args.eval_interval) and completed % args.eval_interval == 0
            retrieval_due = (
                bool(args.retrieval_interval) and completed % args.retrieval_interval == 0
            )
            if sts_due or retrieval_due:
                with phase("evaluation"):
                    evaluation = evaluate(
                        args, setup, model, encode, sts_due=sts_due, retrieval_due=retrieval_due
                    )
            if args.checkpoint_interval and completed % args.checkpoint_interval == 0:
                with phase("checkpoint save"):
                    checkpoint_dir = args.checkpoint_dir or join_path(args.output, "checkpoints")
                    save_checkpoint(
                        join_path(checkpoint_dir, Checkpointer.checkpoint_dirname(completed)),
                        model,
                        checkpoint.config,
                    )
            if evaluation or args.wandb or completed == 1 or completed % args.log_interval == 0:
                memory = cuda_memory_metrics(device)
                metrics.log(
                    completed, step_metrics, optimizer.param_groups[0]["lr"], memory, evaluation
                )
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
            phase.current = "loading data"
        require_progress(completed, "Dataset did not provide a full batch")
        save_checkpoint(args.output, model, checkpoint.config)
        if args.steps is None or completed < args.steps:
            log.info("Dataset exhausted after %d steps", completed)
    except BaseException as exc:
        log.exception("Embedding training failed at optimizer step %d", completed + 1)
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


def evaluate(args, setup: TrainingSetup, model, encode, *, sts_due: bool, retrieval_due: bool):
    """Held-out scores for the steps where their interval came due."""
    evaluation = {}
    model.eval()
    try:
        if sts_due:
            evaluation["eval/STS-B spearman"] = sts_spearman(
                encode, *setup.sts_pairs, args.eval_batch_size
            )
        if retrieval_due:
            retrieval = nanobeir_ndcg(encode, setup.retrieval_data, args.eval_batch_size)
            evaluation["eval/nanoBEIR mean nDCG@10"] = sum(retrieval.values()) / len(retrieval)
            evaluation.update(
                {f"eval/nanoBEIR {task} nDCG@10": value for task, value in retrieval.items()}
            )
    finally:
        model.train()
    return evaluation


def main():
    args, values, retrieval_tasks = parse_arguments()

    work_dir = args.work_dir or default_work_dir()
    prepare_cli_environment()
    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device else get_default_device()
    checkpoint = prepare_model(args, values, device)
    total_steps = estimated_steps(
        dataset_repo(args.dataset),
        args.split,
        args.batch_size,
        args.steps,
        args.gradient_accumulation_steps,
        min_rows=2,
    )
    log.info(
        "Estimated total steps: %s (before filtering invalid pairs)",
        total_steps if total_steps is not None else "unknown",
    )
    log.info("Preparing dataset in %s", work_dir)
    dataset = load_pairs(
        args.split, args.seed, args.shuffle_buffer, args.dataset, work_dir, args.download_workers
    )
    sts_pairs, retrieval_data = prepare_evaluation_data(args, work_dir, retrieval_tasks)
    train(
        TrainingSetup(
            args=args,
            checkpoint=checkpoint,
            device=device,
            total_steps=total_steps,
            dataset=dataset,
            sts_pairs=sts_pairs,
            retrieval_data=retrieval_data,
        )
    )


if __name__ == "__main__":
    main()
