import argparse
from contextlib import nullcontext
import itertools
import json
import logging
import math
import os
import random
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lobotomy.embedding.evaluation import load_retrieval_task, load_sts_pairs, nanobeir_ndcg, selected_tasks, sts_spearman


log = logging.getLogger(__name__)


def checkpoint_config(config):
    from lobotomy.cli.scripts.migrate_core_checkpoint import migrate_config

    config = migrate_config({"model": config["model"], "dataset": {"tokenizer": config["dataset"]["tokenizer"]}})

    def remap(value):
        if isinstance(value, list):
            return [remap(item) for item in value]
        if isinstance(value, dict):
            result = {key: remap(item) for key, item in value.items()}
            name = result.get("_CLASS_")
            if isinstance(name, str) and name.startswith("olmo_core.nn."):
                result["_CLASS_"] = "lobotomy.modeling.nn." + name.removeprefix("olmo_core.nn.")
            elif name == "olmo_core.data.tokenizer.TokenizerConfig":
                result["_CLASS_"] = "lobotomy.modeling.tokenizer.TokenizerConfig"
            return result
        return value

    return remap(config)


def tokenize_texts(tokenizer, tokenizer_config, texts, max_length, pad_to_multiple_of=1):
    encoded = [tokenizer.encode(text, add_special_tokens=False)[: max_length - 1] + [tokenizer_config.eos_token_id] for text in texts]
    length = max(map(len, encoded))
    length = min(max_length, ((length + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of)
    return {
        "input_ids": torch.tensor([ids + [tokenizer_config.pad_token_id] * (length - len(ids)) for ids in encoded]),
        "lengths": torch.tensor([len(ids) for ids in encoded]),
    }


def embed(model, batch):
    head = model.lm_head
    model.lm_head = None
    try:
        hidden = model(batch["input_ids"])
    finally:
        model.lm_head = head
    hidden = hidden[torch.arange(hidden.shape[0], device=hidden.device), batch["lengths"] - 1]
    if head.norm is not None:
        hidden = head.norm(hidden)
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

VICREG_STD = 1.0
VICREG_VARIANCE_WEIGHT = 25.0
VICREG_COVARIANCE_WEIGHT = 1.0

DIAGNOSTIC_METRICS = {
    "ess": "train/ESS",
    "cosine": "train/mean cosine similarity",
    "vicreg": "train/VICReg loss",
    "variance": "train/VICReg variance",
    "covariance": "train/VICReg covariance",
}



def default_work_dir():
    """Stable per-user directory for the downloaded corpus and the held-out data.

    It must not be derived from ``--output``: the corpus is hundreds of gigabytes, so
    tying it to the output directory means every new run downloads and prepares it
    again.
    """
    cache_home = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return str(Path(cache_home) / "lobotomy" / "embeddings")


def parquet_splits(dataset_dir):
    """Split name to parquet files, from the ``<split>-<shard>-of-<count>.parquet`` file names."""
    splits = {}
    for path in sorted(Path(dataset_dir).rglob("*.parquet")):
        shard = re.match(r"(?P<split>.+)-\d{5}-of-\d{5}$", path.stem)
        splits.setdefault(shard.group("split") if shard else path.stem, []).append(str(path))
    return splits


def load_pairs(split, seed, shuffle_buffer, dataset_type="unsupervised", work_dir=None, download_workers=16):
    """Query and document streams for training.

    The corpus is read as parquet directly. Converting it to Arrow, which is what
    ``load_dataset`` does without ``streaming=True``, copies hundreds of gigabytes and
    costs far more than it saves.
    """
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    name = f"nomic-ai/nomic-embed-{dataset_type}-data"
    dataset_dir = snapshot_download(
        repo_id=name, repo_type="dataset", local_dir=str(Path(work_dir) / dataset_type),
        max_workers=download_workers,
    )
    files = parquet_splits(dataset_dir)
    log.info("Found %d parquet files across %d splits in %s", sum(map(len, files.values())), len(files), dataset_dir)
    columns = ["query", "document"] + (["negative"] if dataset_type == "supervised" else [])
    splits = load_dataset("parquet", data_files=files, streaming=True)
    if split is not None:
        if split not in splits:
            raise ValueError(f"Unknown split {split!r}; choices: {', '.join(sorted(splits))}")
        splits = {split: splits[split]}
    per_source_buffer = max(1, shuffle_buffer // len(splits))
    sources = {}
    for index, (name, dataset) in enumerate(splits.items()):
        dataset = dataset.select_columns(columns).shuffle(seed=seed + index, buffer_size=per_source_buffer)
        sources[name] = dataset.filter(lambda row: isinstance(row["query"], str) and bool(row["query"].strip()) and isinstance(row["document"], str) and bool(row["document"].strip()))
    return sources


def source_groups(sources, batch_size, accumulation_steps, seed, collate):
    rng = random.Random(seed)
    active = list(sources)
    loaders = {
        name: DataLoader(source, batch_size=batch_size, collate_fn=collate, drop_last=False)
        for name, source in sources.items()
    }
    iterators = {}
    while active:
        name = rng.choice(active)
        if name not in iterators:
            iterators[name] = iter(loaders[name])
        group = []
        for _ in range(accumulation_steps):
            try:
                batch = next(iterators[name])
            except StopIteration:
                active.remove(name)
                del iterators[name]
                break
            size = batch[0]["input_ids"].shape[0]
            if size < 2:
                log.info("Skipping final unpaired example in split %s; contrastive training needs a negative", name)
                continue
            group.append(batch)
        if group:
            yield group


def estimated_steps(split, batch_size, step_limit, accumulation_steps=1, dataset_type="unsupervised"):
    from datasets import load_dataset_builder

    info = load_dataset_builder(f"nomic-ai/nomic-embed-{dataset_type}-data").info
    if not info.splits:
        log.warning("Dataset does not provide split row counts; total steps are unknown")
        return step_limit
    splits = [info.splits[split]] if split is not None else info.splits.values()
    counts = [item.num_examples for item in splits]
    if any(count is None for count in counts):
        log.warning("Dataset does not provide all split row counts; total steps are unknown")
        return step_limit
    estimate = 0
    for rows in counts:
        batches, remainder = divmod(rows, batch_size)
        microbatches = batches + (remainder >= 2)
        estimate += (microbatches + accumulation_steps - 1) // accumulation_steps
    return min(estimate, step_limit) if step_limit is not None else estimate


def cuda_memory_metrics(device):
    if device.type != "cuda":
        return {}
    gib = 1024**3
    stats = torch.cuda.memory_stats(device)
    return {
        "gpu_memory/allocated (GiB)": torch.cuda.memory_allocated(device) / gib,
        "gpu_memory/reserved (GiB)": torch.cuda.memory_reserved(device) / gib,
        "gpu_memory/peak allocated (GiB)": torch.cuda.max_memory_allocated(device) / gib,
        "gpu_memory/peak reserved (GiB)": torch.cuda.max_memory_reserved(device) / gib,
        "gpu_memory/inactive split (GiB)": stats.get("inactive_split_bytes.all.current", 0) / gib,
        "gpu_memory/allocation retries": stats.get("num_alloc_retries", 0),
        "gpu_memory/OOMs": stats.get("num_ooms", 0),
    }


def grad_norm(parameters):
    """L2 norm of every parameter gradient in one number.

    Contrastive saturation shows up here before it shows up in the loss: the gradient
    of a saturated InfoNCE batch shrinks while the loss still looks healthy. Pass only
    the model, not the VICReg expander, whose gradients are far larger and would hide
    the backbone's.
    """
    norms = [parameter.grad.detach().float().norm() for parameter in parameters if parameter.grad is not None]
    return torch.linalg.vector_norm(torch.stack(norms)) if norms else torch.zeros(())


@torch.no_grad()
def mean_cosine_similarity(embeddings):
    """Average cosine similarity between distinct embeddings, the anisotropy measure.

    Values near zero mean unrelated texts land in unrelated directions; a value that
    climbs toward one means the space is collapsing into a narrow cone, which keeps
    pairwise ordering (as scored by STS-B) while hurting corpus-wide retrieval.
    """
    embeddings = F.normalize(embeddings, dim=-1)
    similarity = embeddings @ embeddings.T
    return (similarity.sum() - similarity.diagonal().sum()) / (len(embeddings) * (len(embeddings) - 1))


def scheduled_learning_rate(step, peak, warmup_steps, total_steps):
    """Learning rate at a 1-based step: linear warmup, then cosine decay to zero."""
    if step <= warmup_steps:
        return peak * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return peak * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def vicreg_expander(d_model, width, device=None):
    """VICReg's expander, the head its loss is computed in and which is never exported.

    Batch normalization holds the output scale fixed, so the variance term cannot be
    satisfied by rescaling the last layer alone, which is why the paper keeps it. The
    width wants to stay near the batch size: the batch spans at most ``batch - 1``
    directions, and a head much wider than that leaves the covariance term with a floor
    it can never reach.
    """
    return torch.nn.Sequential(
        torch.nn.Linear(d_model, width), torch.nn.BatchNorm1d(width), torch.nn.ReLU(),
        torch.nn.Linear(width, width), torch.nn.BatchNorm1d(width), torch.nn.ReLU(),
        torch.nn.Linear(width, width),
    ).to(device)


def variance_term(embeddings, std=VICREG_STD, epsilon=1e-4):
    """Hinge on the standard deviation of each embedding dimension across the batch."""
    deviation = torch.sqrt(embeddings.var(dim=0) + epsilon)
    return F.relu(std - deviation).mean()


def covariance_term(embeddings):
    """Sum of squared off-diagonal covariances, divided by the dimension."""
    centered = embeddings - embeddings.mean(dim=0)
    covariance = centered.T @ centered / (len(embeddings) - 1)
    return (covariance.square().sum() - covariance.diagonal().square().sum()) / len(covariance)


def vicreg_loss(queries, documents, expander):
    """VICReg's variance and covariance terms (Bardes et al., 2021) on both sides of a pair.

    The paper's third term, invariance, is what the contrastive loss already optimizes,
    and its magnitude grows with the expander width, so at the paper's coefficient of 25
    it overwhelms the contrastive gradient at any weight that still leaves the other two
    terms useful. What is left here are the two terms the contrastive objective says
    nothing about, at the paper's coefficients for them: a hinge keeping every dimension
    of the embeddings from shrinking, and a penalty on their pairwise correlations.
    """
    left = expander(queries)
    right = expander(documents)
    variance = variance_term(left) + variance_term(right)
    covariance = covariance_term(left) + covariance_term(right)
    total = VICREG_VARIANCE_WEIGHT * variance + VICREG_COVARIANCE_WEIGHT * covariance
    return total, {"variance": variance.detach(), "covariance": covariance.detach()}


def build_objective(name, temperature=None, expander=None, vicreg_weight=0.0):
    """Training objective: embeddings of queries, documents and negatives to a loss and metrics.

    The returned loss is what backpropagation sees, so it includes the weighted VICReg
    term. Its metrics report the contrastive loss on its own under ``loss``, keeping that
    curve comparable with runs that do not regularize, and the VICReg sum under
    ``vicreg``.
    """
    main_loss = CONTRASTIVE_LOSSES[name][1]

    def objective(queries, documents, hard_negatives):
        logits = contrast_logits(queries, documents, temperature, hard_negatives)
        loss = main_loss(logits)
        metrics = {"loss": loss.detach(), "ess": effective_sample_size(logits)}
        if expander is not None:
            auxiliary, terms = vicreg_loss(queries, documents, expander)
            weighted = vicreg_weight * auxiliary
            loss = loss + weighted
            metrics.update(terms)
            metrics["vicreg"] = weighted.detach()
        return loss, metrics

    return objective


class MetricsLogger:
    def __init__(self, args, config, total_steps=None, loss="infonce"):
        from lobotomy.cli.callbacks.console_logger import ConsoleLoggerCallback
        from lobotomy.cli.callbacks.wandb import WandBCallback
        from lobotomy.cli.common import OPTIM_GRAD_NORM_METRIC

        self.grad_norm_name = OPTIM_GRAD_NORM_METRIC
        self.loss_name = f"train/{CONTRASTIVE_LOSSES[loss][0]} loss"
        self.trainer = SimpleNamespace(
            work_dir=Path(args.output), max_steps=f"~{total_steps}" if total_steps is not None else args.steps, epoch=1,
            training_progress=SimpleNamespace(time_remaining=None), hard_stop=False,
        )
        self.console = ConsoleLoggerCallback(
            metrics_log_interval=args.log_interval,
            metrics=["train/*", "optim/*", "eval/*", "gpu_memory/*"],
        )
        self.console.trainer = self.trainer
        self.wandb = WandBCallback(
            enabled=args.wandb, name=args.wandb_name, project=args.wandb_project,
            entity=args.wandb_entity, group=args.wandb_group, config=config,
        )
        self.wandb.trainer = self.trainer

    def start(self):
        self.wandb.pre_train()

    def log(self, step, values, lr, memory=None, evaluation=None):
        """Log one optimizer step, including held-out evaluation scores when they are available."""
        metrics = {
            self.loss_name: float(values["loss"]),
            self.grad_norm_name: float(values["grad_norm"]),
            "optim/LR": lr,
            **{DIAGNOSTIC_METRICS[name]: float(value) for name, value in values.items() if name in DIAGNOSTIC_METRICS},
            **(evaluation or {}),
            **(memory or {}),
        }
        self.console.log_metrics(step, metrics)
        self.wandb.log_metrics(step, metrics)

    def close(self, error=None):
        if error is not None:
            self.wandb.on_error(error)
        self.wandb.close()



def save_checkpoint(path, model, config):
    from lobotomy.io import file_exists, is_url, join_path, upload
    from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state

    config_path = join_path(path, "config.json")
    if file_exists(config_path):
        raise FileExistsError(f"Checkpoint config already exists: {config_path}")
    log.info("Saving checkpoint to %s", path)
    save_model_and_optim_state(join_path(path, "model_and_optim"), model)
    if is_url(path):
        with TemporaryDirectory() as directory:
            local_config = Path(directory) / "config.json"
            local_config.write_text(json.dumps(config, indent=2))
            upload(local_config, str(config_path))
    else:
        Path(path).mkdir(parents=True, exist_ok=True)
        Path(config_path).write_text(json.dumps(config, indent=2))
    log.info("Saved checkpoint to %s", path)


def hard_negative_count(value):
    if value == "all":
        return None
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("hard negatives must be a nonnegative integer or 'all'") from exc
    if count < 0:
        raise argparse.ArgumentTypeError("hard negatives must be a nonnegative integer or 'all'")
    return count

def main():
    parser = argparse.ArgumentParser(
        description="Train EOS-pooled embeddings from a lobotomy checkpoint",
        epilog="Override native model settings with --model.field=value, as in Fizz.",
        allow_abbrev=False,
    )
    parser.add_argument("checkpoint", help="lobotomy checkpoint directory (local path or supported URL)")
    parser.add_argument("output", help="Directory for the trained native checkpoint")
    parser.add_argument("--dataset", choices=("unsupervised", "supervised"), default="unsupervised")
    parser.add_argument("--hard-negatives", type=hard_negative_count, default=1, metavar="N|all", help="Hard negatives per query, or all (default: 1)")
    parser.add_argument("--split", default=None, help="Dataset split (default: all splits)")
    parser.add_argument("--work-dir", help="Local directory for the downloaded corpus and evaluation data (default: $XDG_CACHE_HOME/lobotomy/embeddings)")
    parser.add_argument("--download-workers", type=int, default=16, help="Parallel dataset download workers (default: 16)")
    parser.add_argument("--steps", type=int, default=None, help="Maximum steps (default: one pass through the data)")
    parser.add_argument("--batch-size", type=int, default=32, help="Pairs per microbatch")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Microbatches per optimizer step")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--pad-to-multiple-of", type=int, default=64, help="Round padded microbatch lengths up to this multiple (default: 64; use 1 to disable)")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant", help="Learning rate over --steps (default: constant)")
    parser.add_argument("--warmup-steps", type=int, default=0, help="Linear warmup steps for the cosine schedule (default: 0)")
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--loss", choices=tuple(CONTRASTIVE_LOSSES), default="flatnce", help="Contrastive objective (default: flatnce)")
    parser.add_argument("--vicreg-weight", type=float, default=0.0, help="Weight of the VICReg variance and covariance terms added to the contrastive loss, 0 to disable (default: 0)")
    parser.add_argument("--vicreg-dim", type=int, default=1024, help="Width of the VICReg expander (default: 1024)")
    parser.add_argument("--vicreg-lr", type=float, default=1e-3, help="Learning rate for the VICReg expander, which is randomly initialized (default: 1e-3)")
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument("--activation-checkpointing", choices=("full", "selected_blocks", "selected_ops", "budget"))
    parser.add_argument("--checkpoint-block-interval", type=int)
    parser.add_argument("--activation-memory-budget", type=float)
    parser.add_argument("--autocast", choices=("bfloat16",))
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, help="Score held-out STS-B pairs every N steps")
    parser.add_argument("--retrieval-interval", type=int, help="Score NanoBEIR retrieval nDCG@10 every N steps")
    parser.add_argument("--retrieval-tasks", default="all", help="Comma-separated NanoBEIR tasks, or all (default: all)")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="Texts per evaluation batch (default: 32)")
    parser.add_argument("--checkpoint-interval", type=int, help="Save model weights every N steps")
    parser.add_argument("--checkpoint-dir", help="Local path or URL for periodic checkpoints (default: OUTPUT/checkpoints)")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging (requires the wandb extra)")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group")
    args, overrides = parser.parse_known_args()
    from lobotomy.tokenize.cli import assignments, merge
    try:
        values = assignments(overrides)
        if any(not key.startswith("model.") for key in values):
            raise ValueError("Only --model.* dotted overrides are supported")
    except ValueError as exc:
        parser.error(str(exc))
    if args.checkpoint_interval is not None and args.checkpoint_interval < 1:
        parser.error("checkpoint interval must be positive")
    if args.checkpoint_dir and args.checkpoint_interval is None:
        parser.error("--checkpoint-dir requires --checkpoint-interval")
    if args.pad_to_multiple_of < 1:
        parser.error("pad-to-multiple-of must be positive")
    if args.download_workers < 1:
        parser.error("download-workers must be positive")
    if args.gradient_accumulation_steps < 1:
        parser.error("gradient accumulation steps must be positive")
    if args.log_interval < 1:
        parser.error("log interval must be positive")
    if args.activation_checkpointing == "budget" and not args.compile_model:
        parser.error("budget activation checkpointing requires --compile-model")
    if args.eval_interval is not None and args.eval_interval < 1:
        parser.error("eval interval must be positive")
    if args.retrieval_interval is not None and args.retrieval_interval < 1:
        parser.error("retrieval interval must be positive")
    if args.eval_batch_size < 1:
        parser.error("eval batch size must be positive")
    if args.warmup_steps < 0:
        parser.error("warmup steps must be nonnegative")
    if args.vicreg_weight < 0:
        parser.error("vicreg weight must be nonnegative")
    if args.vicreg_dim < 1:
        parser.error("vicreg dim must be positive")
    if args.vicreg_lr <= 0:
        parser.error("vicreg learning rate must be positive")
    if args.lr_schedule == "cosine" and args.steps is None:
        parser.error("the cosine schedule decays over --steps, so it needs an explicit step budget")
    if args.lr_schedule == "cosine" and args.warmup_steps >= args.steps:
        parser.error("warmup steps must be fewer than --steps")
    try:
        retrieval_tasks = selected_tasks(args.retrieval_tasks)
    except ValueError as exc:
        parser.error(str(exc))
    if (args.steps is not None and args.steps < 1) or args.batch_size < 2 or args.max_length < 2 or args.temperature <= 0 or args.shuffle_buffer < 1 or args.learning_rate <= 0:
        parser.error("steps, learning rate, temperature and shuffle buffer must be positive; batch size and max length must be at least 2")

    from transformers import AutoTokenizer
    from lobotomy.io import is_url, join_path
    from lobotomy.modeling.distributed.checkpoint import load_model_and_optim_state
    from lobotomy.modeling.nn.hf.convert_checkpoint import load_config
    from lobotomy.modeling.nn.transformer.config import TransformerConfig
    from lobotomy.modeling.tokenizer import TokenizerConfig

    from lobotomy.runtime.environment import prepare_cli_environment

    work_dir = args.work_dir or default_work_dir()
    if is_url(work_dir):
        parser.error("--work-dir must be a local path")
    prepare_cli_environment()
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    config = checkpoint_config(load_config(args.checkpoint))
    tokenizer_config = TokenizerConfig.from_dict(config["dataset"]["tokenizer"])
    tokenizer = tokenizer_config.build() if tokenizer_config.backend == "bytes" else AutoTokenizer.from_pretrained(tokenizer_config.identifier)
    model_config = TransformerConfig.from_dict(config["model"])
    model_config = merge(model_config, {key.removeprefix("model."): value for key, value in values.items()})
    config["model"] = model_config.as_config_dict()
    model = model_config.build(init_device="meta")
    model.to_empty(device=device)
    with TemporaryDirectory() as staging:
        load_model_and_optim_state(join_path(args.checkpoint, "model_and_optim"), model, work_dir=staging)
    if model.tie_word_embeddings:
        if not torch.equal(model.embeddings.weight, model.lm_head.w_out.weight):
            log.warning("Checkpoint input and output embeddings differ; using trained input embeddings for tied weights")
        model._tie_weights()
    if model.lm_head is None or not hasattr(model.lm_head, "norm"):
        raise ValueError("Checkpoint must have a transformer language model head with a final norm")
    if args.activation_checkpointing:
        from lobotomy.modeling.nn.transformer import TransformerActivationCheckpointingMode
        model.apply_activation_checkpointing(
            TransformerActivationCheckpointingMode(args.activation_checkpointing),
            block_interval=args.checkpoint_block_interval,
            activation_memory_budget=args.activation_memory_budget,
        )
    if args.compile_model:
        model.apply_compile(mode=args.compile_mode)
    total_steps = estimated_steps(args.split, args.batch_size, args.steps, args.gradient_accumulation_steps, args.dataset)
    log.info("Estimated total steps: %s (before filtering invalid pairs)", total_steps if total_steps is not None else "unknown")
    log.info("Preparing dataset in %s", work_dir)
    dataset = load_pairs(args.split, args.seed, args.shuffle_buffer, args.dataset, work_dir, args.download_workers)
    sts_pairs = None
    if args.eval_interval:
        log.info("Loading held-out STS-B pairs")
        sts_pairs = load_sts_pairs(cache_dir=str(Path(work_dir) / "sts"))
    retrieval_data = {}
    if args.retrieval_interval:
        log.info("Loading NanoBEIR tasks: %s", ", ".join(retrieval_tasks))
        retrieval_data = {task: load_retrieval_task(task, cache_dir=str(Path(work_dir) / "nanobeir")) for task in retrieval_tasks}
        log.info(
            "Each NanoBEIR evaluation encodes %d texts",
            sum(len(task.corpus_texts) + len(task.query_texts) for task in retrieval_data.values()),
        )

    negative_rng = random.Random(args.seed)

    def collate(rows):
        batches = [tokenize_texts(tokenizer, tokenizer_config, [row[key] for row in rows], args.max_length, args.pad_to_multiple_of) for key in ("query", "document")]
        if args.dataset == "supervised":
            negatives = []
            for row in rows:
                candidates = [item for item in (row.get("negative") or []) if isinstance(item, str) and item.strip()]
                if args.hard_negatives is None:
                    negatives.extend(candidates)
                else:
                    negatives.extend(negative_rng.sample(candidates, min(args.hard_negatives, len(candidates))))
            if negatives:
                batches.append(tokenize_texts(tokenizer, tokenizer_config, negatives, args.max_length, args.pad_to_multiple_of))
        return tuple(batches)


    def encode(texts):
        with torch.no_grad():
            batch = tokenize_texts(tokenizer, tokenizer_config, texts, args.max_length, args.pad_to_multiple_of)
            return embed(model, {key: value.to(device) for key, value in batch.items()})


    expander = vicreg_expander(model_config.d_model, args.vicreg_dim, device) if args.vicreg_weight > 0 else None
    if expander is not None:
        log.info(
            "Regularizing with VICReg at weight %s through a %d-wide expander, which is not saved and trains at its own rate %s",
            args.vicreg_weight, args.vicreg_dim, args.vicreg_lr,
        )
    parameter_groups = [{"params": list(model.parameters()), "lr": args.learning_rate}]
    base_learning_rates = [args.learning_rate]
    if expander is not None:
        parameter_groups.append({"params": list(expander.parameters()), "lr": args.vicreg_lr})
        base_learning_rates.append(args.vicreg_lr)
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.learning_rate)

    def schedule_factor(step):
        """Fraction of each parameter group's base rate at a 1-based step, honoring ``--lr-schedule``."""
        if args.lr_schedule == "constant":
            return 1.0
        return scheduled_learning_rate(step, 1.0, args.warmup_steps, args.steps)

    objective = build_objective(args.loss, args.temperature, expander, args.vicreg_weight)
    model.train()
    completed = 0
    metrics = MetricsLogger(args, {"model": config["model"], "dataset": config["dataset"], "training": vars(args), "estimated_total_steps": total_steps}, total_steps, args.loss)
    metrics.start()
    phase = "loading data"
    batch_shapes = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        groups = source_groups(dataset, args.batch_size, args.gradient_accumulation_steps, args.seed, collate)
        if args.steps is not None:
            groups = itertools.islice(groups, args.steps)
        for group in groups:
            optimizer.zero_grad(set_to_none=True)
            factor = schedule_factor(completed + 1)
            for parameter_group, base_learning_rate in zip(optimizer.param_groups, base_learning_rates):
                parameter_group["lr"] = base_learning_rate * factor
            pair_count = sum(batch[0]["input_ids"].shape[0] for batch in group)
            step_metrics = {}
            for batch in group:
                query, document = batch[:2]
                negative = batch[2] if len(batch) > 2 else None
                batch_shapes = {"query": tuple(query["input_ids"].shape), "document": tuple(document["input_ids"].shape)}
                if negative is not None:
                    batch_shapes["negative"] = tuple(negative["input_ids"].shape)
                phase = "transferring batch"
                size = query["input_ids"].shape[0]
                query = {key: value.to(device) for key, value in query.items()}
                document = {key: value.to(device) for key, value in document.items()}
                if negative is not None:
                    negative = {key: value.to(device) for key, value in negative.items()}
                context = torch.autocast(device.type, dtype=torch.bfloat16) if args.autocast else nullcontext()
                phase = "forward"
                with context:
                    query_embeddings = embed(model, query)
                    document_embeddings = embed(model, document)
                    negative_embeddings = embed(model, negative) if negative is not None else None
                # Scores stay outside the autocast block: bfloat16 logits lose the
                # negative contrasts that carry the learning signal.
                loss, batch_metrics = objective(query_embeddings, document_embeddings, negative_embeddings)
                batch_metrics["cosine"] = mean_cosine_similarity(torch.cat((query_embeddings, document_embeddings)))
                weight = size / pair_count
                weighted_loss = loss * weight
                phase = "backward"
                weighted_loss.backward()
                for name, value in batch_metrics.items():
                    step_metrics[name] = step_metrics.get(name, 0) + value * weight
            phase = "gradient norm"
            step_metrics["grad_norm"] = grad_norm(model.parameters()).detach()
            phase = "optimizer step"
            optimizer.step()
            completed += 1
            evaluation = {}
            sts_due = bool(args.eval_interval) and completed % args.eval_interval == 0
            retrieval_due = bool(args.retrieval_interval) and completed % args.retrieval_interval == 0
            if sts_due or retrieval_due:
                phase = "evaluation"
                model.eval()
                if sts_due:
                    evaluation["eval/STS-B spearman"] = sts_spearman(encode, *sts_pairs, args.eval_batch_size)
                if retrieval_due:
                    retrieval = nanobeir_ndcg(encode, retrieval_data, args.eval_batch_size)
                    evaluation["eval/nanoBEIR mean nDCG@10"] = sum(retrieval.values()) / len(retrieval)
                    evaluation.update({f"eval/nanoBEIR {task} nDCG@10": value for task, value in retrieval.items()})
                model.train()
            if args.checkpoint_interval and completed % args.checkpoint_interval == 0:
                from lobotomy.cli.checkpoint import Checkpointer

                checkpoint_dir = args.checkpoint_dir or join_path(args.output, "checkpoints")
                phase = "checkpoint save"
                save_checkpoint(join_path(checkpoint_dir, Checkpointer.checkpoint_dirname(completed)), model, config)
            if evaluation or args.wandb or completed == 1 or completed % args.log_interval == 0:
                memory = cuda_memory_metrics(device)
                metrics.log(completed, step_metrics, optimizer.param_groups[0]["lr"], memory, evaluation)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
            phase = "loading data"
        if completed == 0:
            raise RuntimeError("Dataset did not provide a full batch")
        save_checkpoint(args.output, model, config)
        if args.steps is None or completed < args.steps:
            log.info("Dataset exhausted after %d steps", completed)
    except BaseException as exc:
        log.exception("Embedding training failed at optimizer step %d", completed + 1)
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            log.error("CUDA out of memory after %d completed optimizer steps during %s; batch shapes=%s; memory=%s", completed, phase, batch_shapes, cuda_memory_metrics(device))
        metrics.close(exc)
        raise
    else:
        metrics.close()



if __name__ == "__main__":
    main()
