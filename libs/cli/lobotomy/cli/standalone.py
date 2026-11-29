"""Pieces shared by applications that own their training loop.

:class:`~lobotomy.cli.Trainer` owns the loop, the data pipeline, the distributed
strategy, and the checkpoint policy. An application that fine-tunes a single checkpoint
on one device with a hand-written loop still wants the same checkpoint loading,
reporting, progress state, and checkpoint writing. This module holds those pieces so
that each such application does not carry its own copy.

Everything here assumes one process on one device. Parallel strategies, data-loader
sharding, and mid-run resumption belong to :class:`~lobotomy.cli.Trainer` instead.
"""

import copy
import json
import logging
import math
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from lobotomy.cli.callbacks.console_logger import ConsoleLoggerCallback
from lobotomy.cli.callbacks.wandb import WandBCallback
from lobotomy.cli.common import OPTIM_GRAD_NORM_METRIC
from lobotomy.cli.scripts.migrate_core_checkpoint import migrate_config
from lobotomy.config.command_line import merge
from lobotomy.io import file_exists, is_url, join_path, upload
from lobotomy.io.aliases import PathOrStr
from lobotomy.modeling.distributed.checkpoint import (
    load_experiment_config_from_checkpoint,
    load_model_and_optim_state,
    save_model_and_optim_state,
)
from lobotomy.modeling.nn.transformer import Transformer, TransformerActivationCheckpointingMode
from lobotomy.modeling.nn.transformer.config import TransformerConfig
from lobotomy.modeling.tokenizer import TokenizerConfig

log = logging.getLogger(__name__)


def default_cache_dir(*parts: str) -> Path:
    """Per-user cache directory for downloaded corpora and evaluation data.

    It must not be derived from the output directory: the corpora these applications
    read are large enough that re-downloading them per run is prohibitive, so every run
    shares one location.
    """
    cache_home = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache_home) / "lobotomy" / Path(*parts)


def cuda_memory_metrics(device: torch.device) -> dict[str, float]:
    """Current and peak device memory, and the counters that explain allocation failures."""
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


def grad_norm(parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    """L2 norm of every parameter gradient in one number.

    Reported alongside the loss because the two can disagree: a saturated objective can
    shrink the gradient while its value still looks healthy.
    """
    norms = [
        parameter.grad.detach().float().norm()
        for parameter in parameters
        if parameter.grad is not None
    ]
    return torch.linalg.vector_norm(torch.stack(norms)) if norms else torch.zeros(())


def scheduled_learning_rate(step: int, peak: float, warmup_steps: int, total_steps: int) -> float:
    """Learning rate at a 1-based step: linear warmup, then cosine decay to zero."""
    if step <= warmup_steps:
        return peak * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return peak * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def save_checkpoint(path: PathOrStr, model: torch.nn.Module, config: dict[str, Any]) -> None:
    """Write model weights and the config that rebuilds them, locally or to a URL."""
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


def require_progress(completed: int, message: str) -> None:
    """Fail loudly when a run produced no optimizer steps at all."""
    if completed == 0:
        raise RuntimeError(message)


class TrainingPhase:
    """Name what the loop is doing, so a failure can report where it happened."""

    current = "startup"

    @contextmanager
    def __call__(self, name: str):
        self.current = name
        yield


@dataclass
class TrainingProgress:
    time_remaining: float | None = None


@dataclass
class StandaloneTrainerState:
    """The trainer attributes the console and W&B callbacks read in a standalone run.

    A full :class:`lobotomy.cli.Trainer` owns the training loop. This run owns the loop
    itself, so it supplies only the progress fields those callbacks report.
    """

    work_dir: Path
    max_steps: int | str
    epoch: int = 1
    global_step: int = 0
    hard_stop: bool = False
    training_progress: TrainingProgress = field(default_factory=TrainingProgress)


class MetricsLogger:
    """Report console and W&B metrics for a run that owns its own loop.

    :param args: The parsed arguments. ``output``, ``steps``, ``log_interval``, and the
        ``wandb*`` fields are read.
    :param config: Run configuration to record with W&B.
    :param loss_name: Metric name the ``loss`` entry of each step is reported under.
    :param metric_names: Objective-specific metric key to display name, for the values
        beyond ``loss`` and ``grad_norm`` that the objective returns.
    :param total_steps: Known total for progress reporting, when it is known.
    """

    def __init__(
        self,
        args: Any,
        config: dict[str, Any],
        *,
        loss_name: str,
        metric_names: Mapping[str, str] | None = None,
        total_steps: int | None = None,
    ):
        self.grad_norm_name = OPTIM_GRAD_NORM_METRIC
        self.loss_name = loss_name
        self.metric_names = dict(metric_names or {})
        self.trainer = StandaloneTrainerState(
            work_dir=Path(args.output),
            max_steps=f"~{total_steps}" if total_steps is not None else args.steps,
        )
        self.console = ConsoleLoggerCallback(
            metrics_log_interval=args.log_interval,
            metrics=["train/*", "optim/*", "eval/*", "gpu_memory/*"],
        )
        self.console.trainer = self.trainer
        self.wandb = WandBCallback(
            enabled=args.wandb,
            name=args.wandb_name,
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=args.wandb_group,
            config=config,
        )
        self.wandb.trainer = self.trainer

    def start(self) -> None:
        self.wandb.pre_train()

    def log(
        self,
        step: int,
        values: Mapping[str, torch.Tensor | float],
        lr: float,
        memory: Mapping[str, float] | None = None,
        evaluation: Mapping[str, float] | None = None,
    ) -> None:
        """Log one optimizer step, including held-out scores when they are available."""
        metrics = {
            self.loss_name: float(values["loss"]),
            self.grad_norm_name: float(values["grad_norm"]),
            "optim/LR": lr,
            **{
                self.metric_names[name]: float(value)
                for name, value in values.items()
                if name in self.metric_names
            },
            **(evaluation or {}),
            **(memory or {}),
        }
        self.console.log_metrics(step, metrics)
        self.wandb.log_metrics(step, metrics)

    def close(self, error: BaseException | None = None) -> None:
        if error is not None:
            self.wandb.on_error(error)
        self.wandb.close()


def estimated_steps(
    repo_id: str,
    split: str | None,
    batch_size: int,
    step_limit: int | None,
    accumulation_steps: int = 1,
    *,
    min_rows: int = 1,
    config: str | None = None,
) -> int | None:
    """Total optimizer updates from the dataset's published row counts.

    :param min_rows: Rows a final partial microbatch needs to be usable. Training that
        drops batches below a threshold should pass that threshold, or the estimate
        counts updates that will not happen.
    :returns: The estimate, capped by ``step_limit``, or ``step_limit`` when the dataset
        does not publish row counts.
    """
    from datasets import load_dataset_builder

    if config is None:
        info = load_dataset_builder(repo_id).info
    else:
        info = load_dataset_builder(repo_id, name=config).info
    if not info.splits:
        log.warning("Dataset does not provide split row counts; total steps are unknown")
        return step_limit
    splits = [info.splits[split]] if split is not None else list(info.splits.values())
    counts = [item.num_examples for item in splits]
    if any(count is None for count in counts):
        log.warning("Dataset does not provide all split row counts; total steps are unknown")
        return step_limit
    estimate = 0
    for rows in counts:
        batches, remainder = divmod(rows, batch_size)
        microbatches = batches + (remainder >= min_rows)
        estimate += (microbatches + accumulation_steps - 1) // accumulation_steps
    return min(estimate, step_limit) if step_limit is not None else estimate


def source_groups(
    sources: Mapping[str, Any],
    batch_size: int,
    accumulation_steps: int,
    seed: int,
    collate: Callable[[list[Any]], Any],
    *,
    keep: Callable[[Any], bool] | None = None,
) -> Iterator[list[Any]]:
    """Microbatches grouped into updates that each draw from one source.

    Sources are chosen uniformly among those with data left, so uneven splits are read
    at the same rate and every source is consumed before the run ends. Every microbatch
    in an update comes from the same source, which keeps accumulation meaningful when
    sources have different row shapes.

    :param collate: Batch collation, applied after each source's own batching.
    :param keep: Whether a collated microbatch is usable. Batches it rejects are dropped
        from their group, and a source is retried until it runs out.
    """
    rng = np.random.default_rng(seed)
    active = list(sources)
    loaders = {
        name: DataLoader(source, batch_size=batch_size, collate_fn=collate, drop_last=False)
        for name, source in sources.items()
    }
    iterators: dict[str, Iterator[Any]] = {}
    while active:
        name = active[rng.integers(len(active))]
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
            if keep is not None and not keep(batch):
                continue
            group.append(batch)
        if group:
            yield group


def load_checkpoint_config(checkpoint: PathOrStr) -> dict[str, Any]:
    """Read a native checkpoint's experiment config and migrate its legacy class paths."""
    return migrate_checkpoint_config(load_experiment_config_from_checkpoint(checkpoint))


def migrate_checkpoint_config(config: dict[str, Any]) -> dict[str, Any]:
    """The entries a fine-tuning run needs, with legacy class paths migrated.

    Only the model, which is rebuilt and compared against the saved weights, and the
    tokenizer, which turns text into the IDs that model expects, are kept.
    """
    config = migrate_config(
        {"model": config["model"], "dataset": {"tokenizer": config["dataset"]["tokenizer"]}}
    )

    def remap(value: Any) -> Any:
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


def build_tokenizer(tokenizer_config: TokenizerConfig) -> Any:
    """The tokenizer a checkpoint was trained with."""
    if tokenizer_config.backend == "bytes":
        return tokenizer_config.build()
    if tokenizer_config.identifier is None:
        raise ValueError("a non-bytes tokenizer config requires an identifier")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_config.identifier)


@dataclass
class LoadedModel:
    """A checkpoint's model and tokenizer, with any ``--model.*`` overrides applied."""

    model: Transformer
    model_config: TransformerConfig
    config: dict[str, Any]
    tokenizer: Any
    tokenizer_config: TokenizerConfig


def load_model_from_checkpoint(
    checkpoint: PathOrStr,
    overrides: Mapping[str, str],
    device: torch.device,
) -> LoadedModel:
    """Build a checkpoint's model and load its weights, applying ``--model.*`` overrides.

    Weights are built on the meta device and materialized on ``device`` so that a large
    checkpoint is never allocated twice.
    """
    config = load_checkpoint_config(checkpoint)
    tokenizer_config = TokenizerConfig.from_dict(config["dataset"]["tokenizer"])
    tokenizer = build_tokenizer(tokenizer_config)
    model_config = merge_model_overrides(TransformerConfig.from_dict(config["model"]), overrides)
    config["model"] = model_config.as_config_dict()
    model = model_config.build(init_device="meta")
    model.to_empty(device=device)
    with TemporaryDirectory() as staging:
        load_model_and_optim_state(
            join_path(checkpoint, "model_and_optim"), model, work_dir=staging
        )
    if model.tie_word_embeddings:
        if not torch.equal(model.embeddings.weight, model.lm_head.w_out.weight):
            log.warning(
                "Checkpoint input and output embeddings differ; "
                "using trained input embeddings for tied weights"
            )
        model.tie_weights()
    return LoadedModel(
        model=model,
        model_config=model_config,
        config=config,
        tokenizer=tokenizer,
        tokenizer_config=tokenizer_config,
    )


def merge_model_overrides(
    model_config: TransformerConfig, overrides: Mapping[str, str]
) -> TransformerConfig:
    """Apply dotted ``--model.*`` assignments to a model config."""
    values = {key.removeprefix("model."): value for key, value in overrides.items()}
    return merge(model_config, values)


def apply_memory_options(
    model: Transformer,
    *,
    activation_checkpointing: str | None = None,
    block_interval: int | None = None,
    memory_budget: float | None = None,
    compile_model: bool = False,
    compile_mode: str = "default",
) -> None:
    """Trade compute for activation memory, in the order that keeps them composable.

    Activation checkpointing is applied first: compiling a module that is later wrapped
    for checkpointing compiles the wrong graph.
    """
    if activation_checkpointing:
        model.apply_activation_checkpointing(
            TransformerActivationCheckpointingMode(activation_checkpointing),
            block_interval=block_interval,
            activation_memory_budget=memory_budget,
        )
    if compile_model:
        model.apply_compile(mode=compile_mode)


def copy_for_reference(model: Transformer, device: torch.device) -> Transformer:
    """A frozen copy of ``model`` to score against, kept on the same device.

    Copying doubles the weight memory. Place this before :func:`apply_memory_options` so
    the copy is a plain model rather than a compiled or checkpointed one.
    """
    reference = copy.deepcopy(model)
    reference.to(device).eval().requires_grad_(False)
    return reference
