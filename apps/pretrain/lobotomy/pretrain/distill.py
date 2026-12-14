"""Load a frozen teacher checkpoint for Fizz distillation."""

import logging
from typing import cast

import torch

from lobotomy.cli.checkpoint import Checkpointer
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.data import TokenizerConfig
from lobotomy.io import file_exists, join_path
from lobotomy.modeling.distributed.checkpoint import (
    load_experiment_config_from_checkpoint,
    load_model_and_optim_state,
)
from lobotomy.modeling.nn.transformer import Transformer, TransformerConfig
from lobotomy.runtime.accelerator import resolve

from .config import FizzConfig

log = logging.getLogger(__name__)


def resolve_teacher_checkpoint(path: str) -> str:
    """Resolve a checkpoint step directory or find the latest step in a run folder."""
    if not any(file_exists(join_path(path, p)) for p in (".metadata", "model_and_optim/.metadata")):
        path = Checkpointer.latest_checkpoint(path)
    return path


def _align_teacher_config(
    teacher_config: TransformerConfig, student_config: TransformerConfig, student_backend
) -> None:
    """Use the student runtime's parameter dtype, residual dtype, and attention backend."""
    target_dtype = student_config.dtype
    residual_dtype = student_config.residual_dtype

    def override(c):
        if hasattr(c, "dtype"):
            c.dtype = target_dtype
        if hasattr(c, "residual_dtype"):
            c.residual_dtype = residual_dtype
        mixer = getattr(c, "sequence_mixer", None) or getattr(c, "attention", None) or c
        if student_backend is not None and hasattr(mixer, "backend"):
            mixer.backend = student_backend

    teacher_config.apply(override)


def load_teacher_model(config: FizzConfig, device: torch.device) -> Transformer:
    """Build the configured teacher, load its checkpoint, and freeze it for training."""
    recipe = config.recipe.distill
    if recipe is None or not recipe.teacher:
        raise OLMoConfigurationError("Distillation requires recipe.distill.teacher")
    checkpoint = resolve_teacher_checkpoint(recipe.teacher)
    checkpoint_config = load_experiment_config_from_checkpoint(checkpoint)
    dataset = checkpoint_config.get("dataset")
    if not isinstance(dataset, dict) or "tokenizer" not in dataset:
        raise OLMoConfigurationError(
            "Teacher checkpoint config must include dataset.tokenizer metadata"
        )
    teacher_tokenizer = TokenizerConfig.from_dict(dataset["tokenizer"])
    if teacher_tokenizer != config.dataset.tokenizer:
        raise OLMoConfigurationError(
            "Distillation teacher and student must use identical tokenizer metadata"
        )
    student_config = cast("TransformerConfig", config.model)
    teacher_config = TransformerConfig.from_dict(checkpoint_config["model"])
    if teacher_config.loop is not None:
        raise OLMoConfigurationError("Distillation does not support looped teachers")
    if teacher_config.mtp is not None:
        raise OLMoConfigurationError("Distillation does not support MTP teachers")
    if teacher_config.vocab_size != student_config.vocab_size:
        raise OLMoConfigurationError(
            f"Teacher vocab size ({teacher_config.vocab_size:,d}) does not match "
            f"student vocab size ({student_config.vocab_size:,d})"
        )
    student_backend = getattr(
        student_config.resolved_block_configs[0].sequence_mixer, "backend", None
    )
    _align_teacher_config(teacher_config, student_config, student_backend)

    devices = resolve(device).fork_rng_devices(device)
    with torch.random.fork_rng(devices=devices):
        teacher = teacher_config.build(init_device="meta")
        teacher.init_weights(device=device, max_seq_len=config.train_module.max_sequence_length)
        load_model_and_optim_state(
            join_path(checkpoint, "model_and_optim"),
            teacher,
            work_dir=config.trainer.work_dir,
        )
        if teacher.tie_word_embeddings:
            if not torch.equal(teacher.embeddings.weight, teacher.lm_head.w_out.weight):
                log.warning(
                    "Teacher checkpoint input and output embeddings differ; "
                    "using trained input embeddings for tied weights"
                )
            teacher.tie_weights()
    teacher.eval().requires_grad_(False)
    teacher.zero_grad(set_to_none=True)
    if config.train_module.compile_model:
        teacher.apply_compile(mode=config.train_module.compile_mode, device=device)
    log.info(
        "Loaded frozen distillation teacher from %s: %d parameters, dtype=%s",
        checkpoint,
        sum(p.numel() for p in teacher.parameters()),
        teacher.dtype,
    )
    return teacher
