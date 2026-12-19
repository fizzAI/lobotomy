import contextlib
import logging
from collections.abc import Generator
from dataclasses import replace
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.distributed as dist
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from torch.distributed._composable.replicate import DDP
from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel
from torch.distributed.tensor import DTensor

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.data.utils import get_labels, get_patch_labels, split_batch
from lobotomy.modeling.distributed.checkpoint import merge_state_dicts, swap_param_keys
from lobotomy.modeling.distributed.parallel import (
    DataParallelType,
    build_world_mesh,
    get_dp_process_group,
)
from lobotomy.modeling.float8 import Float8Config
from lobotomy.modeling.nn.lm_head import LMHead, LMOutputWithLoss
from lobotomy.modeling.nn.transformer import LoopedTransformer, Transformer
from lobotomy.modeling.nn.transformer.config import TransformerActivationCheckpointingMode
from lobotomy.modeling.nn.transformer.parallel import (
    TransformerActivationCheckpointingConfig,
    TransformerDataParallelConfig,
    parallelize_model,
)
from lobotomy.optimizer import ScheduleFreePlusAdamW
from lobotomy.runtime.accelerator import resolve
from lobotomy.runtime.device import (
    get_default_device,
    release_memory,
)
from lobotomy.runtime.distributed import (
    get_local_tensor,
    get_reduce_divide_factor,
    get_world_size,
    is_distributed,
)
from lobotomy.runtime.logging import (
    log_once,
    warn_once,
)
from lobotomy.runtime.tensor import (
    move_to_device,
)
from lobotomy.train.optim import OptimConfig, ScheduleFreeOptimizer, SkipStepOptimizer
from lobotomy.train.optim.scheduler import Scheduler
from lobotomy.train.optim.sfplus_diagnostics import SFPlusDiagnostics, prediction_metrics

from ...common import ReduceType
from ..train_module import EvalBatchSpec, TrainModule
from .common import (
    CheckpointStateMixin,
    apply_scheduler,
    clip_grads_with_norm_,
    optimizer_step_metrics,
    record_grad_norm,
    total_grad_norm,
)
from .distillation import DistillationConfig, DistillationHeadLoss, DistillationLoss
from .gem import GemConfig, GemHeadLoss
from .patch import PatchTrainingConfig

if TYPE_CHECKING:
    from torch.distributed import DeviceMesh
    from torch.optim import Optimizer

log = logging.getLogger(__name__)


def _validate_distillation_setup(
    model: Transformer,
    teacher_model: Transformer | None,
    config: DistillationConfig,
    *,
    patch: PatchTrainingConfig | None,
    npu_graph: bool,
    float8_config: Float8Config | None,
) -> None:
    if patch is not None:
        raise OLMoConfigurationError("Distillation does not support patch training")
    if npu_graph:
        raise OLMoConfigurationError("Distillation does not support NPU graph replay")
    if float8_config is not None and float8_config.enabled:
        raise OLMoConfigurationError("Distillation does not support float8 training")
    if isinstance(model, LoopedTransformer) or model.mtp is not None:
        raise OLMoConfigurationError("Distillation does not support looped or MTP students")
    if teacher_model is None:
        raise OLMoConfigurationError("Distillation requires a teacher_model")
    if not isinstance(teacher_model, Transformer):
        raise OLMoConfigurationError("Distillation teacher must be a Transformer")
    if any(p.is_meta for p in teacher_model.parameters()):
        raise OLMoConfigurationError(
            "Distillation teacher must be materialized with loaded weights"
        )
    if isinstance(teacher_model, LoopedTransformer) or teacher_model.mtp is not None:
        raise OLMoConfigurationError("Distillation does not support looped or MTP teachers")
    if model.vocab_size != teacher_model.vocab_size:
        raise OLMoConfigurationError(
            "Distillation teacher and student must have matching vocabularies"
        )
    if not isinstance(model.lm_head, LMHead) or not isinstance(teacher_model.lm_head, LMHead):
        raise OLMoConfigurationError("Distillation requires standard LM heads")
    if config.loss == DistillationLoss.topk_kl and config.top_k > model.vocab_size:
        raise OLMoConfigurationError(
            f"Distillation top_k ({config.top_k}) exceeds vocab_size ({model.vocab_size})"
        )
    if any(isinstance(p, DTensor) for p in teacher_model.parameters()):
        raise OLMoConfigurationError(
            "Distillation teacher must be replicated on each rank, not sharded"
        )
    if {id(p) for p in model.parameters()} & {id(p) for p in teacher_model.parameters()}:
        raise OLMoConfigurationError("Distillation teacher must not share parameters with student")
    student_storage = {
        (p.device, p.untyped_storage().data_ptr())
        for p in model.parameters()
        if not p.is_meta and p.numel()
    }
    if any(
        (p.device, p.untyped_storage().data_ptr()) in student_storage
        for p in teacher_model.parameters()
        if p.numel()
    ):
        raise OLMoConfigurationError("Distillation teacher must not share storage with student")


def _validate_gem_setup(
    model: Transformer,
    config: GemConfig,
    *,
    patch: PatchTrainingConfig | None,
    distillation: DistillationConfig | None,
) -> None:
    if distillation is not None:
        raise OLMoConfigurationError("GEM cannot be combined with distillation")
    if patch is not None:
        raise OLMoConfigurationError("GEM does not support patch training")
    if model.mtp is not None:
        raise OLMoConfigurationError("GEM does not support multi-token prediction")
    if not isinstance(model.lm_head, LMHead):
        raise OLMoConfigurationError("GEM requires a standard LM head")
    if model.embeddings is None:
        raise OLMoConfigurationError("GEM requires vocabulary embeddings")
    if config.top_k > model.vocab_size:
        raise OLMoConfigurationError(
            f"GEM top_k ({config.top_k}) exceeds vocab_size ({model.vocab_size})"
        )


class TransformerTrainModule(CheckpointStateMixin, TrainModule):
    """
    A :class:`TrainModule` for any :class:`~lobotomy.modeling.nn.transformer.Transformer` model
    implementation provided by this library.

    .. tip::
        Use the :class:`TransformerTrainModuleConfig` to easily configure and build
        :class:`TransformerTrainModule` instances.

    :param model: The :class:`~lobotomy.modeling.nn.transformer.Transformer` model to train.
    :param optim: The corresponding optimizer config.
    :param rank_microbatch_size: The microbatch size *in tokens* per rank,
        i.e. the number of tokens to process at a time from each rank.

        .. note:: This must evenly divide into the global batch size by a factor of the data
            parallel world size. If this is less than the global batch divided by the data
            parallel world size then gradient accumulation is used.
    :param sfplus_diagnostics_interval: Log SF+ Adam diagnostics every N trainer steps; 0 disables.
    :param sfplus_diagnostics_prediction_tokens: Length of the optional standalone prediction probe.
    :param max_sequence_length: The maximum expected sequence length during training and evaluation.
    :param compile_model: Whether to compile to the model.
    :param compile_mode: Mode passed to :func:`torch.compile` for model regions.
    :param float8_config: Float8 configuration for the model.
    :param dp_config: Data parallel configuration for the model.
    :param ac_config: Activation checkpointing configuration for the model.
    :param z_loss_multiplier: Use Z-loss with this multiplier.
    :param autocast_precision: Enable AMP with this data type.
    :param max_grad_norm: Clip gradient norms to this value.
    :param patch: Optional patch objective and phase schedule.
    :param gem: Optional GEM embedding-mixture alignment regularization.
    :param scheduler: Optional learning rate scheduler for the optimizer.
    :param device: The device to train on.
    :param state_dict_save_opts: Can be used to override the state dict options used
        when saving a checkpoint.
    :param state_dict_load_opts: Can be used to override the state dict options used
        when loading a checkpoint.
    :param load_key_mapping: Can be used to load a checkpoint where certain parameter have
        different names.
        This dictionary should map current keys to keys in the checkpoint to be loaded.
    """

    def __init__(
        self,
        model: Transformer,
        optim: OptimConfig,
        rank_microbatch_size: int,
        max_sequence_length: int,
        compile_model: bool = False,
        float8_config: Float8Config | None = None,
        dp_config: TransformerDataParallelConfig | None = None,
        ac_config: TransformerActivationCheckpointingConfig | None = None,
        z_loss_multiplier: float | None = None,
        autocast_precision: torch.dtype | None = None,
        max_grad_norm: float | None = None,
        sfplus_diagnostics_interval: int = 0,
        sfplus_diagnostics_prediction_tokens: int = 0,
        scheduler: Scheduler | None = None,
        device: torch.device | None = None,
        state_dict_save_opts: dist_cp_sd.StateDictOptions | None = None,
        state_dict_load_opts: dist_cp_sd.StateDictOptions | None = None,
        load_key_mapping: dict[str, str] | None = None,
        label_ignore_index: int = -100,
        compile_mode: str = "default",
        npu_graph: bool = False,
        patch: PatchTrainingConfig | None = None,
        distillation: DistillationConfig | None = None,
        gem: GemConfig | None = None,
        teacher_model: Transformer | None = None,
    ):
        super().__init__()

        # Validate some options.
        if sfplus_diagnostics_interval < 0 or sfplus_diagnostics_prediction_tokens < 0:
            raise OLMoConfigurationError("SF+ diagnostic settings must be non-negative")
        if sfplus_diagnostics_prediction_tokens and not sfplus_diagnostics_interval:
            raise OLMoConfigurationError(
                "Prediction diagnostics require an SF+ diagnostics interval"
            )
        if sfplus_diagnostics_prediction_tokens and float8_config and float8_config.enabled:
            raise OLMoConfigurationError("Prediction diagnostics require a dense, non-FP8 model")
        self.sfplus_diagnostics_interval = sfplus_diagnostics_interval
        self.sfplus_diagnostics_prediction_tokens = sfplus_diagnostics_prediction_tokens
        self._sfplus_probe_input: torch.Tensor | None = None

        if rank_microbatch_size % max_sequence_length != 0:
            raise OLMoConfigurationError(
                f"'rank_microbatch_size' ({rank_microbatch_size:,d} tokens) must be divisible by "
                f"'max_sequence_length' ({max_sequence_length:,d} tokens)"
            )

        self.patch = patch
        if patch is not None and (model.mtp is not None or model.engrams):
            raise OLMoConfigurationError(
                "Patch training supports dense data parallel models without MTP or Engram"
            )
        self._optim_config = optim

        # Build world mesh.
        self.device = device or get_default_device()
        self.distillation = distillation
        self.teacher_model: Transformer | None = None
        if distillation is not None:
            _validate_distillation_setup(
                model,
                teacher_model,
                distillation,
                patch=patch,
                npu_graph=npu_graph,
                float8_config=float8_config,
            )
            assert teacher_model is not None
            self.teacher_model = teacher_model.to(self.device).eval().requires_grad_(False)
            self.teacher_model.zero_grad(set_to_none=True)
        elif teacher_model is not None:
            raise OLMoConfigurationError("teacher_model requires a distillation config")
        self.gem = gem
        if gem is not None:
            _validate_gem_setup(model, gem, patch=patch, distillation=distillation)
        self.world_mesh: DeviceMesh | None = None
        if is_distributed():
            self.world_mesh = build_world_mesh(dp=dp_config, device_type=self.device.type)
            log.info("Data parallel world size = %s", f"{get_world_size(self.dp_process_group):,d}")
        elif dp_config is not None:
            raise OLMoConfigurationError(
                "Training parallelism configs are only valid for distributed training"
            )

        if (
            ac_config is not None
            and ac_config.mode == TransformerActivationCheckpointingMode.budget
            and not compile_model
        ):
            raise OLMoConfigurationError(
                "Activation checkpointing with 'budget' mode requires compilation to be enabled"
            )

        self._npu_graph = None
        if npu_graph:
            from lobotomy.modeling.nn.transformer.npu_graph import NPUBlockGraph

            if not (
                self.device.type == "npu"
                and compile_model
                and (dp_config is None or dp_config.name == DataParallelType.ddp)
                and ac_config is None
                and autocast_precision is None
                and not (float8_config and float8_config.enabled)
            ):
                raise OLMoConfigurationError(
                    "npu_graph requires compiled single-NPU or DDP training without autocast, "
                    "FP8 or activation checkpointing"
                )
            # Validate the original dense model before replicate() adds its DDP mixin.
            self._npu_graph = NPUBlockGraph(model)

        # Parallelize model.
        self.model = parallelize_model(
            model,
            world_mesh=self.world_mesh,
            device=self.device,
            max_sequence_length=max_sequence_length,
            rank_microbatch_size=rank_microbatch_size,
            compile_model=compile_model,
            compile_mode=compile_mode,
            float8_config=float8_config,
            dp_config=dp_config,
            ac_config=ac_config,
        )
        self._model_mode: Literal["train", "eval"] | None = None

        self._dp_config = dp_config
        # Keep gradients separate from the storage overwritten by the next replay.
        self._use_stable_grad_buffers = npu_graph or (
            compile_model
            and compile_mode in ("reduce-overhead", "max-autotune")
            and resolve(self.device).supports_graph_capture
            and get_world_size() == 1
            and dp_config is None
        )
        self.label_ignore_index = label_ignore_index
        self.z_loss_multiplier = z_loss_multiplier
        self.rank_microbatch_size = rank_microbatch_size
        self.max_sequence_length = max_sequence_length
        self.autocast_precision = autocast_precision
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler
        self.state_dict_save_opts = state_dict_save_opts or dist_cp_sd.StateDictOptions(
            flatten_optimizer_state_dict=True, cpu_offload=True
        )
        self.state_dict_load_opts = state_dict_load_opts or dist_cp_sd.StateDictOptions(
            flatten_optimizer_state_dict=True, strict=True
        )
        self.load_key_mapping = load_key_mapping

        # Build optimizer(s).
        log.info("Building optimizer...")
        self.optim: Optimizer = optim.build(self.model, strict=True)
        self._sfplus_diagnostics: SFPlusDiagnostics | None = None
        if sfplus_diagnostics_interval:
            if not isinstance(self.optim, ScheduleFreePlusAdamW):
                raise OLMoConfigurationError("SF+ diagnostics require schedule_free_plus_adamw")
            self._sfplus_diagnostics = SFPlusDiagnostics(self.model, self.optim)

    def reset_patch_optimizer(self) -> None:
        """Start token training with fresh optimizer state and the current training weights."""
        self._set_model_mode("train")
        self.optim = self._optim_config.build(self.model, strict=True)
        if isinstance(self.optim, ScheduleFreeOptimizer):
            self.optim.train()
        if self._sfplus_diagnostics is not None:
            self._sfplus_diagnostics = SFPlusDiagnostics(self.model, self.optim)

    @property
    def dp_process_group(self) -> dist.ProcessGroup | None:
        return None if self.world_mesh is None else get_dp_process_group(self.world_mesh)

    @property
    def eval_batch_spec(self) -> EvalBatchSpec:
        return EvalBatchSpec(
            self.rank_microbatch_size,
            max_sequence_length=self.max_sequence_length,
        )

    @property
    def dp_config(self) -> TransformerDataParallelConfig | None:
        return self._dp_config

    @cached_property
    def world_size(self) -> int:
        return get_world_size()

    @cached_property
    def _reduce_divide_factor(self) -> float:
        return get_reduce_divide_factor(self.world_size)

    def pre_train(self):
        # Validate batch size.
        # NOTE: we run this in `pre_train()` instead of, say, `on_attach()` because callbacks
        # like `BatchSizeScheduler` may change the global batch size after the module is attached.
        if self.patch is not None:
            self._validate_patch_loader()
        dp_ws = get_world_size(self.trainer.dp_process_group)
        if self.trainer.global_batch_size % (self.rank_microbatch_size * dp_ws) != 0:
            raise OLMoConfigurationError(
                f"global batch size ({self.trainer.global_batch_size:,d}) must be divisible by "
                f"micro-batch size ({self.rank_microbatch_size:,d}) x DP world size ({dp_ws})"
            )

    def _validate_patch_loader(self):
        """Validate the patch data loader shape, batch size, and progress.

        The requirement for a transition callback is validated by the trainer (which owns the
        callback collection) in :meth:`lobotomy.cli.Trainer`'s pre-training checks.
        """
        from lobotomy.data.patch_data_loader import PatchDataLoader

        loader = self.trainer.data_loader
        if not isinstance(loader, PatchDataLoader) or (
            loader.patch_size != self.patch.size
            or loader.patch_steps != self.patch.patch_steps
            or loader.global_batch_size != self.patch.batch_size
        ):
            raise OLMoConfigurationError("Patch training requires a matching PatchDataLoader")
        if loader.steps != self.trainer.global_step:
            raise OLMoConfigurationError("Patch loader progress disagrees with trainer step")

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        load_optim = "optim" in state_dict

        if self.load_key_mapping is not None:
            swap_param_keys(state_dict, self.load_key_mapping, reverse=True, quiet=True)
        self.migrate_loaded_state_dict(state_dict)

        # NOTE: `dist_cp_sd.set_(model|optimizer)_state_dict()` doesn't respect `strict=False`
        # option with missing keys, so we have to handle that on our own.
        if not self.state_dict_load_opts.strict:
            flatten_optimizer_state_dict = (
                False if not load_optim else ("state" not in state_dict["optim"])
            )
            load_opts = replace(
                self.state_dict_load_opts, flatten_optimizer_state_dict=flatten_optimizer_state_dict
            )
            full_state_dict = self._get_state_dict(load_opts, optim=load_optim)
            merge_state_dicts(state_dict, full_state_dict)

        dist_cp_sd.set_model_state_dict(
            self.model,
            state_dict["model"],
            options=self.state_dict_load_opts,
        )
        release_memory()
        if load_optim:
            dist_cp_sd.set_optimizer_state_dict(
                self.model,
                self.optim,
                state_dict["optim"],
                options=self.state_dict_load_opts,
            )
            release_memory()

    def train_batch(self, batch: dict[str, Any], dry_run: bool = False):
        if self._use_stable_grad_buffers:
            # Allocate outside graph capture, including before the trainer's dry run.
            # Otherwise AccumulateGrad can adopt a captured backward output as .grad,
            # which a subsequent microbatch replay can overwrite.
            for group in self.optim.param_groups:
                for param in group["params"]:
                    if param.requires_grad and param.grad is None:
                        param.grad = torch.zeros_like(param)

        # Set model to train mode if it isn't already.
        self._set_model_mode("train")

        # Move before building labels and metrics so the token-sized work happens on
        # the accelerator instead of on the host.
        batch = move_to_device(batch, self.device)

        patch_size = (
            self.patch.size
            if self.patch is not None
            and (self.trainer.global_step + int(dry_run)) <= self.patch.patch_steps
            else 1
        )
        # Generate labels.
        if "labels" not in batch:
            batch["labels"] = (
                get_patch_labels(batch, patch_size, self.label_ignore_index)
                if patch_size > 1
                else get_labels(batch, label_ignore_index=self.label_ignore_index)
            )

        # Calculate how many tokens will be used in the loss.
        batch_num_tokens = batch["labels"].numel()
        batch_num_tokens_per_instance = batch["labels"].shape[1]
        batch_num_tokens_for_loss = move_to_device(
            (batch["labels"] != self.label_ignore_index).sum(), self.device
        )

        # Record percentage of masked labels.
        self.record_metric(
            "train/masked labels (%)",  # just a proportion, not a percentage
            (batch_num_tokens - batch_num_tokens_for_loss) / batch_num_tokens,
            ReduceType.mean,
        )

        # Record percentage of masked instances.
        if (instance_mask := batch.get("instance_mask")) is not None:
            self.record_metric(
                "train/masked instances (%)",  # just a proportion, not a percentage
                (~instance_mask).float().mean(),
                ReduceType.mean,
            )

            # WARN: When we mask out instances with the instance filter, we count those tokens
            # for the loss anyways. They will count as tokens with a zero loss. This means we
            # get an artificially *low* loss for these batches. But it is really hard (and slow)
            # to do this properly in a distributed setup. We add back in the full number of tokens
            # for the loss so that each rank contributes to the loss calculation fairly.
            if self.patch is None:
                batch_num_tokens_for_loss += (~instance_mask).sum() * batch_num_tokens_per_instance

        if self.patch is not None:
            batch_num_tokens_for_loss = batch_num_tokens_for_loss.float()
            if self.dp_process_group is not None:
                dist.all_reduce(batch_num_tokens_for_loss, group=self.dp_process_group)
                batch_num_tokens_for_loss /= get_world_size(self.dp_process_group)
            batch_num_tokens_for_loss = batch_num_tokens_for_loss.clamp_min(1)
            self.record_metric("patch size", patch_size, namespace="train")
            self.record_metric(
                "raw tokens",
                batch["input_ids"].numel() * get_world_size(self.dp_process_group),
                namespace="train",
            )
            self.record_metric(
                "model positions",
                batch["input_ids"].numel() * get_world_size(self.dp_process_group) // patch_size,
                namespace="train",
            )

        # Batch losses to record.
        ce_batch_loss = move_to_device(torch.tensor(0.0), self.device)
        objective_batch_loss = move_to_device(torch.tensor(0.0), self.device)
        kl_batch_loss: torch.Tensor | None = None
        if self.distillation is not None:
            kl_batch_loss = move_to_device(torch.tensor(0.0), self.device)
        gem_batch_loss: torch.Tensor | None = None
        if self.gem is not None:
            gem_batch_loss = move_to_device(torch.tensor(0.0), self.device)
        z_batch_loss: torch.Tensor | None = None
        if self.z_loss_multiplier is not None:
            z_batch_loss = move_to_device(torch.tensor(0.0), self.device)

        # Split into micro-batches.
        if self.rank_microbatch_size < (seq_len := batch["input_ids"].shape[1] // patch_size):
            raise RuntimeError(
                f"Microbatch size ({self.rank_microbatch_size}) is too small relative to "
                f"sequence length ({seq_len})"
            )
        micro_batches = split_batch(batch, self.rank_microbatch_size // seq_len)
        num_micro_batches = len(micro_batches)

        loop_generator: torch.Generator | None = None
        if isinstance(self.model, LoopedTransformer):
            # Seeding per step keeps ranks in sync and reproduces exactly on resume.
            loop_generator = torch.Generator().manual_seed(
                self.model.loop.sample_seed + self.trainer.global_step
            )
        loop_counts_seen: list[int] = []
        ce_loss_by_loop_count: dict[int, torch.Tensor] = {}

        # Train one micro-batch at a time.
        for micro_batch_idx, micro_batch in enumerate(micro_batches):
            with self._train_microbatch_context(micro_batch_idx, num_micro_batches):
                input_ids, labels, model_kwargs = self._prepare_batch(micro_batch)
                # The blocks see the same residual shape in both phases: patch training pools
                # patch_size raw tokens into one position after embedding, so the captured graph
                # serves patch and token micro-batches alike. Only the loss differs.
                if self._npu_graph is not None:
                    model_kwargs["block_graph"] = self._npu_graph
                if patch_size > 1:
                    model_kwargs["patch_size"] = patch_size
                    if (mask := model_kwargs.get("attention_mask")) is not None:
                        model_kwargs["patch_mask"] = mask.bool()
                if (
                    not dry_run
                    and micro_batch_idx == 0
                    and self._sample_sfplus_diagnostics()
                    and self.sfplus_diagnostics_prediction_tokens
                ):
                    # Standalone prefix probe: intentionally does not replay packing metadata.
                    self._sfplus_probe_input = (
                        input_ids[:1, : self.sfplus_diagnostics_prediction_tokens].detach().clone()
                    )

                num_loops = (
                    self.model.sample_num_loops(loop_generator)
                    if loop_generator is not None
                    else None
                )
                if num_loops is not None:
                    model_kwargs["num_loops"] = num_loops
                    loop_counts_seen.append(num_loops)

                # Run forward pass, get losses.
                kl_loss: torch.Tensor | None = None
                gem_loss: torch.Tensor | None = None
                if self.distillation is None and self.gem is None:
                    _, loss, ce_loss, z_loss = self.model_forward(
                        input_ids,
                        labels=labels,
                        ignore_index=self.label_ignore_index,
                        loss_reduction="sum",
                        z_loss_multiplier=self.z_loss_multiplier,
                        loss_div_factor=batch_num_tokens_for_loss,
                        return_logits=False,
                        **model_kwargs,
                    )
                elif self.distillation is not None:
                    head_loss = self._distillation_head_loss(
                        input_ids, labels, model_kwargs, batch_num_tokens_for_loss
                    )
                    _, loss, ce_loss, z_loss = self.model_forward(
                        input_ids, hidden_loss=head_loss, **model_kwargs
                    )
                    kl_loss = head_loss.kl_loss
                    assert kl_loss is not None
                else:
                    gem_head_loss = self._gem_head_loss(labels, batch_num_tokens_for_loss)
                    _, loss, ce_loss, z_loss = self.model_forward(
                        input_ids, hidden_loss=gem_head_loss, **model_kwargs
                    )
                    gem_loss = gem_head_loss.gem_loss
                    assert gem_loss is not None

                # Update the total optimization objective and its logged components.
                local_ce_loss = get_local_tensor(ce_loss.detach())
                objective_batch_loss += get_local_tensor(loss.detach())
                ce_batch_loss += local_ce_loss
                if kl_loss is not None:
                    assert kl_batch_loss is not None
                    kl_batch_loss += get_local_tensor(kl_loss.detach())
                if gem_loss is not None:
                    assert gem_batch_loss is not None
                    gem_batch_loss += get_local_tensor(gem_loss.detach())
                if num_loops is not None:
                    loop_count_ce_loss = ce_loss_by_loop_count.setdefault(
                        num_loops, move_to_device(torch.tensor(0.0), self.device)
                    )
                    loop_count_ce_loss.add_(local_ce_loss)
                del ce_loss
                if z_batch_loss is not None:
                    assert z_loss is not None
                    z_batch_loss += get_local_tensor(z_loss.detach())
                    del z_loss

                # Run backward pass.
                loss.backward()
                del loss

        del batch  # In case this helps with memory utilization.

        self.model.post_batch(dry_run=dry_run)

        if dry_run:
            self.model.reset_auxiliary_metrics()
            return

        # Record loss metrics.
        if isinstance(self.optim, SkipStepOptimizer):
            # Need to reduce the loss right away for the SkipStepOptimizer.
            components = [ce_batch_loss, objective_batch_loss]
            if kl_batch_loss is not None:
                components.append(kl_batch_loss)
            if gem_batch_loss is not None:
                components.append(gem_batch_loss)
            optimizer_losses = torch.stack(components)
            if is_distributed():
                optimizer_losses.div_(self._reduce_divide_factor)
                dist.all_reduce(optimizer_losses)
                optimizer_losses.div_(self.world_size)
                optimizer_losses.mul_(self._reduce_divide_factor)
            ce_batch_loss, objective_batch_loss = optimizer_losses[:2]
            index = 2
            if kl_batch_loss is not None:
                kl_batch_loss = optimizer_losses[index]
                index += 1
            if gem_batch_loss is not None:
                gem_batch_loss = optimizer_losses[index]
            self.record_ce_loss(ce_batch_loss)
            if kl_batch_loss is not None:
                self.record_metric("distillation KL", kl_batch_loss, namespace="train")
            if gem_batch_loss is not None:
                self.record_metric("GEM loss", gem_batch_loss, namespace="train")
            self.optim.latest_loss = objective_batch_loss
        else:
            self.record_ce_loss(ce_batch_loss, ReduceType.mean)
            if kl_batch_loss is not None:
                self.record_metric(
                    "distillation KL", kl_batch_loss, ReduceType.mean, namespace="train"
                )
            if gem_batch_loss is not None:
                self.record_metric("GEM loss", gem_batch_loss, ReduceType.mean, namespace="train")
        if z_batch_loss is not None:
            assert self.z_loss_multiplier is not None
            self.record_metric(
                "Z loss",
                z_batch_loss,
                ReduceType.mean,
                namespace="train",
            )
            self.record_metric(
                "Z loss unscaled",
                z_batch_loss / self.z_loss_multiplier,
                ReduceType.mean,
                namespace="train",
            )

        if loop_counts_seen:
            self.record_metric(
                "num loops",
                sum(loop_counts_seen) / len(loop_counts_seen),
                ReduceType.mean,
                namespace="train",
            )
            for num_loops, loop_count_ce_loss in sorted(ce_loss_by_loop_count.items()):
                self.record_metric(
                    f"CE loss ({num_loops} loops)",
                    loop_count_ce_loss,
                    ReduceType.mean,
                    namespace="train",
                )

        # And additional metrics.
        for metric_name, (metric_val, reduction) in self.model.compute_auxiliary_metrics(
            reset=True
        ).items():
            self.record_metric(
                metric_name,
                metric_val,
                reduction,
                namespace="train",
            )

    def eval_batch(
        self,
        batch: dict[str, Any],
        labels: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor | LMOutputWithLoss:
        input_ids, labels, model_kwargs = self._prepare_batch(batch, labels)

        self._set_model_mode("eval")

        if num_loops is not None:
            model_kwargs["num_loops"] = num_loops

        with self._eval_batch_context():
            return self.model_forward(
                input_ids,
                labels=labels,
                ignore_index=self.label_ignore_index,
                loss_reduction="none",
                return_logits=True,
                **model_kwargs,
            )

    def optim_step(self):
        if isinstance(self.optim, ScheduleFreeOptimizer):
            total_steps = self.trainer.max_steps
            if self.patch is not None:
                total_steps = (
                    self.patch.token_steps
                    if self.trainer.global_step > self.patch.patch_steps
                    else self.patch.patch_steps
                )
            self.optim.set_total_steps(total_steps)

        # Maybe clip gradients.
        if self.max_grad_norm is not None:
            grad_norm = self._clip_grad_norm(self.max_grad_norm)
            record_grad_norm(self.trainer, [self.optim], grad_norm, self.max_grad_norm)

        # Maybe adjust learning rate.
        if self.scheduler is not None:
            apply_scheduler(
                self.trainer,
                [self.optim],
                self.scheduler,
                scheduler_view=self._scheduler_view(),
            )

        # Instrument the actual, accumulated and clipped production gradient.
        diagnostic = self._sfplus_diagnostics if self._sample_sfplus_diagnostics() else None
        diagnostic_ready = diagnostic is not None and diagnostic.before_step()
        probe_before = self._sfplus_probe_logits() if diagnostic_ready else None

        # Step optimizer.
        self.optim.step()
        if diagnostic_ready:
            assert diagnostic is not None
            for name, value in diagnostic.after_step().items():
                self.record_metric(name, value, reduce_type=None, namespace="optim/sfplus")
        for metric_name, metric_value in optimizer_step_metrics(self.optim).items():
            self.record_metric(metric_name, metric_value, namespace="optim")

        self.model.post_optim_step()
        if probe_before is not None:
            probe_after = self._sfplus_probe_logits()
            assert probe_after is not None
            for name, value in prediction_metrics(probe_before, probe_after).items():
                self.record_metric(name, value, ReduceType.mean, namespace="optim/sfplus")
        self._sfplus_probe_input = None

    def _scheduler_view(self):
        """The trainer the scheduler reads, rebased onto the token phase after patching."""
        if self.patch is None:
            return self.trainer

        from types import SimpleNamespace

        token_phase = self.trainer.global_step > self.patch.patch_steps
        return SimpleNamespace(
            global_step=self.trainer.global_step - (self.patch.patch_steps if token_phase else 0),
            max_steps=self.patch.token_steps if token_phase else self.patch.patch_steps,
            global_train_tokens_seen=self.trainer.global_train_tokens_seen
            - (self.patch.patch_tokens if token_phase else 0),
            max_tokens=self.patch.total_tokens - self.patch.patch_tokens
            if token_phase
            else self.patch.patch_tokens,
        )

    def _sample_sfplus_diagnostics(self) -> bool:
        return bool(
            self.sfplus_diagnostics_interval
            and self.trainer.global_step % self.sfplus_diagnostics_interval == 0
        )

    @torch.no_grad()
    def _sfplus_probe_logits(self) -> torch.Tensor | None:
        if self._sfplus_probe_input is None:
            return None
        # Preserve RNG and all module modes, and never swap optimizer x/y states.
        modes = [(module, module.training) for module in self.model.modules()]
        devices = resolve(self.device).fork_rng_devices(self.device)
        try:
            with torch.random.fork_rng(devices=devices):
                self.model.eval()
                logits = self.model_forward(self._sfplus_probe_input)
                assert isinstance(logits, torch.Tensor)
                return get_local_tensor(logits).detach().float().clone()
        finally:
            for module, mode in modes:
                module.training = mode

    def zero_grads(self):
        self.optim.zero_grad(set_to_none=not self._use_stable_grad_buffers)

    def _teacher_hidden_states(
        self, input_ids: torch.Tensor, model_kwargs: dict[str, Any]
    ) -> torch.Tensor:
        if self.teacher_model is None:
            raise RuntimeError("Distillation teacher is not available")
        with torch.no_grad(), self._model_forward_context():
            hidden = self.teacher_model(
                input_ids,
                labels=None,
                compute_mtp=False,
                return_hidden_states=True,
                apply_head_norm=False,
                **model_kwargs,
            )
        if not isinstance(hidden, torch.Tensor):
            raise TypeError("Distillation teacher did not return hidden states")
        return hidden

    def _distillation_head_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None,
        model_kwargs: dict[str, Any],
        denominator: torch.Tensor | float,
    ) -> DistillationHeadLoss:
        if self.distillation is None or self.teacher_model is None:
            raise RuntimeError("Distillation is not configured")
        if labels is None:
            raise RuntimeError("Distillation requires labels")
        lm_head = self.model.lm_head
        teacher_lm_head = self.teacher_model.lm_head
        if not isinstance(lm_head, LMHead) or not isinstance(teacher_lm_head, LMHead):
            raise OLMoConfigurationError("Distillation requires standard LM heads")
        return DistillationHeadLoss(
            student_lm_head=lm_head,
            teacher_lm_head=teacher_lm_head,
            teacher_hidden=self._teacher_hidden_states(input_ids, model_kwargs),
            labels=labels,
            config=self.distillation,
            ignore_index=self.label_ignore_index,
            denominator=denominator,
            z_loss_multiplier=self.z_loss_multiplier,
            vocab_size=self.model.vocab_size,
        )

    def _gem_head_loss(
        self,
        labels: torch.Tensor | None,
        denominator: torch.Tensor | float,
    ) -> GemHeadLoss:
        if self.gem is None:
            raise RuntimeError("GEM is not configured")
        if labels is None:
            raise RuntimeError("GEM requires labels")
        lm_head = self.model.lm_head
        if not isinstance(lm_head, LMHead):
            raise OLMoConfigurationError("GEM requires a standard LM head")
        if self.model.embeddings is None:
            raise OLMoConfigurationError("GEM requires vocabulary embeddings")
        return GemHeadLoss(
            lm_head=lm_head,
            embedding=self.model.embeddings,
            labels=labels,
            config=self.gem,
            ignore_index=self.label_ignore_index,
            denominator=denominator,
            z_loss_multiplier=self.z_loss_multiplier,
            vocab_size=self.model.vocab_size,
        )

    def model_forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs
    ) -> torch.Tensor | LMOutputWithLoss:
        """
        Run a forward pass on a micro-batch, returning the logits.
        """
        if self._use_stable_grad_buffers and self._npu_graph is None:
            # A full model forward/backward is one graph iteration, even when blocks
            # and the shared main/MTP head are compiled separately.
            torch.compiler.cudagraph_mark_step_begin()
        with self._model_forward_context():
            return self.model(input_ids, labels=labels, **kwargs)

    @lru_cache  # noqa: B019 - matches the abstract method's cached interface
    def num_flops_per_token(self, seq_len: int) -> int | None:
        try:
            return self.model.num_flops_per_token(seq_len)
        except NotImplementedError as ex:
            warn_once(f"Unable to estimate num flops per token: {ex}")
            return None

    def global_num_flops_in_batch(self, batch: dict[str, Any]) -> int | None:
        global_num_tokens = self.trainer.data_loader.global_num_tokens_in_batch(batch)
        if global_num_tokens is None:
            return None
        patch_size = (
            self.patch.size
            if self.patch is not None and self.trainer.global_step <= self.patch.patch_steps
            else 1
        )
        global_num_tokens //= patch_size
        flops_per_token = self.num_flops_per_token(
            seq_len=batch["input_ids"].shape[1] // patch_size
        )
        return flops_per_token * global_num_tokens if flops_per_token is not None else None

    @contextlib.contextmanager
    def _train_microbatch_context(
        self, micro_batch_idx: int, num_micro_batches: int
    ) -> Generator[None, None, None]:
        is_last_mb = micro_batch_idx == num_micro_batches - 1
        with contextlib.ExitStack() as stack:
            if isinstance(self.model, FSDPModule):
                assert self.dp_config is not None
                # On the last backward FSDP waits on pending gradient reduction and clears
                # internal data structures for backward prefetching.
                self.model.set_is_last_backward(is_last_mb)
                # For HSDP we can delay the gradients all-reduce until the final micro-batch.
                if self.dp_config.name == DataParallelType.hsdp:
                    self.model.set_requires_all_reduce(is_last_mb)
            elif isinstance(self.model, DDP) and not is_last_mb:
                # replicate() adds its own DDP mixin, not nn.parallel.DistributedDataParallel.
                self.model.set_requires_gradient_sync(False)
                stack.callback(self.model.set_requires_gradient_sync, True)

            yield

    @contextlib.contextmanager
    def _eval_batch_context(self) -> Generator[None, None, None]:
        with contextlib.ExitStack() as stack:
            stack.enter_context(torch.no_grad())
            yield

    @contextlib.contextmanager
    def _model_forward_context(self) -> Generator[None, None, None]:
        with contextlib.ExitStack() as stack:
            if self.autocast_precision is not None:
                stack.enter_context(torch.autocast(self.device.type, dtype=self.autocast_precision))
            yield

    def _get_state_dict(
        self, sd_options: dist_cp_sd.StateDictOptions, optim: bool = True
    ) -> dict[str, Any]:
        has_train_eval_swap = isinstance(self.optim, ScheduleFreeOptimizer)
        was_train = has_train_eval_swap and self.optim.train_mode
        if has_train_eval_swap:
            # Save the model at the evaluation point x, not the query point z/y.
            self.optim.eval()
        try:
            model_state_dict = dist_cp_sd.get_model_state_dict(self.model, options=sd_options)
            if has_train_eval_swap:
                model_state_dict = {key: value.clone() for key, value in model_state_dict.items()}
        finally:
            if was_train:
                self.optim.train()

        state_dict: dict[str, Any] = {
            "model": model_state_dict,
        }
        if optim:
            state_dict["optim"] = dist_cp_sd.get_optimizer_state_dict(
                self.model, self.optim, options=sd_options
            )
        return state_dict

    def _clip_grad_norm(
        self, max_grad_norm: float, norm_type: float = 2.0, foreach: bool | None = None
    ) -> torch.Tensor:
        if isinstance(self.model, FullyShardedDataParallel):
            return self.model.clip_grad_norm_(max_grad_norm)

        parameters = list(self.model.parameters())
        total_norm = total_grad_norm(parameters, norm_type=norm_type, foreach=foreach)
        clip_grads_with_norm_(parameters, max_grad_norm, total_norm, foreach=foreach)
        return total_norm

    def _prepare_batch(
        self, batch: dict[str, Any], labels: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        input_ids = batch.pop("input_ids")
        labels = labels if labels is not None else batch.pop("labels", None)
        if "doc_lens" in batch and "max_doc_lens" in batch:
            log_once(log, "intra-document masking enabled")
        return input_ids, labels, batch

    def _set_model_mode(self, mode: Literal["train", "eval"]):
        if self._model_mode != mode:
            if mode == "train":
                self.model.train()
                if isinstance(self.optim, ScheduleFreeOptimizer):
                    self.optim.train()
            elif mode == "eval":
                self.model.eval()
                if isinstance(self.optim, ScheduleFreeOptimizer):
                    self.optim.eval()
            else:
                raise ValueError(f"Invalid model mode: {mode}")
            self._model_mode = mode
