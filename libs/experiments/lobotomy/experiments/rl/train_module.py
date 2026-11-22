"""Local, outcome-reward policy training for OLMo transformers."""

import copy
import math
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, overload

import torch
from torch import nn
from torch.distributed.checkpoint.metadata import Metadata
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.generate import GenerationConfig, TransformerGenerationModule
from lobotomy.modeling.nn.attention import Attention
from lobotomy.modeling.nn.rope import RotaryEmbeddingBase
from lobotomy.modeling.nn.transformer import Transformer
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.distributed import get_world_size
from lobotomy.runtime.dtypes import DType
from lobotomy.runtime.tensor import move_to_device
from lobotomy.train.optim import OptimConfig, ScheduleFreeOptimizer, SkipStepOptimizer
from lobotomy.train.optim.scheduler import Scheduler
from lobotomy.train.train_module import (
    BasicTrainModule,
    EvalBatchSizeUnit,
    EvalBatchSpec,
    TrainModuleConfig,
)

from .loss import RLAlgorithm, group_advantages, overlong_penalty, policy_loss
from .rewards import RewardBatch, RewardSpec, RewardTokenizer, evaluate_rewards
from .rollout import RolloutBatch


class _PolicyGenerator(TransformerGenerationModule):
    # The normal generation constructor calls parallelize_model(), which initializes
    # weights. This adapter borrows an already materialized policy instead.
    def __init__(self, model: Transformer, config: GenerationConfig, device: torch.device):
        self.model = model
        self.device = device
        self._generation_config = config
        self._model_mode = None


def _validate_local_model(model: nn.Module):
    if get_world_size() != 1:
        raise OLMoConfigurationError("RL training currently requires world size 1")
    if any(isinstance(p, DTensor) for p in model.parameters()):
        raise OLMoConfigurationError("RL training does not support sharded model parameters")
    for part in model.modules():
        if (
            isinstance(part, (nn.parallel.DistributedDataParallel, nn.DataParallel))
            or any(
                getattr(part, flag, False)
                for flag in ("pp_enabled", "tp_enabled", "cp_enabled", "ep_enabled")
            )
            or any(
                getattr(part, mesh, None) is not None
                for mesh in ("_cp_load_balancer", "_ep_mesh", "_dp_mesh")
            )
        ):
            raise OLMoConfigurationError("RL training does not support parallelized models")


@dataclass
class RLTrainModuleConfig(TrainModuleConfig):
    """Configure single-device group-relative policy optimization.

    ``microbatch_size`` is measured in completion sequences. Generation must use
    stochastic, full-support sampling with a finite ``max_new_tokens``. Cached
    generation batches variable-length prompts using left padding; training and
    teacher/reference scoring run with right padding.
    Clipping and overlong defaults are selected by ``algorithm``; explicit values
    override them. Runtime rewards and the tokenizer are passed to :meth:`build`.
    """

    optim: OptimConfig
    generation: GenerationConfig
    algorithm: RLAlgorithm = RLAlgorithm.grpo
    group_size: int = 8
    microbatch_size: int = 2
    generation_batch_size: int | None = None
    """Sequences generated together; defaults to the training microbatch size."""
    max_sequence_length: int = 4096
    clip_low: float | None = None
    clip_high: float | None = None
    kl_coef: float = 0.0
    max_grad_norm: float | None = 1.0
    scheduler: Scheduler | None = None
    autocast_precision: DType | None = None
    """Forward-pass precision. Low-precision input models infer this automatically;
    trainable parameters and optimizer state are kept in FP32."""
    overlong_buffer: int | None = None
    overlong_weight: float | None = None
    mask_truncated_completions: bool = False

    def __post_init__(self):
        self.algorithm = RLAlgorithm(self.algorithm)
        min_group_size = 1 if self.algorithm == RLAlgorithm.opd else 2
        if (
            self.group_size < min_group_size
            or self.microbatch_size < 1
            or (self.generation_batch_size is not None and self.generation_batch_size < 1)
            or self.max_sequence_length < 2
        ):
            raise OLMoConfigurationError(
                f"group_size >= {min_group_size} and positive microbatch/context sizes required"
            )
        g = self.generation
        if (
            not g.do_sample
            or not math.isfinite(g.temperature)
            or g.temperature <= 0
            or g.top_k != -1
            or g.top_p != 1.0
        ):
            raise OLMoConfigurationError(
                "RL generation requires positive temperature, top_k=-1, top_p=1"
            )
        if g.max_new_tokens is None:
            raise OLMoConfigurationError("RL generation requires max_new_tokens")
        if g.max_new_tokens >= self.max_sequence_length:
            raise OLMoConfigurationError("completion budget must leave room for a prompt")
        low, high = self.clipping
        buffer, weight = self.overlong
        if (
            not (0 < low < 1)
            or not (high > 0)
            or not all(math.isfinite(v) and v >= 0 for v in (self.kl_coef, weight, high))
        ):
            raise OLMoConfigurationError("invalid clipping, KL, or overlong coefficient")
        if not 0 < buffer <= g.max_new_tokens:
            raise OLMoConfigurationError("overlong buffer must fit in the completion budget")
        if self.max_grad_norm is not None and (
            not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
        ):
            raise OLMoConfigurationError("max_grad_norm must be positive and finite")

    @property
    def clipping(self) -> tuple[float, float]:
        """Resolve clipping defaults without preventing later algorithm overrides."""
        low, high = {
            RLAlgorithm.grpo: (0.2, 0.2),
            RLAlgorithm.gspo: (3e-4, 4e-4),
            RLAlgorithm.dapo: (0.2, 0.28),
            RLAlgorithm.opd: (0.2, 0.2),  # Not used by the unclipped OPD objective.
        }[self.algorithm]
        return (
            low if self.clip_low is None else self.clip_low,
            high if self.clip_high is None else self.clip_high,
        )

    @property
    def overlong(self) -> tuple[int, float]:
        """Resolve the overlong buffer and reward weight for this preset."""
        assert self.generation.max_new_tokens is not None
        weight = (
            (1.0 if self.algorithm == RLAlgorithm.dapo else 0.0)
            if self.overlong_weight is None
            else self.overlong_weight
        )
        buffer = (
            max(1, math.ceil(self.generation.max_new_tokens * 0.2))
            if self.overlong_buffer is None
            else self.overlong_buffer
        )
        return buffer, weight

    def build(
        self,
        model: Transformer,
        device: torch.device | None = None,
        *,
        tokenizer: RewardTokenizer,
        rewards: Sequence[RewardSpec],
        reference_model: Transformer | None = None,
    ) -> "RLTrainModule":
        """Build the policy module without reinitializing materialized model weights.

        :param reference_model: Frozen KL reference; defaults to an initial-policy
            copy when KL is enabled. Saved references are restored on resume.
        """
        if self.algorithm == RLAlgorithm.opd:
            raise OLMoConfigurationError("use OPDTrainModuleConfig to supply an OPD teacher")
        return RLTrainModule(
            model, self, tokenizer, rewards, device=device, reference_model=reference_model
        )


class RLTrainModule(BasicTrainModule):
    """Generate, reward, and optimize groups of completions on one device.

    Use with :class:`RLTrainer`. ``train_batch`` consumes ``{'rollout': RolloutBatch}``
    and computes gradients for one full rollout update; it never steps the optimizer.
    Evaluation retains the ordinary language-model logits/per-token CE interface.
    """

    def __init__(
        self,
        model: Transformer,
        config: RLTrainModuleConfig,
        tokenizer: RewardTokenizer,
        rewards: Sequence[RewardSpec],
        *,
        device: torch.device | None = None,
        reference_model: Transformer | None = None,
    ):
        _validate_local_model(model)
        self.config = copy.deepcopy(config)
        self.config.__post_init__()
        config = self.config
        if any(not isinstance(block.attention, Attention) for block in model.blocks.values()):
            raise OLMoConfigurationError(
                "RL generation currently requires standard Attention blocks"
            )
        self.clip_low, self.clip_high = config.clipping
        self.overlong_buffer, self.overlong_weight = config.overlong
        self.tokenizer = tokenizer
        self.rewards = list(rewards)
        if len({r.name for r in rewards}) != len(rewards) or (
            config.algorithm != RLAlgorithm.opd and not any(r.weight for r in rewards)
        ):
            raise OLMoConfigurationError(
                "rewards require unique names and at least one nonzero weight"
            )
        if any(not r.name or "/" in r.name or not math.isfinite(r.weight) for r in rewards):
            raise OLMoConfigurationError(
                "reward names must be nonempty without '/', and weights finite"
            )
        self.device = device or get_default_device()
        if config.generation.use_cache:
            if model.engrams:
                raise OLMoConfigurationError("Engram models require uncached RL generation")
            for block in model.blocks.values():
                block.attention.backend.assert_supports_kv_cache()
        if any(p.is_meta for p in model.parameters()):
            model.init_weights(device=self.device, max_seq_len=config.max_sequence_length)
        else:
            model.to(self.device)
        # Preserve small updates in the actual parameters, not only in temporary
        # optimizer arithmetic. Optimizer moments inherit these FP32 dtypes.
        parameter_dtype = next(model.parameters()).dtype
        if config.autocast_precision is None and parameter_dtype in (
            torch.bfloat16,
            torch.float16,
        ):
            config.autocast_precision = DType.from_pt(parameter_dtype)
        model.float()
        # Generate under inference_mode only after the training RoPE buffers exist;
        # inference tensors created by a cold cache cannot be saved for backward.
        with torch.no_grad():
            for part in model.modules():
                if isinstance(part, RotaryEmbeddingBase) and any(
                    torch.is_inference(value) for value in part._cache.values()
                ):
                    part._cache.clear()
            model.get_rope_buffers(config.max_sequence_length, device=self.device)
        optim = config.optim.build(model)
        if isinstance(optim, (ScheduleFreeOptimizer, SkipStepOptimizer)):
            raise OLMoConfigurationError(
                "RL does not yet support schedule-free or skip-step optimizers"
            )
        super().__init__(
            model,
            optim,
            rank_microbatch_size=config.microbatch_size,
            max_grad_norm=config.max_grad_norm,
        )
        self.reference_model = None
        self._reference_from_policy = reference_model is None
        self._loaded_without_reference = False
        if config.kl_coef:
            if reference_model is model:
                raise OLMoConfigurationError("reference model must be distinct from the policy")
            self.reference_model = (
                reference_model if reference_model is not None else copy.deepcopy(model)
            )
            _validate_local_model(self.reference_model)
            if any(p.is_meta for p in self.reference_model.parameters()):
                raise OLMoConfigurationError("supplied reference model must be materialized")
            self.reference_model.to(self.device).eval().requires_grad_(False)
        self._generator = _PolicyGenerator(model, config.generation, self.device)
        self.rollout_timings: dict[str, float] = {}
        self._student_entropy: torch.Tensor | None = None

    @property
    def eval_batch_spec(self) -> EvalBatchSpec:
        """Size evaluation batches in sequences, not RL prompt groups."""
        return EvalBatchSpec(
            self.config.microbatch_size,
            EvalBatchSizeUnit.instances,
            self.config.max_sequence_length,
        )

    def on_attach(self):
        """Validate the trainer and distributed state before training."""
        from .random_prefix import RandomPrefixDataLoader
        from .trainer import RLTrainer

        _validate_local_model(self.model)
        if not isinstance(self.trainer, RLTrainer):
            raise OLMoConfigurationError("RLTrainModule must be attached to an RLTrainer")
        if self.trainer.device != self.device:
            raise OLMoConfigurationError("RL trainer and policy devices must match")
        if isinstance(self.trainer.data_loader, RandomPrefixDataLoader):
            assert self.config.generation.max_new_tokens is not None
            prompt_budget = self.config.max_sequence_length - self.config.generation.max_new_tokens
            if self.trainer.data_loader.max_prompt_length > prompt_budget:
                raise OLMoConfigurationError(
                    "random-prefix max_prompt_length exceeds the model's generation budget"
                )

    def _autocast(self):
        dtype = self.config.autocast_precision
        return (
            nullcontext()
            if dtype is None
            else torch.autocast(self.device.type, dtype=dtype.as_pt())
        )

    def _clear_caches(self):
        self._generator.free_inference_cache()
        self._generator._model_mode = None

    @overload
    def _log_probs(
        self,
        model: nn.Module,
        ids: torch.Tensor,
        *,
        temperature: float | None = None,
        with_entropy: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def _log_probs(
        self,
        model: nn.Module,
        ids: torch.Tensor,
        *,
        temperature: float | None = None,
        with_entropy: Literal[True] = True,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def _log_probs(
        self,
        model: nn.Module,
        ids: torch.Tensor,
        *,
        temperature: float | None = None,
        with_entropy: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Score each token under the temperature-scaled policy.

        :param temperature: Logit temperature; defaults to ``generation.temperature``.
        :param with_entropy: Also return the per-position entropy of the scaled
            policy, computed from the same normalized distribution at no extra
            forward-pass cost.

        :returns: Log probabilities of shape ``(batch, seq - 1)``, optionally with
            per-position entropies of the same shape.
        """
        with self._autocast():
            logits = model(ids, compute_mtp=False)
        scaled = logits[:, :-1].float() / (
            self.config.generation.temperature if temperature is None else temperature
        )
        targets = ids[:, 1:].long()
        # Normalize before gathering to avoid cancellation when logits have a
        # large common offset, especially for nearly deterministic policies.
        log_probs = F.log_softmax(scaled, dim=-1)
        gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        if not with_entropy:
            return gathered
        entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
        return gathered, entropy

    @overload
    def _score(
        self,
        model: nn.Module,
        ids: torch.Tensor,
        *,
        temperature: float | None = None,
        with_entropy: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def _score(
        self,
        model: nn.Module,
        ids: torch.Tensor,
        *,
        temperature: float | None = None,
        with_entropy: Literal[True] = True,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def _score(
        self,
        model: nn.Module,
        ids: torch.Tensor,
        *,
        temperature: float | None = None,
        with_entropy: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Score full sequences in microbatches, optionally with policy entropy.

        :returns: CPU log probabilities of shape ``(batch, seq - 1)``, optionally
            with per-position entropies of the same shape.
        """
        results = []
        entropies = []
        with torch.no_grad():
            for start in range(0, len(ids), self.config.microbatch_size):
                chunk = ids[start : start + self.config.microbatch_size].to(self.device)
                if with_entropy:
                    log_probs, entropy = self._log_probs(
                        model, chunk, temperature=temperature, with_entropy=True
                    )
                    entropies.append(entropy.cpu())
                else:
                    log_probs = self._log_probs(model, chunk, temperature=temperature)
                results.append(log_probs.cpu())
        if not with_entropy:
            return torch.cat(results)
        return torch.cat(results), torch.cat(entropies)

    def collect_rollouts(self, prompt_batch: dict[str, Any]) -> RolloutBatch:
        """Generate and reward completions without changing policy weights.

        Input batches contain ``prompts``: records with unpadded ``input_ids`` and
        optional ``metadata``. Prompt groups remain contiguous in the result.
        """
        self.model.eval()
        self._clear_caches()
        generation_start = time.perf_counter()
        prompt_ids: list[list[int]] = []
        completion_ids: list[list[int]] = []
        metadata = []
        reasons = []
        groups = []
        g = self.config.generation
        assert g.max_new_tokens is not None
        try:
            # Cached attention masks left padding, allowing different prompt lengths
            # to share a generation batch. Uncached generation retains length buckets.
            buckets: dict[int, list[Any]] = {}
            prompts = prompt_batch["prompts"]
            if not prompts:
                raise ValueError("empty prompt batch")
            for index, record in enumerate(prompts):
                ids = list(record["input_ids"])
                if not ids or len(ids) + g.max_new_tokens > self.config.max_sequence_length:
                    raise ValueError("prompt is empty or exceeds the configured context budget")
                buckets.setdefault(0 if g.use_cache else len(ids), []).append(
                    (index, ids, record.get("metadata", {}))
                )
            generated_records = []
            generation_batch_size = self.config.generation_batch_size or self.config.microbatch_size
            for bucket in buckets.values():
                expanded = [record for record in bucket for _ in range(self.config.group_size)]
                for start in range(0, len(expanded), generation_batch_size):
                    chunk = expanded[start : start + generation_batch_size]
                    width = max(len(r[1]) for r in chunk)
                    generation_ids = torch.full(
                        (len(chunk), width), g.pad_token_id, device=self.device, dtype=torch.long
                    )
                    attention_mask = torch.zeros_like(generation_ids, dtype=torch.bool)
                    for i, record in enumerate(chunk):
                        generation_ids[i, -len(record[1]) :] = torch.tensor(
                            record[1], device=self.device
                        )
                        attention_mask[i, -len(record[1]) :] = True
                    with self._autocast():
                        tokens, _, _ = self._generator.generate_batch(
                            generation_ids,
                            attention_mask=attention_mask if g.use_cache else None,
                            completions_only=True,
                            log_timing=False,
                        )
                    for record, response in zip(chunk, tokens.cpu().tolist(), strict=False):
                        reason = "length"
                        for j, token in enumerate(response):
                            if token == g.eos_token_id or token in (g.stop_token_ids or []):
                                reason = "eos" if token == g.eos_token_id else "stop"
                                response = response[: j + 1]
                                break
                        generated_records.append((record, response, reason))
            generated_records.sort(key=lambda r: r[0][0])
            for (index, ids, meta), response, reason in generated_records:
                prompt_ids.append(ids)
                completion_ids.append(response)
                metadata.append(meta)
                reasons.append(reason)
                groups.append(index)
        finally:
            self._clear_caches()
        self.rollout_timings = {"generation (s)": time.perf_counter() - generation_start}
        reward_batch = RewardBatch(
            prompts=[self.tokenizer.decode(ids, skip_special_tokens=True) for ids in prompt_ids],
            completions=[
                self.tokenizer.decode(ids, skip_special_tokens=True) for ids in completion_ids
            ],
            prompt_ids=prompt_ids,
            completion_ids=completion_ids,
            metadata=metadata,
            group_ids=groups,
            termination_reasons=reasons,
        )
        components = evaluate_rewards(self.rewards, reward_batch)
        rewards = sum(
            (r.weight * components[r.name] for r in self.rewards),
            torch.zeros(len(groups), device="cpu"),
        )
        lengths = torch.tensor([len(ids) for ids in completion_ids], device="cpu")
        rewards += self.overlong_weight * overlong_penalty(
            lengths, g.max_new_tokens, self.overlong_buffer
        )
        if not torch.isfinite(rewards).all():
            raise RuntimeError("combined RL rewards are nonfinite; check reward weights")
        full_ids = [p + c for p, c in zip(prompt_ids, completion_ids, strict=False)]
        width = max(map(len, full_ids))
        ids_tensor = torch.full(
            (len(groups), width), g.pad_token_id, dtype=torch.long, device="cpu"
        )
        mask = torch.zeros((len(groups), width - 1), dtype=torch.bool, device="cpu")
        truncated = torch.tensor([r == "length" for r in reasons], device="cpu")
        for i, ids in enumerate(full_ids):
            ids_tensor[i, : len(ids)] = torch.tensor(ids, device="cpu")
            if not (self.config.mask_truncated_completions and truncated[i]):
                mask[i, len(prompt_ids[i]) - 1 : len(ids) - 1] = True
        score_start = time.perf_counter()
        old, entropy = self._score(self.model, ids_tensor, with_entropy=True)
        self.rollout_timings["student scoring (s)"] = time.perf_counter() - score_start
        # Mean policy entropy over completion positions: falling values warn of
        # the saturation trap long before the divergence metrics move.
        self._student_entropy = entropy[mask].sum() / mask.sum().clamp_min(1)
        score_start = time.perf_counter()
        ref = (
            None if self.reference_model is None else self._score(self.reference_model, ids_tensor)
        )
        if self.reference_model is not None:
            self.rollout_timings["reference scoring (s)"] = time.perf_counter() - score_start
        return RolloutBatch(
            ids_tensor,
            mask,
            old,
            rewards,
            (
                torch.zeros_like(rewards)
                if self.config.algorithm == RLAlgorithm.opd
                else group_advantages(rewards, self.config.group_size)
            ),
            lengths,
            truncated,
            components,
            self.config.group_size,
            g.pad_token_id,
            ref,
            prompt_lengths=torch.tensor([len(p) for p in prompt_ids], device="cpu"),
        )

    def eval_rollouts(self, prompt_batch: dict[str, Any]) -> dict[str, float]:
        """Generate held-out completions and return reward/length summaries."""
        with torch.no_grad():
            rollout = self.collect_rollouts(prompt_batch)
        return {
            "reward": rollout.rewards.mean().item(),
            "completion length": rollout.lengths.float().mean().item(),
            **{f"reward/{k}": v.mean().item() for k, v in rollout.reward_components.items()},
        }

    def train_batch(self, batch: dict[str, Any], dry_run: bool = False):
        """Accumulate gradients for one rollout update, without optimizer stepping."""
        self._clear_caches()
        self.model.eval()  # Disable dropout while retaining autograd.
        rollout: RolloutBatch = batch["rollout"]
        mask = rollout.completion_mask
        denominator = (
            mask.sum()
            if self.config.algorithm in (RLAlgorithm.dapo, RLAlgorithm.opd)
            else mask.any(dim=-1).sum()
        ).to(self.device)
        if not denominator:
            raise RuntimeError("rollout has no eligible completion tokens")
        totals: dict[str, torch.Tensor] = {}
        for start in range(0, len(rollout.input_ids), self.config.microbatch_size):
            sl = slice(start, start + self.config.microbatch_size)
            loss, metrics = self._microbatch_loss(rollout, sl, denominator)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite RL loss")
            loss.backward()
            for key, value in metrics.items():
                totals[key] = totals.get(key, torch.zeros_like(value)) + value
        self.model.post_batch(dry_run=dry_run)
        self.model.reset_auxiliary_metrics()
        if dry_run:
            return
        for key in ("policy loss", "KL"):
            self.record_metric(key, totals[key], namespace="rl")
        self.record_metric(
            "clipping fraction",
            totals["clipped count"] / totals["ratio count"].clamp_min(1),
            namespace="rl",
        )
        self.record_metric("reward", rollout.rewards.mean(), namespace="rl")
        self.record_metric(
            "reward spread",
            rollout.rewards.reshape(-1, rollout.group_size).std(dim=-1, correction=0).mean(),
            namespace="rl",
        )
        if self._student_entropy is not None:
            self.record_metric("student entropy", self._student_entropy, namespace="rl")
        self.record_metric("completion length", rollout.lengths.float().mean(), namespace="rl")
        self.record_metric("truncation fraction", rollout.truncated.float().mean(), namespace="rl")
        for key, value in rollout.reward_components.items():
            self.record_metric(f"reward/{key}", value.mean(), namespace="rl")

    def _microbatch_loss(
        self, rollout: RolloutBatch, sl: slice, denominator: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        advantages = rollout.advantages
        if self.config.algorithm == RLAlgorithm.opd:
            if rollout.token_advantages is None:
                raise ValueError("OPD rollout is missing token advantages")
            advantages = rollout.token_advantages
        log_probs = self._log_probs(self.model, rollout.input_ids[sl].to(self.device))
        return policy_loss(
            log_probs,
            rollout.old_log_probs[sl].to(self.device),
            advantages[sl].to(self.device),
            rollout.completion_mask[sl].to(self.device),
            algorithm=self.config.algorithm,
            clip_low=self.clip_low,
            clip_high=self.clip_high,
            denominator=denominator,
            kl_coef=self.config.kl_coef,
            reference_log_probs=(
                None
                if rollout.reference_log_probs is None
                else rollout.reference_log_probs[sl].to(self.device)
            ),
        )

    def optim_step(self):
        """Clip gradients, set scheduled LR, and perform one optimizer update."""
        if self.config.scheduler is not None:
            for i, group in enumerate(self.optim.param_groups):
                lr = self.config.scheduler.set_lr(group, self.trainer)
                self.record_metric(f"LR (group {i})", lr, namespace="optim")
        super().optim_step()

    def eval_batch(
        self,
        batch: dict[str, Any],
        labels: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> Any:
        """Return ordinary logits or per-token CE losses for existing evaluators."""
        self._clear_caches()
        self.model.eval()
        batch = move_to_device(batch, self.device)
        labels = move_to_device(labels, self.device)
        with torch.no_grad(), self._autocast():
            return self.model(
                batch["input_ids"],
                labels=labels,
                ignore_index=self.label_ignore_index,
                loss_reduction="none",
                return_logits=True,
                compute_mtp=False,
                num_loops=num_loops,
            )

    def state_dict(self, *, optim: bool | None = None) -> dict[str, Any]:
        """Save policy, optimizer, and the fixed reference when KL is enabled."""
        state = super().state_dict(optim=optim)
        if self.reference_model is not None:
            state["reference_model"] = {
                k: v.detach().cpu() for k, v in self.reference_model.state_dict().items()
            }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore policy/optimizer and a saved reference, if present."""
        super().load_state_dict(state_dict)
        self._loaded_without_reference = (
            self.reference_model is not None and "reference_model" not in state_dict
        )
        if self.reference_model is not None and "reference_model" in state_dict:
            self.reference_model.load_state_dict(state_dict["reference_model"])
        elif self.reference_model is not None and self._reference_from_policy:
            # Warm-starting from a supervised checkpoint has no saved RL reference.
            self.reference_model.load_state_dict(self.model.state_dict())

    def state_dict_to_load(
        self, metadata: Metadata, *, optim: bool | None = None
    ) -> dict[str, Any]:
        """Allow policy-only warm starts without requiring reference/optimizer keys."""
        state = self.state_dict(optim=optim)
        keys = metadata.state_dict_metadata
        for name in ("reference_model", "optim"):
            if not any(key.startswith(name + ".") for key in keys):
                state.pop(name, None)
        return state

    def validate_checkpoint_resume(self):
        """Reject training resumes that would silently replace the saved reference."""
        if self._loaded_without_reference:
            raise OLMoConfigurationError("RL resume with KL requires a saved reference policy")

    @lru_cache  # noqa: B019 - Match the cached TrainModule interface.
    def num_flops_per_token(self, seq_len: int) -> int | None:
        """RL generation FLOP estimation is not yet supported."""
        return None

    def global_num_flops_in_batch(self, batch: dict[str, Any]) -> int | None:
        """RL generation FLOP estimation is not yet supported."""
        return None
