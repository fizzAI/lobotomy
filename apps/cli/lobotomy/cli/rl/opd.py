"""On-policy distillation with full-distribution or sampled teacher feedback."""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch.distributed.checkpoint.metadata import Metadata

from lobotomy.modeling.config import StrEnum
from lobotomy.modeling.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.transformer import Transformer

from .loss import RLAlgorithm
from .rewards import RewardSpec, RewardTokenizer
from .rollout import RolloutBatch
from .train_module import RLTrainModule, RLTrainModuleConfig, _validate_local_model


class OPDLoss(StrEnum):
    """Teacher/student divergence at each student-generated completion position."""

    forward_kl = "forward_kl"
    """Full-vocabulary KL(teacher || student), with direct student gradients."""
    reverse_kl = "reverse_kl"
    """Full-vocabulary KL(student || teacher), with direct student gradients."""
    sampled_reverse_kl = "sampled_reverse_kl"
    """Tinker's sampled-token reverse KL with importance-sampling policy gradients."""


@dataclass
class OPDTrainModuleConfig(RLTrainModuleConfig):
    """Configure distillation on student-generated trajectories.

    Defaults to full-vocabulary forward KL with direct gradients, averaged over
    completion tokens. Sampled reverse KL retains the Thinking Machines recipe.
    ``updates_per_rollout=1`` gives fresh on-policy prefixes; repeated updates
    reuse prefixes, with importance sampling only for the sampled objective.
    ``anchor_ce_coef`` and/or ``anchor_kl_coef`` add an off-policy anchor on
    corpus prompt tokens to counter on-policy degeneration; both default to 0.
    The teacher uses temperature 1; the student uses ``generation.temperature``.
    Student parameters and optimizer state use FP32, with optional autocast.
    """

    algorithm: RLAlgorithm = RLAlgorithm.opd
    group_size: int = 1
    distillation_coef: float = 1.0
    loss: OPDLoss = OPDLoss.forward_kl
    anchor_ce_coef: float = 0.0
    """Per-token weight of the prompt-token cross-entropy anchor; 0 disables it."""
    anchor_kl_coef: float = 0.0
    """Per-token weight of the prompt-token KL(teacher || student) anchor; 0 disables it."""

    def __post_init__(self):
        super().__post_init__()
        self.loss = OPDLoss(self.loss)
        if self.algorithm != RLAlgorithm.opd:
            raise OLMoConfigurationError("OPDTrainModuleConfig requires algorithm='opd'")
        if not math.isfinite(self.distillation_coef) or self.distillation_coef <= 0:
            raise OLMoConfigurationError("distillation_coef must be positive and finite")
        for name, coef in (
            ("anchor_ce_coef", self.anchor_ce_coef),
            ("anchor_kl_coef", self.anchor_kl_coef),
        ):
            if not math.isfinite(coef) or coef < 0:
                raise OLMoConfigurationError(f"{name} must be finite and nonnegative")
        if (
            self.kl_coef
            or self.overlong[1]
            or self.clip_low is not None
            or self.clip_high is not None
        ):
            raise OLMoConfigurationError(
                "OPD uses unclipped teacher feedback without reference KL or length shaping"
            )

    def build(
        self,
        model: Transformer,
        device: torch.device | None = None,
        *,
        tokenizer: RewardTokenizer,
        teacher_model: Transformer | None = None,
        rewards: Sequence[RewardSpec] = (),
        reference_model: Transformer | None = None,
    ) -> "OPDTrainModule":
        """Build a student with a separately materialized, frozen local teacher.

        :param teacher_model: A loaded teacher with the same token-ID mapping as
            the student. Teacher weights are saved with training checkpoints.
        """
        if teacher_model is None:
            raise OLMoConfigurationError("OPD requires a separately loaded teacher_model")
        if rewards or reference_model is not None:
            raise OLMoConfigurationError(
                "OPD uses teacher feedback, not outcome rewards or a reference model"
            )
        return OPDTrainModule(model, self, tokenizer, teacher_model=teacher_model, device=device)


def _anchor_mask(prompt_lengths: torch.Tensor, width: int) -> torch.Tensor:
    """Mask aligned positions whose target is a corpus prompt token.

    Position ``k`` predicts ``input_ids[:, k + 1]``; prompt tokens occupy
    ``input_ids[i, : prompt_lengths[i]]``, so anchor positions satisfy
    ``k + 1 < prompt_lengths[i]``.
    """
    positions = torch.arange(width - 1, device=prompt_lengths.device)
    return positions.unsqueeze(0) + 1 < prompt_lengths.unsqueeze(1)


class OPDTrainModule(RLTrainModule):
    """Match a frozen teacher on student-generated prefixes.

    Full-distribution losses recompute teacher targets per training microbatch,
    keeping full-vocabulary tensors out of rollout checkpoints. Sampled token
    scores and advantages are retained for diagnostics and the optional sampled
    objective. Optional prompt anchors add corpus CE and/or teacher forward KL
    on the prompt tokens of each rollout, countering on-policy degeneration.
    Only student parameters receive gradients.
    """

    def __init__(
        self,
        model: Transformer,
        config: OPDTrainModuleConfig,
        tokenizer: RewardTokenizer,
        *,
        teacher_model: Transformer,
        device: torch.device | None = None,
    ):
        _validate_local_model(teacher_model)
        if any(p.is_meta for p in teacher_model.parameters()):
            raise OLMoConfigurationError("OPD teacher must be materialized with loaded weights")
        if model.vocab_size != teacher_model.vocab_size:
            raise OLMoConfigurationError(
                "OPD teacher and student must have matching vocabularies/token IDs"
            )
        student_storage = {
            (p.device, p.untyped_storage().data_ptr())
            for p in model.parameters()
            if not p.is_meta and p.numel()
        }
        if {id(p) for p in model.parameters()} & {id(p) for p in teacher_model.parameters()} or any(
            (p.device, p.untyped_storage().data_ptr()) in student_storage
            for p in teacher_model.parameters()
            if p.numel()
        ):
            raise OLMoConfigurationError("OPD teacher must not share parameters with the student")
        super().__init__(model, config, tokenizer, (), device=device)
        self.distillation_coef = config.distillation_coef
        self.opd_loss = config.loss
        self.anchor_ce_coef = config.anchor_ce_coef
        self.anchor_kl_coef = config.anchor_kl_coef
        self._anchor_denominator = torch.ones((), device=self.device)
        self.teacher_model = teacher_model.to(self.device).eval().requires_grad_(False)
        self.teacher_model.zero_grad(set_to_none=True)
        for block in self.teacher_model.blocks.values():
            if hasattr(block.attention, "kv_cache_manager"):
                block.attention.kv_cache_manager = None
        self._loaded_without_teacher = False

    def collect_rollouts(self, prompt_batch: dict[str, Any]) -> RolloutBatch:
        """Sample the student and cache teacher scores and unnormalized token feedback."""
        rollout = super().collect_rollouts(prompt_batch)
        self.teacher_model.eval()
        score_start = time.perf_counter()
        teacher = self._score(self.teacher_model, rollout.input_ids, temperature=1.0)
        self.rollout_timings["teacher scoring (s)"] = time.perf_counter() - score_start
        mask = rollout.completion_mask
        if not torch.isfinite(teacher[mask]).all():
            raise RuntimeError("nonfinite OPD teacher log probabilities")
        rollout.teacher_log_probs = torch.where(mask, teacher, 0.0).detach()
        rollout.token_advantages = torch.where(
            mask, self.distillation_coef * (teacher - rollout.old_log_probs), 0.0
        ).detach()
        if not torch.isfinite(rollout.token_advantages).all():
            raise RuntimeError("nonfinite OPD advantages")
        # Scalar rewards are diagnostics; only the sampled loss uses token_advantages.
        rollout.rewards = rollout.token_advantages.sum(-1) / mask.sum(-1).clamp_min(1)
        return rollout

    def train_batch(self, batch: dict[str, Any], dry_run: bool = False):
        """Optimize the selected divergence and prompt anchors; report diagnostics."""
        self._dense_kl = torch.zeros((), device=self.device)
        self._anchor_ce = torch.zeros((), device=self.device)
        self._anchor_kl = torch.zeros((), device=self.device)
        if self.anchor_ce_coef or self.anchor_kl_coef:
            rollout: RolloutBatch = batch["rollout"]
            self._anchor_denominator = (
                self._anchor_token_count(rollout).clamp_min(1).to(self.device)
            )
        super().train_batch(batch, dry_run=dry_run)
        if not dry_run:
            if self.opd_loss != OPDLoss.sampled_reverse_kl:
                self.record_metric(
                    "forward KL" if self.opd_loss == OPDLoss.forward_kl else "reverse KL",
                    self._dense_kl,
                    namespace="opd",
                )
            if self.anchor_ce_coef:
                self.record_metric("anchor CE", self._anchor_ce, namespace="opd")
            if self.anchor_kl_coef:
                self.record_metric("anchor KL", self._anchor_kl, namespace="opd")
            rollout = batch["rollout"]
            if rollout.teacher_log_probs is not None:
                mask = rollout.completion_mask
                sampled_kl = torch.where(
                    mask, rollout.old_log_probs - rollout.teacher_log_probs, 0.0
                )
                self.record_metric(
                    "sampled reverse KL",
                    sampled_kl.sum() / mask.sum().clamp_min(1),
                    namespace="opd",
                )
                assert rollout.token_advantages is not None
                advantages = rollout.token_advantages[mask]
                self.record_metric(
                    "token advantage std", advantages.std(correction=0), namespace="opd"
                )
                self.record_metric(
                    "token advantage abs max", advantages.abs().max(), namespace="opd"
                )

    def _microbatch_loss(
        self, rollout: RolloutBatch, sl: slice, denominator: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Combine the selected divergence with the optional prompt anchors."""
        if self.opd_loss == OPDLoss.sampled_reverse_kl:
            loss, metrics = super()._microbatch_loss(rollout, sl, denominator)
        else:
            loss, metrics = self._dense_microbatch_loss(rollout, sl, denominator)
        # Anchors stay out of "policy loss" so it reports the divergence alone.
        return loss + self._anchor_microbatch_loss(rollout, sl), metrics

    def _dense_microbatch_loss(
        self, rollout: RolloutBatch, sl: slice, denominator: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ids = rollout.input_ids[sl].to(self.device)
        mask = rollout.completion_mask[sl].to(self.device)
        # Select completion positions before FP32 normalization. Do not retain or
        # checkpoint distributions of shape [rollout, context, vocabulary].
        with torch.no_grad(), self._autocast():
            teacher_logits = self.teacher_model(ids, compute_mtp=False)[:, :-1][mask]
        teacher_logp = F.log_softmax(teacher_logits.float(), dim=-1)
        del teacher_logits
        with self._autocast():
            student_logits = self.model(ids, compute_mtp=False)[:, :-1][mask]
        student_logp = F.log_softmax(
            student_logits.float() / self.config.generation.temperature, dim=-1
        )
        if self.opd_loss == OPDLoss.forward_kl:
            per_token = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(-1)
        else:
            per_token = (student_logp.exp() * (student_logp - teacher_logp)).sum(-1)
        kl = per_token.sum() / denominator
        self._dense_kl += kl.detach()
        loss = self.distillation_coef * kl
        return loss, {
            "policy loss": loss.detach(),
            "KL": torch.zeros_like(kl),  # The separate RL reference penalty is unused.
            "clipped count": torch.zeros_like(kl),
            "ratio count": mask.sum(),
        }

    def _anchor_token_count(self, rollout: RolloutBatch) -> torch.Tensor:
        """Count prompt-token anchor positions across the whole rollout."""
        if rollout.prompt_lengths is None:
            raise ValueError("anchor losses require rollout prompt_lengths")
        return _anchor_mask(rollout.prompt_lengths, rollout.input_ids.shape[1]).sum()

    def _anchor_microbatch_loss(self, rollout: RolloutBatch, sl: slice) -> torch.Tensor:
        """Anchor corpus prompt tokens with CE and/or teacher forward KL.

        Both terms match the same temperature-scaled student policy as the
        distillation losses. Each enabled term is summed over anchor positions
        and normalized by the rollout's total anchor tokens, so coefficients are
        per-token weights comparable to ``distillation_coef``.

        :raises ValueError: If the rollout lacks prompt boundaries.
        """
        if not self.anchor_ce_coef and not self.anchor_kl_coef:
            return torch.zeros((), device=self.device)
        if rollout.prompt_lengths is None:
            raise ValueError("anchor losses require rollout prompt_lengths")
        ids = rollout.input_ids[sl].to(self.device)
        mask = _anchor_mask(rollout.prompt_lengths[sl].to(self.device), ids.shape[1])
        if not mask.any():
            return torch.zeros((), device=self.device)
        with self._autocast():
            student_logits = self.model(ids, compute_mtp=False)[:, :-1][mask]
        student_logp = F.log_softmax(
            student_logits.float() / self.config.generation.temperature, dim=-1
        )
        loss = torch.zeros((), device=self.device)
        if self.anchor_ce_coef:
            targets = ids[:, 1:][mask]
            ce = -student_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum()
            self._anchor_ce += (ce / self._anchor_denominator).detach()
            loss = loss + self.anchor_ce_coef * ce / self._anchor_denominator
        if self.anchor_kl_coef:
            with torch.no_grad(), self._autocast():
                teacher_logits = self.teacher_model(ids, compute_mtp=False)[:, :-1][mask]
            teacher_logp = F.log_softmax(teacher_logits.float(), dim=-1)
            kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum()
            self._anchor_kl += (kl / self._anchor_denominator).detach()
            loss = loss + self.anchor_kl_coef * kl / self._anchor_denominator
        return loss

    def state_dict(self, *, optim: bool | None = None) -> dict[str, Any]:
        """Include frozen teacher weights alongside the student and optimizer."""
        state = super().state_dict(optim=optim)
        state["teacher_model"] = {
            k: v.detach().cpu() for k, v in self.teacher_model.state_dict().items()
        }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore a saved teacher, preserving the supplied teacher on student-only warm starts."""
        super().load_state_dict(state_dict)
        self._loaded_without_teacher = "teacher_model" not in state_dict
        if not self._loaded_without_teacher:
            self.teacher_model.load_state_dict(state_dict["teacher_model"])

    def state_dict_to_load(
        self, metadata: Metadata, *, optim: bool | None = None
    ) -> dict[str, Any]:
        """Permit supervised warm starts without a teacher entry."""
        state = super().state_dict_to_load(metadata, optim=optim)
        if not any(k.startswith("teacher_model.") for k in metadata.state_dict_metadata):
            state.pop("teacher_model", None)
        return state

    def validate_checkpoint_resume(self):
        """Require saved teacher weights when resuming an OPD training run."""
        super().validate_checkpoint_resume()
        if self._loaded_without_teacher:
            raise OLMoConfigurationError("OPD resume requires a saved teacher model")
