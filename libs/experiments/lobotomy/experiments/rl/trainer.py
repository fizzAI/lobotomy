"""A Trainer specialization for rollout collection and repeated policy updates."""

import copy
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from lobotomy.cli import Duration, DurationUnit, Trainer, TrainerConfig
from lobotomy.cli.callbacks import ConsoleLoggerCallback
from lobotomy.cli.trainer import TrainerStateDict
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.data import DataLoaderBase
from lobotomy.runtime.distributed import get_world_size
from lobotomy.runtime.random import EnvRngStates
from lobotomy.train.train_module import TrainModule

from .loss import RLAlgorithm
from .rollout import RolloutBatch
from .train_module import RLTrainModule


@dataclass
class RLTrainerConfig(TrainerConfig):
    """Build a local RL trainer with optimizer-step-based scheduling.

    ``rollout_prompt_batch_size`` is the target number of accepted prompt groups.
    Loader batches are candidate prompts; DAPO can consume several candidate batches
    before a rollout is ready. Every rollout is reused for ``updates_per_rollout``
    full-batch optimizer updates, with microbatching handled by the train module.
    """

    max_duration: Duration = field(default_factory=lambda: Duration.steps(100))
    rollout_prompt_batch_size: int = 8
    updates_per_rollout: int = 2
    max_sampling_batches: int = 10
    async_bookkeeping: bool | None = False

    def _trainer_class(self):
        return RLTrainer

    def build(
        self, train_module: TrainModule, data_loader: DataLoaderBase, **kwargs
    ) -> "RLTrainer":
        """Build the RL subclass using shared callback and checkpointer setup."""
        return cast("RLTrainer", super().build(train_module, data_loader, **kwargs))


@dataclass
class RLTrainer(Trainer):
    """Train on freshly sampled completions with resumable rollout reuse.

    Each optimizer update advances ``global_step`` and runs the ordinary optimizer,
    evaluation, logging, and checkpoint callbacks. Prompt batches advance the loader
    cursor independently. Checkpoints include pending rollouts and their update cursor.
    """

    rollout_prompt_batch_size: int = 8
    updates_per_rollout: int = 2
    max_sampling_batches: int = 10
    _pending_rollout: RolloutBatch | None = field(default=None, init=False, repr=False)
    _next_update: int = field(default=0, init=False)
    _rollout_stats: dict[str, float] = field(default_factory=dict, init=False)
    rollouts_seen: int = field(default=0, init=False)
    prompts_seen: int = field(default=0, init=False)
    generated_tokens: int = field(default=0, init=False)
    optimized_tokens: int = field(default=0, init=False)

    def __post_init__(self):
        if get_world_size() != 1 or not isinstance(self.train_module, RLTrainModule):
            raise OLMoConfigurationError("RLTrainer requires an RLTrainModule and world size 1")
        if self.max_duration.unit != DurationUnit.steps or (
            self.hard_stop is not None and self.hard_stop.unit != DurationUnit.steps
        ):
            raise OLMoConfigurationError("RLTrainer requires step-based durations")
        if self.steps_to_skip:
            raise OLMoConfigurationError("RLTrainer does not support steps_to_skip")
        if (
            min(self.rollout_prompt_batch_size, self.updates_per_rollout, self.max_sampling_batches)
            < 1
        ):
            raise OLMoConfigurationError(
                "rollout size, updates, and sampling limit must be positive"
            )
        super().__post_init__()
        logger = self.callbacks.get("console_logger")
        if isinstance(logger, ConsoleLoggerCallback) and "rl/*" not in logger.metrics:
            logger.metrics = [*logger.metrics, "rl/*", "opd/*"]

    @property
    def rl_module(self) -> RLTrainModule:
        """The attached policy train module."""
        return cast("RLTrainModule", self.train_module)

    @property
    def steps_per_epoch(self) -> int | None:
        """Dynamic sampling makes optimizer updates per dataset epoch unknown."""
        return None

    def state_dict(self) -> TrainerStateDict:
        """Snapshot pending rollout data along with the normal trainer state."""
        state = super().state_dict()
        cast("dict[str, Any]", state)["rl"] = {
            "pending": (
                None if self._pending_rollout is None else self._pending_rollout.state_dict()
            ),
            "next_update": self._next_update,
            "rollout_stats": dict(self._rollout_stats),
            "rollouts_seen": self.rollouts_seen,
            "prompts_seen": self.prompts_seen,
            "generated_tokens": self.generated_tokens,
            "optimized_tokens": self.optimized_tokens,
            "updates_per_rollout": self.updates_per_rollout,
            "rollout_prompt_batch_size": self.rollout_prompt_batch_size,
            "max_sampling_batches": self.max_sampling_batches,
            "module_config": self.rl_module.config.as_dict(),
            "rewards": [(r.name, r.weight) for r in self.rl_module.rewards],
            "mps_rng": torch.mps.get_rng_state() if self.device.type == "mps" else None,
        }
        return state

    def load_state_dict(self, state_dict: TrainerStateDict):
        """Resume updates before reading any new prompts or invoking rewards."""
        rl = cast("dict[str, Any]", state_dict).get("rl")
        if rl is None:
            raise OLMoConfigurationError("RL trainer resume requires RL checkpoint state")
        self.rl_module.validate_checkpoint_resume()
        expected = cast("dict[str, Any]", self.state_dict())["rl"]
        # These change execution and the sampling RNG stream, not the objective.
        # Pending rollouts keep their original tokens/log-probs on resume.
        resume_configs = []
        for saved_config in (rl["module_config"], expected["module_config"]):
            config = copy.deepcopy(saved_config)
            # Checkpoints predating dense OPD always used the sampled objective,
            # and predate the prompt-anchor coefficients.
            if config["algorithm"] == RLAlgorithm.opd:
                config.setdefault("loss", "sampled_reverse_kl")
                config.setdefault("anchor_ce_coef", 0.0)
                config.setdefault("anchor_kl_coef", 0.0)
            config.pop("generation_batch_size", None)
            config.pop("microbatch_size", None)
            config["generation"].pop("use_cache", None)
            resume_configs.append(config)
        for key in (
            "updates_per_rollout",
            "rollout_prompt_batch_size",
            "max_sampling_batches",
            "module_config",
            "rewards",
        ):
            actual, wanted = resume_configs if key == "module_config" else (rl[key], expected[key])
            if actual != wanted:
                raise OLMoConfigurationError(f"RL {key} changed since checkpoint")
        super().load_state_dict(state_dict)
        if self.device.type == "mps" and rl.get("mps_rng") is not None:
            torch.mps.set_rng_state(rl["mps_rng"])
        self._pending_rollout = None if rl["pending"] is None else RolloutBatch(**rl["pending"])
        self._next_update = rl["next_update"]
        self._rollout_stats = rl["rollout_stats"]
        for key in ("rollouts_seen", "prompts_seen", "generated_tokens", "optimized_tokens"):
            setattr(self, key, rl[key])
        if not 0 <= self._next_update < self.updates_per_rollout:
            raise OLMoConfigurationError("invalid rollout update cursor")

    def _collect_rollout(self, batches) -> RolloutBatch | None:
        accepted = []
        accepted_groups = 0
        rejected = 0
        candidate_groups = 0
        attempts = 0
        exhausted = False
        timings: dict[str, float] = {}
        while (
            accepted_groups < self.rollout_prompt_batch_size
            and attempts < self.max_sampling_batches
        ):
            try:
                prompt_batch = next(batches)
            except StopIteration:
                exhausted = True
                break
            attempts += 1
            rollout = self.rl_module.collect_rollouts(prompt_batch)
            for key, duration in self.rl_module.rollout_timings.items():
                timings[key] = timings.get(key, 0.0) + duration
            self.prompts_seen += rollout.num_groups
            self.generated_tokens += int(rollout.lengths.sum())
            candidate_groups += rollout.num_groups
            group_rewards = rollout.rewards.reshape(-1, rollout.group_size)
            keep = torch.ones(rollout.num_groups, dtype=torch.bool, device="cpu")
            if self.rl_module.config.algorithm == RLAlgorithm.dapo:
                keep &= group_rewards.std(dim=-1, correction=0) > 1e-6
            # Groups without any eligible completions cannot contribute gradients.
            keep &= rollout.completion_mask.any(dim=-1).reshape(-1, rollout.group_size).any(dim=-1)
            rejected += int((~keep).sum())
            indices = keep.nonzero().flatten().tolist()
            if indices:
                accepted.append(rollout.select_groups(indices))
                accepted_groups += len(indices)
        if accepted_groups < self.rollout_prompt_batch_size and not exhausted:
            raise RuntimeError(
                f"RL sampling exhausted {attempts} candidate batches: accepted {accepted_groups}/"
                f"{self.rollout_prompt_batch_size} groups; rejected {rejected}"
            )
        if not accepted:
            if attempts:
                raise RuntimeError("dataset exhausted without an eligible RL prompt group")
            return None
        combined = RolloutBatch.concatenate(accepted)
        surplus = max(0, combined.num_groups - self.rollout_prompt_batch_size)
        if surplus:
            combined = combined.select_groups(list(range(self.rollout_prompt_batch_size)))
        self.rollouts_seen += 1
        self._rollout_stats = {
            **timings,
            "sampling batches": float(attempts),
            "filter fraction": rejected / max(candidate_groups, 1),
            "discarded groups": float(surplus),
        }
        return combined

    def _dry_run_batch(self):
        # Synthetic targets avoid rewards and stochastic generation entirely.
        rng = EnvRngStates.current_state()
        mps_rng = torch.mps.get_rng_state() if self.device.type == "mps" else None
        was_training = self.rl_module.model.training
        try:
            self.rl_module.model.eval()
            g = self.rl_module.config.generation
            size = self.rl_module.config.group_size
            ids = torch.tensor([[g.eos_token_id, g.pad_token_id]] * size, device="cpu")
            mask = torch.ones((size, 1), dtype=torch.bool, device="cpu")
            old = self.rl_module.score(self.rl_module.model, ids)
            ref = (
                None
                if self.rl_module.reference_model is None
                else self.rl_module.score(self.rl_module.reference_model, ids)
            )
            rollout = RolloutBatch(
                ids,
                mask,
                old,
                torch.zeros(size, device="cpu"),
                torch.ones(size, device="cpu"),
                torch.ones(size, dtype=torch.long, device="cpu"),
                torch.zeros(size, dtype=torch.bool, device="cpu"),
                {},
                size,
                g.pad_token_id,
                ref,
                token_advantages=(
                    torch.ones_like(old)
                    if self.rl_module.config.algorithm == RLAlgorithm.opd
                    else None
                ),
                # Two prompt tokens leave one anchor position, exercising any
                # enabled prompt anchors during the dry run.
                prompt_lengths=torch.full((size,), 2, dtype=torch.long),
            )
            self.rl_module.train_batch({"rollout": rollout}, dry_run=True)
        finally:
            self.rl_module.zero_grads()
            self.rl_module.model.train(was_training)
            rng.restore()
            if mps_rng is not None:
                torch.mps.set_rng_state(mps_rng)

    def _fit_epoch(self):
        self.data_loader.reshuffle(self.epoch)
        for callback in self._iter_callbacks():
            callback.pre_epoch()
        self.rl_module.zero_grads()
        batches = self._iter_batches()
        first_batch = True
        while not self.training_complete:
            if self._pending_rollout is None:
                self._pending_rollout = self._collect_rollout(batches)
                self._next_update = 0
                if self._pending_rollout is None:
                    break
            rollout = self._pending_rollout
            batch = {"rollout": rollout, "input_ids": rollout.input_ids}
            self.global_step += 1
            self.optimized_tokens += int(rollout.completion_mask.sum())
            self.global_train_tokens_seen = self.optimized_tokens
            for callback in self._iter_callbacks():
                callback.pre_step(batch)
            self.rl_module.train_batch(batch)
            for key, value in self._rollout_stats.items():
                self.record_metric(key, value, namespace="rl")
            for key in ("rollouts_seen", "prompts_seen", "generated_tokens", "optimized_tokens"):
                self.record_metric(key, getattr(self, key), namespace="rl")
            for callback in self._iter_callbacks():
                callback.pre_optim_step()
            self.rl_module.optim_step()
            self.rl_module.zero_grads()
            # Checkpoint callbacks must see the *next* update, never the one just run.
            self._next_update += 1
            if self._next_update == self.updates_per_rollout:
                self._pending_rollout = None
                self._next_update = 0
            for callback in self._iter_callbacks():
                callback.post_train_batch()
            for callback in self._iter_callbacks():
                callback.post_step()
            if first_batch or self.global_step % self.metrics_collect_interval == 0:
                self._log_metrics()
            first_batch = False
        if self.training_complete:
            self._log_metrics()
            return
        for callback in self._iter_callbacks():
            callback.post_epoch()
        self.epoch += 1
        self.data_loader.reset()
