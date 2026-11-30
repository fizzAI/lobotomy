"""Objectives for offline preference optimization over paired examples.

Every objective takes the same argument, a :class:`Logprobs` of what the policy and
(where used) a frozen reference assign to both completions, and returns a loss and the
values worth reporting. The training loop therefore does not learn a new signature per
method.

The five differ along four axes, which is what makes one table enough:

- whether they compare against a reference model (DPO, IPO, APO-zero) or not (SimPO,
  ORPO);
- whether they use the summed log probability of the completion or its per-token mean
  (DPO, IPO, and APO-zero use the sum; SimPO and ORPO normalize, so a longer completion
  does not earn a larger margin on its own);
- whether they score the completions through their difference (DPO, IPO, SimPO, ORPO)
  or one at a time (APO-zero);
- whether they add a term of their own (ORPO adds a supervised loss on the chosen
  completion).
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lobotomy.config import StrEnum


class ObjectiveName(StrEnum):
    """Pairwise preference objectives this trainer implements."""

    dpo = "dpo"
    ipo = "ipo"
    simpo = "simpo"
    orpo = "orpo"
    apo_zero = "apo_zero"


OBJECTIVE_LABELS = {
    ObjectiveName.dpo: "DPO",
    ObjectiveName.ipo: "IPO",
    ObjectiveName.simpo: "SimPO",
    ObjectiveName.orpo: "ORPO",
    ObjectiveName.apo_zero: "APO-zero",
}

#: Whether an objective scores the policy against a frozen reference model.
REFERENCE_FREE = frozenset({ObjectiveName.simpo, ObjectiveName.orpo})

#: Objective metric key to the name it is reported under.
METRIC_NAMES = {
    "accuracy": "train/preference accuracy",
    "margin": "train/logprob margin",
    "reference margin": "train/reference margin",
    "per-token margin": "train/per-token margin",
    "per-token accuracy": "train/per-token accuracy",
    "anchor": "train/anchor",
    "sft loss": "train/SFT loss",
    "odds loss": "train/odds ratio loss",
    "chosen reward": "train/chosen reward",
    "rejected reward": "train/rejected reward",
}


@dataclass(frozen=True)
class ObjectiveSettings:
    """The knobs the objectives read, whether or not the chosen one uses them."""

    beta: float = 0.1
    average_log_prob: bool = False
    """Compare per-token mean log probabilities instead of sums."""
    margin: float = 1.0
    """SimPO's target difference between the two normalized log probabilities."""
    sft_weight: float = 0.1
    """Weight of ORPO's supervised term relative to its odds-ratio term."""
    kl_weight: float = 0.0
    """Weight of the trust-region penalty on how far the policy has moved from the
    reference, in per-token log probability squared. Zero leaves the objective alone."""


@dataclass(frozen=True)
class Logprobs:
    """What the models assign to both completions of each pair.

    ``chosen`` and ``rejected`` are sums of per-token log probabilities, so they are
    negative and a longer completion is more negative. ``reference_*`` are absent for
    objectives that do not compare against one.
    """

    chosen: torch.Tensor
    rejected: torch.Tensor
    chosen_lengths: torch.Tensor
    rejected_lengths: torch.Tensor
    reference_chosen: torch.Tensor | None = None
    reference_rejected: torch.Tensor | None = None

    def averaged(self) -> "Logprobs":
        """The same likelihoods per token rather than in total.

        Summed log probabilities grow with completion length, so when the chosen and
        rejected completions of a pair differ in length the margin measures length as
        much as preference, and one long pair outweighs the rest of its batch. Dividing
        each completion by its own length puts every pair on the same scale. The lengths
        become one, which leaves objectives that normalize again unaffected.
        """
        return Logprobs(
            chosen=mean_logprob(self.chosen, self.chosen_lengths),
            rejected=mean_logprob(self.rejected, self.rejected_lengths),
            chosen_lengths=torch.ones_like(self.chosen_lengths),
            rejected_lengths=torch.ones_like(self.rejected_lengths),
            reference_chosen=None
            if self.reference_chosen is None
            else mean_logprob(self.reference_chosen, self.chosen_lengths),
            reference_rejected=None
            if self.reference_rejected is None
            else mean_logprob(self.reference_rejected, self.rejected_lengths),
        )


#: What a built objective returns: the loss to optimize and values to report.
ObjectiveLoss = Callable[[Logprobs], "tuple[torch.Tensor, dict[str, torch.Tensor]]"]


@dataclass(frozen=True)
class Objective:
    """A built objective, with what the trainer needs to know to call it."""

    name: ObjectiveName
    label: str
    needs_reference: bool
    loss: ObjectiveLoss


def preference_metrics(logprobs: Logprobs) -> dict[str, torch.Tensor]:
    """How often and by how much the policy prefers the chosen completion.

    ``margin`` and ``accuracy`` compare summed log probabilities, so both grow with
    completion length: a short rejected reply can win in total while losing on every
    token. ``per-token margin`` and ``per-token accuracy`` divide each completion by its
    own length first, and are the ones that read as a trend in preference.
    """
    per_token = mean_logprob(logprobs.chosen.float(), logprobs.chosen_lengths) - mean_logprob(
        logprobs.rejected.float(), logprobs.rejected_lengths
    )
    return {
        "accuracy": (logprobs.chosen > logprobs.rejected).float().mean().detach(),
        "margin": (logprobs.chosen.float() - logprobs.rejected.float()).mean().detach(),
        "per-token margin": per_token.mean().detach(),
        "per-token accuracy": (per_token > 0).float().mean().detach(),
    }


def metric_name(key: str, prefix: str = "train") -> str:
    """The logged name of a raw metric key, as training or as held-out evaluation."""
    return f"{prefix}/{METRIC_NAMES[key].split('/', 1)[1]}"


def mean_logprob(logprobs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Per-token mean of a summed log probability."""
    return logprobs.float() / lengths.clamp_min(1).float()


def reference_logprobs(logprobs: Logprobs) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference's log probabilities, or an error when the objective needs them."""
    if logprobs.reference_chosen is None or logprobs.reference_rejected is None:
        raise ValueError("this objective needs reference log probabilities")
    return logprobs.reference_chosen, logprobs.reference_rejected


def implicit_rewards(logprobs: Logprobs, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """What each completion earns under the policy relative to the reference.

    This is the reward a Bradley-Terry preference model implies for a policy, scaled by
    ``beta``: zero while the policy and the reference agree, positive for a completion
    the policy has made more likely, and negative for one it has made less likely. The
    reference is frozen, so its log probability carries no gradient.
    """
    reference_chosen, reference_rejected = reference_logprobs(logprobs)
    chosen = beta * (logprobs.chosen.float() - reference_chosen.float())
    rejected = beta * (logprobs.rejected.float() - reference_rejected.float())
    return chosen, rejected


def reference_margin(logprobs: Logprobs) -> torch.Tensor:
    """How much more the policy favors the chosen completion than the reference does.

    This is the learned quantity for DPO and IPO: not the policy's margin, but the
    change in its margin relative to the model it started from.
    """
    reference_chosen, reference_rejected = reference_logprobs(logprobs)
    chosen = logprobs.chosen.float() - reference_chosen.float()
    rejected = logprobs.rejected.float() - reference_rejected.float()
    return chosen - rejected


def odds_ratio_loss(chosen: torch.Tensor, rejected: torch.Tensor) -> torch.Tensor:
    """ORPO's odds-ratio term on length-normalized log probabilities.

    The odds of a completion are ``p / (1 - p)``, so the log odds ratio is the difference
    of the log probabilities plus the correction below. Log probabilities are at most
    zero, which keeps the correction bounded; clamping keeps it finite when a completion
    is predicted with probability one.
    """
    chosen = chosen.clamp(max=-1e-6)
    rejected = rejected.clamp(max=-1e-6)
    log_odds = (chosen - rejected) - (torch.log1p(-chosen.exp()) - torch.log1p(-rejected.exp()))
    return -F.logsigmoid(log_odds).mean()


def dpo_objective(settings: ObjectiveSettings) -> ObjectiveLoss:
    """Direct preference optimization: a logistic loss on the reference-relative margin."""

    def objective(logprobs: Logprobs):
        margin = reference_margin(logprobs)
        loss = -F.logsigmoid(settings.beta * margin).mean()
        return loss, {
            **preference_metrics(logprobs),
            "reference margin": margin.mean().detach(),
        }

    return objective


def ipo_objective(settings: ObjectiveSettings) -> ObjectiveLoss:
    """Identity preference optimization: a squared loss toward a fixed margin.

    The target ``1 / (2 * beta)`` is where the squared loss is zero and is the reason IPO
    does not drive the margin to infinity the way an unbounded logistic loss can.
    """

    def objective(logprobs: Logprobs):
        margin = reference_margin(logprobs)
        loss = (margin - 1 / (2 * settings.beta)).square().mean()
        return loss, {
            **preference_metrics(logprobs),
            "reference margin": margin.mean().detach(),
        }

    return objective


def simpo_objective(settings: ObjectiveSettings) -> ObjectiveLoss:
    """Simple preference optimization: no reference, per-token averaging, a margin.

    Averaging makes the objective independent of completion length, and the margin makes
    zero loss reachable, so the run has a stopping point short of pushing the two
    completions arbitrarily far apart.
    """

    def objective(logprobs: Logprobs):
        margin = mean_logprob(logprobs.chosen, logprobs.chosen_lengths) - mean_logprob(
            logprobs.rejected, logprobs.rejected_lengths
        )
        loss = -F.logsigmoid(settings.beta * margin - settings.margin).mean()
        return loss, preference_metrics(logprobs)

    return objective


def orpo_objective(settings: ObjectiveSettings) -> ObjectiveLoss:
    """Odds-ratio preference optimization: a supervised term plus an odds-ratio term.

    No reference model is involved, so the supervised term on the chosen completion is
    what keeps the policy near a sensible distribution while the odds ratio widens the
    gap between the two completions.
    """

    def objective(logprobs: Logprobs):
        chosen = mean_logprob(logprobs.chosen, logprobs.chosen_lengths)
        rejected = mean_logprob(logprobs.rejected, logprobs.rejected_lengths)
        sft = -chosen.mean()
        odds = odds_ratio_loss(chosen, rejected)
        loss = sft + settings.sft_weight * odds
        return loss, {
            **preference_metrics(logprobs),
            "sft loss": sft.detach(),
            "odds loss": odds.detach(),
        }

    return objective


def apo_zero_objective(settings: ObjectiveSettings) -> ObjectiveLoss:
    """APO-zero: raise one completion's reward and lower the other's, separately.

    Where DPO acts on the difference of the two rewards, this objective acts on each
    reward on its own: ``sigmoid(reward_rejected) - sigmoid(reward_chosen)``.
    Differentiating it gives the published update exactly:
    ``-beta * [grad log p(chosen) * s'(reward_chosen)
    - grad log p(rejected) * s'(reward_rejected)]``
    where ``s'`` is the derivative of the sigmoid, which peaks at a reward of zero.
    A completion therefore moves most while the policy still agrees with the reference
    about it, and stops moving once its reward is far from zero in either direction.

    ``s'`` is at most ``1/4`` while DPO's weight on the margin is at most ``1``, so this
    objective moves a policy more gently than DPO at the same ``beta``.
    """

    def objective(logprobs: Logprobs):
        chosen, rejected = implicit_rewards(logprobs, settings.beta)
        loss = (torch.sigmoid(rejected) - torch.sigmoid(chosen)).mean()
        return loss, {
            **preference_metrics(logprobs),
            "chosen reward": chosen.mean().detach(),
            "rejected reward": rejected.mean().detach(),
        }

    return objective


OBJECTIVE_BUILDERS = {
    ObjectiveName.dpo: dpo_objective,
    ObjectiveName.ipo: ipo_objective,
    ObjectiveName.simpo: simpo_objective,
    ObjectiveName.orpo: orpo_objective,
    ObjectiveName.apo_zero: apo_zero_objective,
}


def averaged(loss: ObjectiveLoss) -> ObjectiveLoss:
    """``loss`` applied to per-token means instead of totals.

    Objectives that normalize internally, SimPO and ORPO, are unchanged by this because
    :meth:`Logprobs.averaged` leaves them with one-token completions.
    """

    def objective(logprobs: Logprobs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return loss(logprobs.averaged())

    return objective


def anchored(loss: ObjectiveLoss, weight: float) -> ObjectiveLoss:
    """``loss`` plus a charge for moving away from the reference.

    The preference term has no upper bound on how far it may push: it rewards a larger
    margin whether or not the text that produces it is anything the model would otherwise
    write, and per token the cheapest way to widen the margin is often repetitive or
    formulaic text. The penalty here is the squared per-token log ratio, so it grows in
    both directions from the reference and cannot be reduced by assigning every
    completion less probability, which a penalty on the ratio itself would allow.
    """

    def objective(logprobs: Logprobs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        reference_chosen, reference_rejected = reference_logprobs(logprobs)
        moved = 0.5 * (
            mean_logprob(logprobs.chosen - reference_chosen, logprobs.chosen_lengths).pow(2).mean()
            + mean_logprob(logprobs.rejected - reference_rejected, logprobs.rejected_lengths)
            .pow(2)
            .mean()
        )
        loss_value, metrics = loss(logprobs)
        metrics["anchor"] = moved.detach()
        return loss_value + weight * moved, metrics

    return objective


def build_objective(name: ObjectiveName, settings: ObjectiveSettings) -> Objective:
    """The objective named by ``name``, with the settings it reads already applied."""
    name = ObjectiveName(name)
    builder = OBJECTIVE_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"unknown objective {name!r}")
    loss = builder(settings)
    if settings.kl_weight > 0:
        if name in REFERENCE_FREE:
            raise ValueError(
                f"{name} compares no reference, so it has no distribution to stay near; "
                "--kl-weight needs an objective that reads one"
            )
        loss = anchored(loss, settings.kl_weight)
    return Objective(
        name=name,
        label=OBJECTIVE_LABELS[name],
        needs_reference=name not in REFERENCE_FREE,
        loss=averaged(loss) if settings.average_log_prob else loss,
    )
