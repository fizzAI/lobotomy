"""Objectives for offline preference optimization over paired examples.

Every objective takes the same argument, a :class:`Logprobs` of what the policy and
(where used) a frozen reference assign to both completions, and returns a loss and the
values worth reporting. The training loop therefore does not learn a new signature per
method.

The four differ along three axes, which is what makes one table enough:

- whether they compare against a reference model (DPO, IPO) or not (SimPO, ORPO);
- whether they use the summed log probability of the completion or its per-token mean
  (DPO and IPO use the sum; SimPO and ORPO normalize, so a longer completion does not
  earn a larger margin on its own);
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


OBJECTIVE_LABELS = {
    ObjectiveName.dpo: "DPO",
    ObjectiveName.ipo: "IPO",
    ObjectiveName.simpo: "SimPO",
    ObjectiveName.orpo: "ORPO",
}

#: Whether an objective scores the policy against a frozen reference model.
REFERENCE_FREE = frozenset({ObjectiveName.simpo, ObjectiveName.orpo})

#: Objective metric key to the name it is reported under.
METRIC_NAMES = {
    "accuracy": "train/preference accuracy",
    "margin": "train/logprob margin",
    "reference margin": "train/reference margin",
    "normalized margin": "train/normalized margin",
    "sft loss": "train/SFT loss",
    "odds loss": "train/odds ratio loss",
}


@dataclass(frozen=True)
class ObjectiveSettings:
    """The knobs the objectives read, whether or not the chosen one uses them."""

    beta: float = 0.1
    margin: float = 1.0
    """SimPO's target difference between the two normalized log probabilities."""
    sft_weight: float = 0.1
    """Weight of ORPO's supervised term relative to its odds-ratio term."""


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
    """How often and by how much the policy prefers the chosen completion."""
    return {
        "accuracy": (logprobs.chosen > logprobs.rejected).float().mean().detach(),
        "margin": (logprobs.chosen - logprobs.rejected).mean().detach(),
    }


def mean_logprob(logprobs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Per-token mean of a summed log probability."""
    return logprobs.float() / lengths.clamp_min(1).float()


def reference_margin(logprobs: Logprobs) -> torch.Tensor:
    """How much more the policy favors the chosen completion than the reference does.

    This is the learned quantity for DPO and IPO: not the policy's margin, but the
    change in its margin relative to the model it started from.
    """
    if logprobs.reference_chosen is None or logprobs.reference_rejected is None:
        raise ValueError("this objective needs reference log probabilities")
    chosen = logprobs.chosen.float() - logprobs.reference_chosen.float()
    rejected = logprobs.rejected.float() - logprobs.reference_rejected.float()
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
        return loss, {
            **preference_metrics(logprobs),
            "normalized margin": margin.mean().detach(),
        }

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


OBJECTIVE_BUILDERS = {
    ObjectiveName.dpo: dpo_objective,
    ObjectiveName.ipo: ipo_objective,
    ObjectiveName.simpo: simpo_objective,
    ObjectiveName.orpo: orpo_objective,
}


def build_objective(name: ObjectiveName, settings: ObjectiveSettings) -> Objective:
    """The objective named by ``name``, with the settings it reads already applied."""
    name = ObjectiveName(name)
    builder = OBJECTIVE_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"unknown objective {name!r}")
    return Objective(
        name=name,
        label=OBJECTIVE_LABELS[name],
        needs_reference=name not in REFERENCE_FREE,
        loss=builder(settings),
    )
