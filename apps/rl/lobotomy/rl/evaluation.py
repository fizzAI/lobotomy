"""Held-out reward evaluation on the environment's eval prompts."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from lobotomy.cli.callbacks import Callback

from .envs import Environment

if TYPE_CHECKING:
    from lobotomy.experiments.rl import RLTrainModule


@dataclass
class RLEvalCallback(Callback):
    """Generate completions for held-out prompts and record their rewards.

    Runs at every ``eval_interval`` optimizer steps using the train module's
    :meth:`eval_rollouts`, so evaluation shares the policy's sampling settings and
    adds no new inference code. Metrics are recorded under ``rl/eval/*``. The prompt
    list is supplied at startup from the built environment; an empty list disables
    evaluation.
    """

    eval_interval: int = 50
    prompts: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if self.eval_interval < 0:
            raise ValueError("eval_interval must be nonnegative (0 disables evaluation)")

    def post_step(self):
        if not self.prompts or not self.eval_interval or self.step % self.eval_interval:
            return
        module = cast("RLTrainModule", self.trainer.train_module)
        metrics = module.eval_rollouts({"prompts": self.prompts})
        for name, value in metrics.items():
            self.trainer.record_metric(f"eval/{name}", value, namespace="rl")


def attach_eval_prompts(callbacks: dict[str, Any], env: Environment) -> None:
    """Give the eval callback its held-out prompts after the environment is built."""
    callback = callbacks.get("rl_eval")
    if isinstance(callback, RLEvalCallback):
        callback.prompts = list(env.eval_prompts)
