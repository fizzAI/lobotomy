"""Environment interface: prompt records plus reward functions, selected by name.

An environment is everything the RL objective needs besides the policy: the prompts
to complete and the scores that judge completions. Environments are registered
:class:`EnvConfig` subclasses, so ``--env.type=NAME`` selects one and ``--env.FIELD=VALUE``
tunes it exactly like ``--train_module.optim.type=...`` tunes the optimizer.

To add an environment, create a module beside this one, subclass :class:`EnvConfig`,
decorate it with ``@EnvConfig.register("name")``, implement :meth:`EnvConfig.build`,
and import the module in ``envs/__init__.py``. Nothing else in the app changes.
"""

from abc import ABCMeta, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from lobotomy.config import Config, Registrable
from lobotomy.experiments.rl import RewardSpec
from lobotomy.modeling.tokenizer import TokenizerLike


@dataclass
class Environment:
    """Built prompts and rewards, ready for the RL trainer.

    Prompt records hold unpadded ``input_ids`` and optional ``metadata`` dictionaries;
    reward functions read the metadata to score decoded completions. Eval prompts are
    held out from training and scored by the same rewards.
    """

    train_prompts: list[dict[str, Any]]
    rewards: list[RewardSpec]
    eval_prompts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EnvConfig(Config, Registrable, metaclass=ABCMeta):
    """Typed environment settings; :meth:`build` turns them into prompts and rewards.

    ``seed`` makes prompt sampling reproducible. Eval prompts are sampled independently
    so they stay held out. Builds must be deterministic given the config and tokenizer.
    """

    seed: int = 0
    num_prompts: int = 256
    num_eval_prompts: int = 32

    def __post_init__(self, type: str | None):  # noqa: A002 - Registrable's InitVar name
        del type
        if self.num_prompts < 1 or self.num_eval_prompts < 0:
            raise ValueError("num_prompts must be positive and num_eval_prompts nonnegative")

    @abstractmethod
    def build(self, tokenizer: TokenizerLike) -> Environment:
        """Tokenize prompts and pair them with reward functions.

        Prompt token lengths must fit the training context budget
        (``train_module.max_sequence_length - train_module.generation.max_new_tokens``);
        the app validates every record at startup.
        """
        raise NotImplementedError
