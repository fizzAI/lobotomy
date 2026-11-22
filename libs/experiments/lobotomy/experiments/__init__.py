"""Experimental architectures and trainers for lobotomy.

Importing this package is required for the experimental transformer extras (Engram
memory) to resolve from transformer configs, and registers the H-Net family with the
core checkpoint tools. It also provides the RL/OPD trainers, the Model Ladder
orchestration, benchmark/debug scripts, and the H-Net architecture.
"""

from lobotomy.modeling.checkpoint_family import register_checkpoint_family

from . import engram_extra
from .nn.hnet.family import HNET_FAMILY

register_checkpoint_family(HNET_FAMILY)

__all__ = ["engram_extra"]
