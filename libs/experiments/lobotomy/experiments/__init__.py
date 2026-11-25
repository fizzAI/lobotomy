"""Experimental architectures and trainers for lobotomy.

Importing this package is required for the experimental transformer extras (Engram
memory) to resolve from transformer configs. It also provides the RL/OPD trainers and
benchmark and debug scripts.
"""

from . import engram_extra

__all__ = ["engram_extra"]
