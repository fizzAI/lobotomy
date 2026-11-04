"""Experimental architectures and trainers for lobotomy.

Importing this package is required for the experimental transformer extras (Engram
memory) to resolve from transformer configs, and provides the RL/OPD trainers, the
Model Ladder orchestration, benchmark/debug scripts, and the H-Net architecture.
"""

from . import engram_extra

__all__ = ["engram_extra"]
