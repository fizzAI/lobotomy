"""Hyperconnections: parallel residual streams with learned gates.

Exports are re-exported here so existing imports from
``lobotomy.modeling.nn.hyper_connection`` keep working.
"""

from .config import HyperConnectionConfig, HyperGateConfig, HyperMixerConfig
from .connection import HyperConnection, StreamRead
from .gate import HyperGate

__all__ = [
    "HyperConnection",
    "HyperConnectionConfig",
    "HyperGate",
    "HyperGateConfig",
    "HyperMixerConfig",
    "StreamRead",
]
