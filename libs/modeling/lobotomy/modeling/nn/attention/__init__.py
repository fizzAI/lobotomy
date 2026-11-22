"""Attention sequence mixers, their configuration, and the attention backends.

This module is the public index for the package: implementations live in
:mod:`.attention`, configuration in :mod:`.config`, backend selection in :mod:`.backend`,
recurrent mixers in :mod:`.recurrent` and :mod:`.mamba2`, and context-parallel load
balancers in :mod:`.ring`.
"""

from .attention import Attention, FusedAttention, NormalizedAttention, VirtualHeadAttention
from .backend import (
    AttentionBackend,
    AttentionBackendName,
    FlashAttention2Backend,
    FlashAttention3Backend,
    FlashAttention4Backend,
    FlexAttentionBackend,
    FlexFlashAttentionBackend,
    TEAttentionBackend,
    TorchAttentionBackend,
)
from .base import SequenceMixer, SequenceMixerConfig
from .config import (
    AttentionConfig,
    AttentionType,
    GateActivation,
    GateConfig,
    GateGranularity,
    SlidingWindowAttentionConfig,
)
from .dynamic_conv import DynamicConvConfig, DynamicShortConv
from .kv_cache import KVCacheManager
from .mamba2 import Mamba2, Mamba2Config
from .recurrent import GatedDeltaNet, GatedDeltaNetConfig
from .ring import (
    RingAttentionLlama3LoadBalancer,
    RingAttentionLoadBalancer,
    RingAttentionLoadBalancerType,
    RingAttentionZigZagLoadBalancer,
    RingContextParallelStyle,
    UlyssesContextParallelStyle,
    UlyssesLoadBalancer,
)

__all__ = [
    "Attention",
    "AttentionBackend",
    "AttentionBackendName",
    "AttentionConfig",
    "AttentionType",
    "DynamicConvConfig",
    "DynamicShortConv",
    "FlashAttention2Backend",
    "FlashAttention3Backend",
    "FlashAttention4Backend",
    "FlexAttentionBackend",
    "FlexFlashAttentionBackend",
    "FusedAttention",
    "GateActivation",
    "GateConfig",
    "GateGranularity",
    "GatedDeltaNet",
    "GatedDeltaNetConfig",
    "KVCacheManager",
    "Mamba2",
    "Mamba2Config",
    "NormalizedAttention",
    "RingAttentionLlama3LoadBalancer",
    "RingAttentionLoadBalancer",
    "RingAttentionLoadBalancerType",
    "RingAttentionZigZagLoadBalancer",
    "RingContextParallelStyle",
    "SequenceMixer",
    "SequenceMixerConfig",
    "SlidingWindowAttentionConfig",
    "TEAttentionBackend",
    "TorchAttentionBackend",
    "UlyssesContextParallelStyle",
    "UlyssesLoadBalancer",
    "VirtualHeadAttention",
]
