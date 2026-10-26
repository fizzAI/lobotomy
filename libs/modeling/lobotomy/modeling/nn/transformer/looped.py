"""Traditional looped transformers with prelude, looped, and coda blocks."""

from contextlib import ExitStack, contextmanager
from typing import List, Optional

import torch
from torch.distributed import DeviceMesh

from lobotomy.modeling.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention.ring import (
    RingContextParallelStyle,
    UlyssesContextParallelStyle,
)

from ..engram import EngramConfig
from ..layer_norm import LayerNormConfig
from ..lm_head import LMHeadConfig
from .config import LoopConfig, MTPConfig, TransformerBlockConfig
from .init import InitMethod
from .model import Transformer
from .residual_gate import LoopResidualGate


class LoopedTransformer(Transformer):
    """
    A traditional looped transformer: prelude blocks run once after the embedding, a looped
    body runs a variable number of times with shared weights, and coda blocks run once before
    the LM head.

    The flat ``blocks`` collection holds the unique blocks in order (prelude, looped body,
    coda), so parameter counts, initialization, activation checkpointing, and checkpoints
    treat the looped body as a single set of blocks no matter how many times it runs.

    Cached generation keeps independent KV state for each loop iteration, so cache memory
    scales with the unrolled depth. Reset the caches before changing the loop count.

    When ``loop.residual_gate`` is set, each loop iteration's residual update passes through
    the configured :class:`LoopResidualGate` before being written to the residual stream.

    :param loop: The loop configuration, including the training loop counts to sample from
        and the loop counts to evaluate at.
    :param d_model: The model dimensionality.
    :param vocab_size: The vocab size.
    :param n_layers: The number of unique blocks, which must match the segments in ``loop``.
    :param block: The default block configuration for all segments.
    :param lm_head: The LM head configuration.

    See :class:`Transformer` for a description of the other parameters.
    """

    def __init__(
        self,
        *,
        loop: LoopConfig,
        d_model: int,
        vocab_size: int,
        n_layers: int,
        block: TransformerBlockConfig,
        lm_head: LMHeadConfig,
        embedding_norm: Optional[LayerNormConfig] = None,
        dtype: torch.dtype = torch.float32,
        init_method: InitMethod = InitMethod.normal,
        init_device: str = "cpu",
        init_seed: int = 0,
        init_std: float = 0.02,
        embedding_init_std: Optional[float] = None,
        embed_scale: Optional[float] = None,
        tie_word_embeddings: bool = False,
        engram: Optional[EngramConfig] = None,
        residual_dtype: Optional[torch.dtype] = None,
        mtp: Optional[MTPConfig] = None,
    ):
        loop.__post_init__()
        num_unique_blocks = loop.num_prelude_blocks + loop.num_loop_blocks + loop.num_coda_blocks
        if n_layers != num_unique_blocks:
            raise OLMoConfigurationError(
                f"n_layers ({n_layers}) must equal the number of unique blocks in 'loop' "
                f"({num_unique_blocks})"
            )
        if engram is not None:
            raise OLMoConfigurationError("Engram is not supported with looped transformers")
        super().__init__(
            d_model=d_model,
            vocab_size=vocab_size,
            n_layers=n_layers,
            block=block,
            lm_head=lm_head,
            embedding_norm=embedding_norm,
            dtype=dtype,
            init_method=init_method,
            init_device=init_device,
            init_seed=init_seed,
            init_std=init_std,
            embedding_init_std=embedding_init_std,
            block_overrides=loop.segment_block_overrides() or None,
            embed_scale=embed_scale,
            tie_word_embeddings=tie_word_embeddings,
            engram=engram,
            residual_dtype=residual_dtype,
            mtp=mtp,
        )
        self.loop = loop
        self.loop_residual_gate: Optional[LoopResidualGate] = (
            None
            if loop.residual_gate is None
            else loop.residual_gate.build(d_model, init_device=init_device, dtype=dtype)
        )
        self._cache_param_counts()

    def init_weights(self, *args, **kwargs) -> torch.Generator:
        """Initialize the transformer and gate using the model's seeded generator."""
        generator = super().init_weights(*args, **kwargs)
        if self.loop_residual_gate is not None:
            with torch.no_grad():
                self.loop_residual_gate.reset_parameters(generator=generator)
        return generator

    def _post_block_segment(
        self, h: torch.Tensor, h_in: torch.Tensor, segment_idx: int, block_keys: List[str]
    ) -> torch.Tensor:
        gate = self.loop_residual_gate
        if gate is None:
            return h
        if segment_idx == 0:
            return gate.start(h)
        loop_start = self.loop.num_prelude_blocks
        if block_keys == [
            str(idx) for idx in range(loop_start, loop_start + self.loop.num_loop_blocks)
        ]:
            return gate.step(h_in, h)
        gate.reset()
        return h

    @property
    def eval_loop_counts(self) -> List[int]:
        return self.loop.resolved_eval_loop_counts

    def sample_num_loops(self, generator: Optional[torch.Generator] = None) -> int:
        """
        Sample a training loop count from the configured ``loop_counts``.

        :param generator: Optional CPU generator to make sampling reproducible.
        """
        counts = self.loop.loop_counts
        if self.loop.loop_count_weights is None:
            weights = torch.ones(len(counts), device="cpu")
        else:
            weights = torch.tensor(self.loop.loop_count_weights, dtype=torch.float, device="cpu")
        index = int(torch.multinomial(weights, 1, generator=generator).item())
        return counts[index]

    def _resolve_num_loops(self, num_loops: Optional[int]) -> int:
        explicit = num_loops is not None
        if num_loops is None:
            num_loops = self.loop.default_loop_count
        if isinstance(num_loops, bool) or not isinstance(num_loops, int) or num_loops < 1:
            raise ValueError(f"'num_loops' must be a positive integer, got {num_loops}")
        if explicit and self.training and num_loops not in self.loop.loop_counts:
            raise ValueError(
                f"'num_loops' ({num_loops}) must be one of the training loop counts "
                f"{self.loop.loop_counts} while training"
            )
        return num_loops

    def _block_segments(self, num_loops: Optional[int] = None) -> List[List[str]]:
        num_loops = self._resolve_num_loops(num_loops)
        loop_start = self.loop.num_prelude_blocks
        loop_end = loop_start + self.loop.num_loop_blocks
        prelude = [str(idx) for idx in range(loop_start)]
        looped = [str(idx) for idx in range(loop_start, loop_end)]
        coda = [str(idx) for idx in range(loop_end, self.n_layers)]
        for block_key in looped:
            cache = getattr(self.blocks[block_key].attention, "kv_cache_manager", None)
            if cache is not None:
                cache.prepare_loop_caches(num_loops)
        return [prelude, *([looped] * num_loops), coda]

    @contextmanager
    def _block_segment_context(self, segment_idx: int, block_keys: List[str]):
        with ExitStack() as stack:
            if block_keys and int(block_keys[0]) == self.loop.num_prelude_blocks:
                for block_key in block_keys:
                    attention = self.blocks[block_key].attention
                    cache = getattr(attention, "kv_cache_manager", None)
                    if cache is not None:
                        attention.kv_cache_manager = cache.get_loop_cache(segment_idx - 1)
                        stack.callback(setattr, attention, "kv_cache_manager", cache)
            yield

    def num_flops_per_token(self, seq_len: int) -> int:
        flops = super().num_flops_per_token(seq_len)
        loop_start = self.loop.num_prelude_blocks
        loop_end = loop_start + self.loop.num_loop_blocks
        loop_flops = sum(
            self.blocks[str(idx)].num_flops_per_token(seq_len)
            for idx in range(loop_start, loop_end)
        )
        return int(flops + loop_flops * (self.loop.expected_loop_count - 1))

    def apply_pp(self, pp_mesh: DeviceMesh):
        raise NotImplementedError("Looped transformers do not yet support pipeline parallelism")

    def apply_tp(self, tp_mesh: DeviceMesh, float8_enabled: Optional[bool] = None):
        raise NotImplementedError("Looped transformers do not yet support tensor parallelism")

    def apply_cp(
        self,
        cp_mesh: DeviceMesh,
        ring: Optional[RingContextParallelStyle] = None,
        uly: Optional[UlyssesContextParallelStyle] = None,
    ):
        raise NotImplementedError("Looped transformers do not yet support context parallelism")
