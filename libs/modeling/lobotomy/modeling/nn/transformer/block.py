import math
from abc import abstractmethod
from typing import cast

import torch
from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import Placement, Shard
from torch.distributed.tensor.parallel import PrepareModuleInput, parallelize_module

from lobotomy.modeling.distributed.parallel.tensor_parallel import SequenceParallel

from ..attention.base import SequenceMixerConfig
from ..attention.ring import RingContextParallelStyle, UlyssesContextParallelStyle
from ..attention_residual import AttentionResidual, AttentionResidualConfig
from ..buffer_cache import BufferCache
from ..dropout import DropoutConfig
from ..feed_forward import FeedForwardConfig
from ..hyper_connection import HyperConnection, HyperConnectionConfig
from ..layer_norm import LayerNormConfig
from ..residual_stream import ResidualConnection, ResidualStream
from .config import TransformerDataParallelWrappingStrategy


class TransformerBlockBase(nn.Module):
    """
    Base class for transformer block implementations.
    """

    def __init__(self, *, n_layers: int):
        super().__init__()
        self.n_layers = n_layers

    def branch_input(
        self, state: torch.Tensor, norm: nn.Module, dropout: nn.Module
    ) -> torch.Tensor:
        """Return the tensor a branch reads: its norm output, masked if a mask is configured.

        The mask belongs on the normalized input rather than on the branch output, because the
        norm after the residual addition divides by a shared root mean square, and masking the
        branch output before that addition shifts the mean the following linear layer sees.
        See https://arxiv.org/abs/2610.04518 for the analysis, and
        :class:`~lobotomy.modeling.nn.dropout.VariancePreservingDropout` for the mask that
        keeps the variance as well as the mean.
        """
        return dropout(norm(state))

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Run the block on the input ``x``.

        :param x: The input of shape ``(batch_size, seq_len, d_model)``.
        """
        raise NotImplementedError

    def apply_pp(self, pp_mesh: DeviceMesh):
        del pp_mesh

    @abstractmethod
    def apply_tp(
        self, tp_mesh: DeviceMesh, *, input_layout: Placement, float8_enabled: bool = False
    ):
        raise NotImplementedError

    @abstractmethod
    def apply_cp(
        self,
        cp_mesh: DeviceMesh,
        ring: RingContextParallelStyle | None = None,
        uly: UlyssesContextParallelStyle | None = None,
    ):
        raise NotImplementedError

    def apply_compile(self, *, mode: str = "default"):
        """Compile this block with the selected :func:`torch.compile` mode."""
        self.compile(fullgraph=False, mode=mode)

    @abstractmethod
    def apply_fsdp(
        self,
        dp_mesh: DeviceMesh | None = None,
        prefetch_factor: int = 0,
        wrapping_strategy: TransformerDataParallelWrappingStrategy = TransformerDataParallelWrappingStrategy.full,
        **fsdp_kwargs,
    ):
        raise NotImplementedError

    @abstractmethod
    def num_flops_per_token(self, seq_len: int) -> int:
        raise NotImplementedError


def build_branch_norm(
    layer_norm: LayerNormConfig,
    d_model: int,
    init_device: str,
    hyper_connection: HyperConnectionConfig | None,
) -> nn.Module:
    """Build the norm that precedes a branch.

    A hyperconnected branch reads the gate-mixed stream, so it applies no norm of
    its own unless the configuration asks for one.
    """
    if hyper_connection is not None and not hyper_connection.branch_norm:
        return nn.Identity()
    return layer_norm.build(d_model, init_device=init_device)


def build_residual_connection(
    *,
    d_model: int,
    hyper_connection: HyperConnectionConfig | None,
    alpha: float,
    dropout: float,
    index: int,
    init_device: str,
    dtype: torch.dtype | None,
) -> ResidualConnection:
    """Build the module that carries the residual stream across one branch."""
    if hyper_connection is None:
        return ResidualStream(alpha=alpha, dropout=dropout)
    return HyperConnection(
        d_model,
        hyper_connection,
        index=index,
        init_device=init_device,
        dtype=dtype,
        alpha=alpha,
        dropout=dropout,
    )


class TransformerBlock(TransformerBlockBase):
    """
    A typical "Llama-style" transformer block implementation.

    :param d_model: The model dimensionality.
    :param block_idx: The index/position of the block within the model. Ranges from 0 to ``n_layers - 1``.
    :param sequence_mixer: The sequence mixer module config (e.g. attention, recurrent, convolution, etc.).
    :param feed_forward: The feed forward module config.
    :param layer_norm: The layer norm config for both the attention LN and the feed forward LN.
    :param dropout: Dropout probability, applied to each branch output before it is added to
        the residual stream.
    :param branch_input_dropout: A mask on each normalized branch input, where ``dropout``
        masks each branch output instead. Omitted means no mask on the branch inputs.
    :param init_device: The device used when initializing parameters.
    :param hyper_connection: Replace the plain residual streams with hyperconnections, which
        carry ``streams`` copies of the residual stream between branches.
    """

    def __init__(
        self,
        *,
        d_model: int,
        block_idx: int,
        n_layers: int,
        sequence_mixer: SequenceMixerConfig,
        feed_forward: FeedForwardConfig,
        layer_norm: LayerNormConfig,
        dropout: float = 0.0,
        branch_input_dropout: DropoutConfig | None = None,
        attention_residual_alpha: float = 1.0,
        feed_forward_residual_alpha: float = 1.0,
        init_device: str = "cpu",
        cache: BufferCache | None = None,
        hyper_connection: HyperConnectionConfig | None = None,
    ):
        super().__init__(n_layers=n_layers)
        self.d_model = d_model
        self.block_idx = block_idx

        # NOTE: The `self.attention` naming is kept for backwards compatibility with old checkpoints.
        # `self.attention` could contain any `SequenceMixer` implementation, such as a `GatedDeltaNet`.
        # Generally it's ok to think of these as "attention" modules at the block level.
        self.attention = sequence_mixer.build(
            d_model, layer_idx=block_idx, n_layers=n_layers, init_device=init_device, cache=cache
        )
        self.feed_forward = feed_forward.build(d_model=d_model, init_device=init_device)
        self.attention_norm = build_branch_norm(layer_norm, d_model, init_device, hyper_connection)
        self.feed_forward_norm = build_branch_norm(
            layer_norm, d_model, init_device, hyper_connection
        )
        branch_input_dropout = branch_input_dropout or DropoutConfig()
        self.attention_input_dropout = branch_input_dropout.build()
        self.feed_forward_input_dropout = branch_input_dropout.build()
        # Both a plain residual stream and a hyperconnection carry the state across a branch, so
        # they share these attributes regardless of which one is built.
        self.attention_residual_stream = build_residual_connection(
            d_model=d_model,
            hyper_connection=hyper_connection,
            alpha=attention_residual_alpha,
            dropout=dropout,
            index=2 * block_idx,
            init_device=init_device,
            dtype=self.feed_forward.w1.weight.dtype if hyper_connection is not None else None,
        )
        self.feed_forward_residual_stream = build_residual_connection(
            d_model=d_model,
            hyper_connection=hyper_connection,
            alpha=feed_forward_residual_alpha,
            dropout=dropout,
            index=2 * block_idx + 1,
            init_device=init_device,
            dtype=self.feed_forward.w1.weight.dtype if hyper_connection is not None else None,
        )

    def _branch(self, state: torch.Tensor, residual: ResidualConnection, branch) -> torch.Tensor:
        """Run ``branch`` between the two halves of its residual connection."""
        branch_input, handle = residual.read(state)
        return residual.update(state, branch(branch_input), handle)

    def forward(
        self,
        x: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        h = self._branch(
            x,
            self.attention_residual_stream,
            lambda branch_input: self.attention(
                self.branch_input(branch_input, self.attention_norm, self.attention_input_dropout),
                **kwargs,
            ),
        )
        return self._branch(
            h,
            self.feed_forward_residual_stream,
            lambda branch_input: self.feed_forward(
                self.branch_input(
                    branch_input, self.feed_forward_norm, self.feed_forward_input_dropout
                )
            ),
        )

    def apply_tp(
        self, tp_mesh: DeviceMesh, *, input_layout: Placement, float8_enabled: bool = False
    ):
        parallelize_module(
            self,
            device_mesh=tp_mesh,
            parallelize_plan=PrepareModuleInput(
                input_layouts=(input_layout,),
                desired_input_layouts=(Shard(1),),
            ),
        )

        parallelize_module(
            self.attention_norm, device_mesh=tp_mesh, parallelize_plan=SequenceParallel()
        )
        parallelize_module(
            self.attention_input_dropout, device_mesh=tp_mesh, parallelize_plan=SequenceParallel()
        )
        parallelize_module(
            self.attention_residual_stream.dropout,
            device_mesh=tp_mesh,
            parallelize_plan=SequenceParallel(),
        )

        self.attention.apply_tp(
            tp_mesh,
            input_layout=Shard(1),
            output_layout=Shard(1),
            use_local_output=False,
            float8_enabled=float8_enabled,
        )

        parallelize_module(
            self.feed_forward_norm, device_mesh=tp_mesh, parallelize_plan=SequenceParallel()
        )
        parallelize_module(
            self.feed_forward_input_dropout,
            device_mesh=tp_mesh,
            parallelize_plan=SequenceParallel(),
        )
        parallelize_module(
            self.feed_forward_residual_stream.dropout,
            device_mesh=tp_mesh,
            parallelize_plan=SequenceParallel(),
        )

        self.feed_forward.apply_tp(
            tp_mesh,
            input_layout=Shard(1),
            output_layout=Shard(1),
            use_local_output=False,
            float8_enabled=float8_enabled,
        )

    def apply_cp(
        self,
        cp_mesh: DeviceMesh,
        ring: RingContextParallelStyle | None = None,
        uly: UlyssesContextParallelStyle | None = None,
    ):
        self.attention.apply_cp(cp_mesh, ring=ring, uly=uly)

    def apply_fsdp(
        self,
        dp_mesh: DeviceMesh | None = None,
        prefetch_factor: int = 0,
        wrapping_strategy: TransformerDataParallelWrappingStrategy = TransformerDataParallelWrappingStrategy.full,
        **fsdp_kwargs,
    ):
        if wrapping_strategy == TransformerDataParallelWrappingStrategy.fine_grained:
            fsdp_att = cast("FSDPModule", fully_shard(self.attention, mesh=dp_mesh, **fsdp_kwargs))
            fsdp_mlp = cast(
                "FSDPModule", fully_shard(self.feed_forward, mesh=dp_mesh, **fsdp_kwargs)
            )
            fsdp_root = cast("FSDPModule", fully_shard(self, mesh=dp_mesh, **fsdp_kwargs))
            if prefetch_factor > 0:
                fsdp_root.set_modules_to_forward_prefetch([fsdp_att])
                fsdp_att.set_modules_to_forward_prefetch([fsdp_mlp])
        else:
            fully_shard(self, mesh=dp_mesh, **fsdp_kwargs)

    def num_flops_per_token(self, seq_len: int) -> int:
        attn_flops = self.attention.num_flops_per_token(seq_len)
        ff_flops = self.feed_forward.num_flops_per_token(seq_len)
        return attn_flops + ff_flops


class AttentionResidualTransformerBlock(TransformerBlock):
    """Dense block carrying AttnRes sources through checkpoint boundaries.

    :param reordered_norm: Normalize branch outputs instead of branch inputs,
        matching :class:`ReorderedNormTransformerBlock`.
    """

    def __init__(
        self, *, attention_residual: AttentionResidualConfig, reordered_norm: bool = False, **kwargs
    ):
        super().__init__(**kwargs)
        self.reordered_norm = reordered_norm
        # Only the boundary pattern matters to the graph, not the absolute layer index.
        self.attention_starts_residual_block = (
            2 * self.block_idx
        ) % attention_residual.block_size == 0
        self.feed_forward_starts_residual_block = (
            2 * self.block_idx + 1
        ) % attention_residual.block_size == 0
        self.attention_residual = AttentionResidual(
            self.d_model,
            attention_residual.eps,
            kwargs.get("init_device", "cpu"),
            backend=attention_residual.backend,
            fla_checkpoint_level=attention_residual.fla_checkpoint_level,
            fla_fuse_norm=attention_residual.fla_fuse_norm,
            fla_reuse_rms=attention_residual.fla_reuse_rms,
            dtype=next(self.feed_forward.parameters()).dtype,
        )
        self.feed_forward_residual = AttentionResidual(
            self.d_model,
            attention_residual.eps,
            kwargs.get("init_device", "cpu"),
            backend=attention_residual.backend,
            fla_checkpoint_level=attention_residual.fla_checkpoint_level,
            fla_fuse_norm=attention_residual.fla_fuse_norm,
            fla_reuse_rms=attention_residual.fla_reuse_rms,
            dtype=next(self.feed_forward.parameters()).dtype,
        )

    def _residual_branch(self, h, mixer, norm, stream, *, normalized=False, **kwargs):
        branch_input = h if self.reordered_norm or normalized else norm(h)
        output = mixer(branch_input, **kwargs)
        if self.reordered_norm:
            output = norm(output)
        return stream.scale_output(output)

    def _attention_branch(self, h, *, normalized=False, **kwargs):
        return self._residual_branch(
            h,
            self.attention,
            self.attention_norm,
            self.attention_residual_stream,
            normalized=normalized,
            **kwargs,
        )

    def _feed_forward_branch(self, h, *, normalized=False):
        return self._residual_branch(
            h,
            self.feed_forward,
            self.feed_forward_norm,
            self.feed_forward_residual_stream,
            normalized=normalized,
        )

    def forward(
        self,
        x,
        *,
        residual_sources=None,
        residual_rms=None,
        return_rms=False,
        **kwargs,
    ):
        """Return the newest source, updated history, and optionally reusable RMS statistics.

        ``x`` is unused. Statistics describe only the unchanged history prefix.
        """
        del x
        if residual_sources is None:
            raise ValueError("AttnRes blocks require residual_sources")
        sources = residual_sources
        for offset, residual, starts_block in (
            (
                0,
                self.attention_residual,
                self.attention_starts_residual_block,
            ),
            (
                1,
                self.feed_forward_residual,
                self.feed_forward_starts_residual_block,
            ),
        ):
            normalized = residual.fla_fuse_norm and not self.reordered_norm
            norm = (
                (self.attention_norm if offset == 0 else self.feed_forward_norm)
                if normalized
                else None
            )
            h, residual_rms = residual(
                sources,
                norm=norm,
                cached_rms=residual_rms,
                return_rms=True,
            )
            output = (
                self._attention_branch(h, normalized=normalized, **kwargs)
                if offset == 0
                else self._feed_forward_branch(h, normalized=normalized)
            )
            source_dtype = sources[0].dtype
            if isinstance(sources, tuple):
                dtype = torch.promote_types(sources[0].dtype, output.dtype)
                sources = tuple(source.to(dtype) for source in sources)
                output = output.to(dtype)
                sources = (
                    (*sources, output) if starts_block else (*sources[:-1], sources[-1] + output)
                )
            elif starts_block:
                sources = torch.cat((sources, output.unsqueeze(0)), dim=0)
            else:
                sources = torch.cat((sources[:-1], (sources[-1] + output).unsqueeze(0)), dim=0)
            if sources[0].dtype != source_dtype:
                residual_rms = None
            if residual_rms is not None and not starts_block:
                residual_rms = residual_rms[:-1]
        result = (sources[-1], sources)
        return (*result, residual_rms) if return_rms else result

    def apply_compile(self, *, mode: str = "default"):
        """Compile reusable branches independently of the number of FLA history sources."""
        if self.attention_residual.backend == "fla":
            self._attention_branch = torch.compile(  # type: ignore[method-assign]
                self._attention_branch, fullgraph=False, mode=mode
            )
            self._feed_forward_branch = torch.compile(  # type: ignore[method-assign]
                self._feed_forward_branch, fullgraph=False, mode=mode
            )
        else:
            super().apply_compile(mode=mode)


class LayerNormScaledTransformerBlock(TransformerBlock):
    """
    A variant of ``TransformerBlock`` that applies
    `LayerNorm Scaling (LNS) <https://github.com/lmsdss/LayerNorm-Scaling>`_.

    Each LayerNorm output is multiplied by ``1 / sqrt(layer_id)`` where ``layer_id`` is the
    1-based position of the block inside the transformer. Keeping this logic in a dedicated
    subclass ensures that the vanilla ``TransformerBlock`` remains simple and easy to reason
    about.
    """

    def __init__(
        self,
        *,
        d_model: int,
        block_idx: int,
        n_layers: int,
        sequence_mixer: SequenceMixerConfig,
        feed_forward: FeedForwardConfig,
        layer_norm: LayerNormConfig,
        dropout: float = 0.0,
        branch_input_dropout: DropoutConfig | None = None,
        attention_residual_alpha: float = 1.0,
        feed_forward_residual_alpha: float = 1.0,
        init_device: str = "cpu",
        cache: BufferCache | None = None,
    ):
        super().__init__(
            d_model=d_model,
            block_idx=block_idx,
            n_layers=n_layers,
            sequence_mixer=sequence_mixer,
            feed_forward=feed_forward,
            layer_norm=layer_norm,
            dropout=dropout,
            branch_input_dropout=branch_input_dropout,
            attention_residual_alpha=attention_residual_alpha,
            feed_forward_residual_alpha=feed_forward_residual_alpha,
            init_device=init_device,
            cache=cache,
        )

        # LayerNorm scaling factor 1/sqrt(layer_id), where layer_id is 1-based.
        ln_scale_value = 1.0 / math.sqrt(block_idx + 1)
        self.register_buffer("ln_scale", torch.tensor(ln_scale_value, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        scale = self.ln_scale.to(dtype=x.dtype, device=x.device)
        h = self._branch(
            x,
            self.attention_residual_stream,
            lambda branch_input: self.attention(
                self.branch_input(branch_input, self.attention_norm, self.attention_input_dropout)
                * scale,
                **kwargs,
            ),
        )
        return self._branch(
            h,
            self.feed_forward_residual_stream,
            lambda branch_input: self.feed_forward(
                self.branch_input(
                    branch_input, self.feed_forward_norm, self.feed_forward_input_dropout
                )
                * scale
            ),
        )


class ReorderedNormTransformerBlock(TransformerBlock):
    """
    Like :class:`TransformerBlock` except that the attention norm is applied on the output
    of attention instead of the input, and likewise the feed-forward norm is applied on the output
    of the feed-forward instead of the input.
    """

    def forward(
        self,
        x: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        h = self._branch(
            x,
            self.attention_residual_stream,
            lambda branch_input: self.attention_norm(self.attention(branch_input, **kwargs)),
        )
        return self._branch(
            h,
            self.feed_forward_residual_stream,
            lambda branch_input: self.feed_forward_norm(self.feed_forward(branch_input)),
        )


class PeriNormTransformerBlock(TransformerBlock):
    """
    A transformer block in the style of `Peri-LN <https://arxiv.org/pdf/2502.02732>`_.
    """

    def __init__(
        self,
        *,
        d_model: int,
        block_idx: int,
        n_layers: int,
        sequence_mixer: SequenceMixerConfig,
        feed_forward: FeedForwardConfig,
        layer_norm: LayerNormConfig,
        dropout: float = 0.0,
        attention_residual_alpha: float = 1.0,
        feed_forward_residual_alpha: float = 1.0,
        init_device: str = "cpu",
        cache: BufferCache | None = None,
    ):
        super().__init__(
            d_model=d_model,
            block_idx=block_idx,
            n_layers=n_layers,
            sequence_mixer=sequence_mixer,
            feed_forward=feed_forward,
            layer_norm=layer_norm,
            dropout=dropout,
            attention_residual_alpha=attention_residual_alpha,
            feed_forward_residual_alpha=feed_forward_residual_alpha,
            init_device=init_device,
            cache=cache,
        )
        self.post_attention_norm = layer_norm.build(d_model, init_device=init_device)
        self.post_feed_forward_norm = layer_norm.build(d_model, init_device=init_device)

    def forward(
        self,
        x: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        h = self._branch(
            x,
            self.attention_residual_stream,
            lambda branch_input: self.post_attention_norm(
                self.attention(self.attention_norm(branch_input), **kwargs)
            ),
        )
        return self._branch(
            h,
            self.feed_forward_residual_stream,
            lambda branch_input: self.post_feed_forward_norm(
                self.feed_forward(self.feed_forward_norm(branch_input))
            ),
        )

    def apply_tp(
        self, tp_mesh: DeviceMesh, *, input_layout: Placement, float8_enabled: bool = False
    ):
        super().apply_tp(tp_mesh, input_layout=input_layout, float8_enabled=float8_enabled)
        parallelize_module(
            self.post_feed_forward_norm, device_mesh=tp_mesh, parallelize_plan=SequenceParallel()
        )
        parallelize_module(
            self.post_attention_norm, device_mesh=tp_mesh, parallelize_plan=SequenceParallel()
        )
