"""Compile-compatible bindings to the pinned FLA Triton AttnRes kernels.

Keep pointer construction and alignment checks inside opaque custom operators.
Using FLA's low-level forward/backward avoids tracing Python ``data_ptr()`` calls.
Separate-source operators avoid retaining a copied history at every sublayer;
tensorized operators support dynamic depth without specializing on a source tuple.
FLA is imported only when a real CUDA operator runs.
"""

import torch

from lobotomy.runtime.accelerator import resolve


def _aligned_sources(values) -> tuple[torch.Tensor, ...]:
    # A contiguous depth slice can still have an unaligned storage offset, e.g.
    # BF16 histories with an odd width and token count. FLA requires 16-byte alignment.
    sources = []
    for value in values:
        aligned = value.contiguous()
        if aligned.data_ptr() % 16:
            aligned = aligned.clone()
        sources.append(aligned)
    return tuple(sources)


def _forward_impl(sources, query, key_scale, eps, checkpoint_level):
    try:
        import triton
        from fla.ops.attnres.fused import _build_ptr_table, attnres_fwd_kernel
    except ImportError as exc:
        raise ImportError(
            "The FLA AttnRes backend requires the pinned FLA dependency; "
            "install OLMo-core with the 'fla' extra."
        ) from exc

    with resolve(sources[0].device).device_guard(sources[0].device):
        sources = _aligned_sources(sources)
        pointers = _build_ptr_table(sources)
        depth, width = len(sources), sources[0].shape[-1]
        num_tokens = sources[0].numel() // width
        first = sources[0]
        output = torch.empty_like(first)
        # FLA's stock launcher saves this in the residual dtype. Retain FP32
        # precision for backward, matching the PyTorch reference's mixed sum.
        pre_norm = (
            first.new_empty(first.shape, dtype=torch.float32)
            if checkpoint_level == 0
            else first.new_empty(0)
        )
        rstd = first.new_empty((depth, *first.shape[:-1]), dtype=torch.float32)
        logits = torch.empty_like(rstd)
        lse = first.new_empty(first.shape[:-1], dtype=torch.float32)
        attnres_fwd_kernel[(num_tokens,)](
            q=query.contiguous(),
            res=pointers,
            w=key_scale.contiguous(),
            ow=None,
            o=output,
            o_pre=pre_norm if checkpoint_level == 0 else None,
            rstd=rstd,
            logit=logits,
            lse=lse,
            N=num_tokens,
            L=depth,
            L2=len(pointers),
            D=width,
            eps=eps,
            scale=1.0,
            BD=triton.next_power_of_2(width),
            HAS_ONORM=False,
            SAVE_OPRE=checkpoint_level == 0,
        )
    return output, pre_norm, rstd, logits, lse


@torch.library.custom_op("lobotomy::attention_residual_fla_forward", mutates_args=())
def _forward(
    values: torch.Tensor,
    query: torch.Tensor,
    key_scale: torch.Tensor,
    eps: float,
    checkpoint_level: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _forward_impl(tuple(values.unbind(0)), query, key_scale, eps, checkpoint_level)


@_forward.register_fake
def _forward_fake(values, query, key_scale, eps, checkpoint_level):
    del query, key_scale, eps
    shape = values.shape[1:]
    stats_shape = values.shape[:-1]
    return (
        values.new_empty(shape),
        (
            values.new_empty(shape, dtype=torch.float32)
            if checkpoint_level == 0
            else values.new_empty(0)
        ),
        values.new_empty(stats_shape, dtype=torch.float32),
        values.new_empty(stats_shape, dtype=torch.float32),
        values.new_empty(shape[:-1], dtype=torch.float32),
    )


def _backward_impl(
    sources,
    query,
    key_scale,
    pre_norm,
    rstd,
    logits,
    lse,
    grad_output,
    eps,
    checkpoint_level,
    tensorized,
):
    import triton
    from fla.ops.attnres.fused import (
        _build_ptr_table,
        attnres_bwd_kernel_dqdw,
        attnres_bwd_kernel_dv,
    )

    with resolve(sources[0].device).device_guard(sources[0].device):
        sources = _aligned_sources(sources)
        depth, width = len(sources), sources[0].shape[-1]
        num_tokens = sources[0].numel() // width
        # Contiguous gradient slices avoid FLA's per-source allocations and a stack.
        # Odd-sized slices need separate buffers to satisfy its pointer alignment.
        if tensorized and (depth == 1 or sources[0].numel() * sources[0].element_size() % 16 == 0):
            grad_values = sources[0].new_empty((depth, *sources[0].shape))
            grad_sources = tuple(grad_values.unbind(0))
        else:
            grad_values = None
            grad_sources = tuple(torch.empty_like(source) for source in sources)
        pointers = _build_ptr_table(sources)
        grad_pointers = _build_ptr_table(grad_sources)
        grad_qw = sources[0].new_empty(sources[0].shape, dtype=torch.float32)
        grad_query = query.new_empty(query.shape)
        grad_scale = key_scale.new_empty(key_scale.shape)
        attnres_bwd_kernel_dv[(num_tokens,)](
            do=grad_output.contiguous(),
            q=query.contiguous(),
            res=pointers,
            w=key_scale.contiguous(),
            ow=None,
            o_pre=pre_norm if checkpoint_level == 0 else None,
            rstd=rstd,
            logit=logits,
            lse=lse,
            dres=grad_pointers,
            dqw=grad_qw,
            dow_partial=None,
            N=num_tokens,
            L=depth,
            L2=len(pointers),
            D=width,
            eps=eps,
            scale=1.0,
            BD=triton.next_power_of_2(width),
            HAS_ONORM=False,
            SAVE_OPRE=checkpoint_level == 0,
        )
        attnres_bwd_kernel_dqdw[lambda meta: (triton.cdiv(width, meta["BD"]),)](
            q=query.contiguous(),
            w=key_scale.contiguous(),
            dqw=grad_qw,
            dow_partial=None,
            dq=grad_query,
            dw=grad_scale,
            dow=None,
            N=num_tokens,
            D=width,
            HAS_ONORM=False,
        )
        if not tensorized:
            return list(grad_sources), grad_query, grad_scale
        if grad_values is None:
            grad_values = torch.stack(grad_sources)
        return grad_values, grad_query, grad_scale


@torch.library.custom_op("lobotomy::attention_residual_fla_backward", mutates_args=())
def _backward(
    values: torch.Tensor,
    query: torch.Tensor,
    key_scale: torch.Tensor,
    pre_norm: torch.Tensor,
    rstd: torch.Tensor,
    logits: torch.Tensor,
    lse: torch.Tensor,
    grad_output: torch.Tensor,
    eps: float,
    checkpoint_level: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _backward_impl(
        tuple(values.unbind(0)),
        query,
        key_scale,
        pre_norm,
        rstd,
        logits,
        lse,
        grad_output,
        eps,
        checkpoint_level,
        True,
    )


@_backward.register_fake
def _backward_fake(
    values, query, key_scale, pre_norm, rstd, logits, lse, grad_output, eps, checkpoint_level
):
    return (
        values.new_empty(values.shape),
        query.new_empty(query.shape),
        key_scale.new_empty(key_scale.shape),
    )


def _setup_context(ctx, inputs, output):
    values, query, key_scale, ctx.eps, ctx.checkpoint_level = inputs
    ctx.save_for_backward(values, query, key_scale, *output[1:])
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)


def _autograd_backward(ctx, grad_output, *grad_stats):
    return (
        *_backward(*ctx.saved_tensors, grad_output, ctx.eps, ctx.checkpoint_level),
        None,
        None,
    )


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)


def attention_residual_fla(
    values: torch.Tensor,
    query: torch.Tensor,
    key_scale: torch.Tensor,
    eps: float,
    checkpoint_level: int,
) -> torch.Tensor:
    """Aggregate a tensorized history with FLA; supports first-order gradients only."""
    if (
        values.ndim < 2
        or query.ndim != 1
        or values.shape[-1] != query.numel()
        or key_scale.shape != query.shape
    ):
        raise ValueError("FLA AttnRes sources, query, and key scale must share the hidden size")
    if values.device != query.device or values.device != key_scale.device:
        raise ValueError("FLA AttnRes sources, query, and key scale must be on the same device")
    return _forward(values, query, key_scale, eps, checkpoint_level)[0]


@torch.library.custom_op("lobotomy::attention_residual_fla_sources_forward", mutates_args=())
def _sources_forward(
    values: list[torch.Tensor],
    query: torch.Tensor,
    key_scale: torch.Tensor,
    eps: float,
    checkpoint_level: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _forward_impl(tuple(values), query, key_scale, eps, checkpoint_level)


@_sources_forward.register_fake
def _sources_forward_fake(values, query, key_scale, eps, checkpoint_level):
    first = values[0]
    return (
        first.new_empty(first.shape),
        (
            first.new_empty(first.shape, dtype=torch.float32)
            if checkpoint_level == 0
            else first.new_empty(0)
        ),
        first.new_empty((len(values), *first.shape[:-1]), dtype=torch.float32),
        first.new_empty((len(values), *first.shape[:-1]), dtype=torch.float32),
        first.new_empty(first.shape[:-1], dtype=torch.float32),
    )


@torch.library.custom_op("lobotomy::attention_residual_fla_sources_backward", mutates_args=())
def _sources_backward(
    values: list[torch.Tensor],
    query: torch.Tensor,
    key_scale: torch.Tensor,
    pre_norm: torch.Tensor,
    rstd: torch.Tensor,
    logits: torch.Tensor,
    lse: torch.Tensor,
    grad_output: torch.Tensor,
    eps: float,
    checkpoint_level: int,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    return _backward_impl(
        tuple(values),
        query,
        key_scale,
        pre_norm,
        rstd,
        logits,
        lse,
        grad_output,
        eps,
        checkpoint_level,
        False,
    )


@_sources_backward.register_fake
def _sources_backward_fake(values, query, key_scale, *args):
    return (
        [torch.empty_like(value) for value in values],
        torch.empty_like(query),
        torch.empty_like(key_scale),
    )


def _sources_setup_context(ctx, inputs, output):
    values, query, key_scale, ctx.eps, ctx.checkpoint_level = inputs
    ctx.save_for_backward(query, key_scale, *output[1:], *values)
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)


def _sources_autograd_backward(ctx, grad_output, *grad_stats):
    query, key_scale, pre_norm, rstd, logits, lse, *values = ctx.saved_tensors
    return (
        *_sources_backward(
            values,
            query,
            key_scale,
            pre_norm,
            rstd,
            logits,
            lse,
            grad_output,
            ctx.eps,
            ctx.checkpoint_level,
        ),
        None,
        None,
    )


_sources_forward.register_autograd(_sources_autograd_backward, setup_context=_sources_setup_context)


def attention_residual_fla_sources(
    values: tuple[torch.Tensor, ...],
    query: torch.Tensor,
    key_scale: torch.Tensor,
    eps: float,
    checkpoint_level: int,
) -> torch.Tensor:
    """Aggregate CUDA sources without a stack; supports first-order gradients only."""
    _validate_sources(values, query, key_scale)
    return _sources_forward(list(values), query, key_scale, eps, checkpoint_level)[0]


def _validate_sources(values, query, key_scale):
    if (
        not values
        or values[0].ndim < 1
        or query.ndim != 1
        or values[0].shape[-1] != query.numel()
        or key_scale.shape != query.shape
        or values[0].shape[-1] == 0
        or any(value.shape != values[0].shape or value.dtype != values[0].dtype for value in values)
    ):
        raise ValueError("FLA AttnRes sources, query, and key scale must share the hidden size")
    if any(value.device != query.device for value in values) or key_scale.device != query.device:
        raise ValueError("FLA AttnRes sources, query, and key scale must be on the same device")


@torch.library.custom_op("lobotomy::attention_residual_fla_optimized_forward", mutates_args=())
def _optimized_forward(
    values: list[torch.Tensor],
    query: torch.Tensor,
    key_scale: torch.Tensor,
    cached_rms: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    eps: float,
    norm_eps: float | None,
    checkpoint_level: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import triton
    from fla.ops.attnres.fused import _build_ptr_table

    from lobotomy.modeling.kernels.cuda.attention_residual import attnres_fused_norm_fwd_kernel

    with resolve(values[0].device).device_guard(values[0].device):
        sources = _aligned_sources(values)
        first = sources[0]
        depth, width = len(sources), first.shape[-1]
        num_tokens = first.numel() // width
        output = torch.empty_like(first)
        pre_norm = (
            torch.empty_like(first, dtype=torch.float32)
            if checkpoint_level == 0
            else first.new_empty(0)
        )
        rstd = first.new_empty((depth, *first.shape[:-1]), dtype=torch.float32)
        logits = torch.empty_like(rstd)
        lse = first.new_empty(first.shape[:-1], dtype=torch.float32)
        pointers = _build_ptr_table(sources)
        attnres_fused_norm_fwd_kernel[(num_tokens,)](
            q=query.contiguous(),
            res=pointers,
            w=key_scale.contiguous(),
            ow=output_weight.contiguous(),
            ob=output_bias.contiguous(),
            o=output,
            o_pre=pre_norm,
            cached_rms=cached_rms,
            cached_depth=cached_rms.shape[0],
            rstd=rstd,
            logit=logits,
            lse=lse,
            N=num_tokens,
            L=depth,
            L2=len(pointers),
            D=width,
            eps=eps,
            norm_eps=norm_eps or 0.0,
            scale=1.0,
            BD=triton.next_power_of_2(width),
            HAS_ONORM=norm_eps is not None,
            HAS_WEIGHT=output_weight.numel() > 0,
            HAS_BIAS=output_bias.numel() > 0,
            SAVE_OPRE=checkpoint_level == 0,
            enable_fp_fusion=False,
        )
    return output, pre_norm, rstd, logits, lse


@_optimized_forward.register_fake
def _optimized_forward_fake(
    values,
    query,
    key_scale,
    cached_rms,
    output_weight,
    output_bias,
    eps,
    norm_eps,
    checkpoint_level,
):
    return _sources_forward_fake(values, query, key_scale, eps, checkpoint_level)


@torch.library.custom_op("lobotomy::attention_residual_fla_optimized_backward", mutates_args=())
def _optimized_backward(
    values: list[torch.Tensor],
    query: torch.Tensor,
    key_scale: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    pre_norm: torch.Tensor,
    rstd: torch.Tensor,
    logits: torch.Tensor,
    lse: torch.Tensor,
    grad_output: torch.Tensor,
    eps: float,
    norm_eps: float | None,
    checkpoint_level: int,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if norm_eps is None:
        return (
            *_backward_impl(
                tuple(values),
                query,
                key_scale,
                pre_norm,
                rstd,
                logits,
                lse,
                grad_output,
                eps,
                checkpoint_level,
                False,
            ),
            torch.empty_like(output_weight),
            torch.empty_like(output_bias),
        )

    import triton
    from fla.ops.attnres.fused import _build_ptr_table

    from lobotomy.modeling.kernels.cuda.attention_residual import (
        attnres_fused_norm_bwd_kernel,
        attnres_fused_norm_reduce_kernel,
    )

    with resolve(values[0].device).device_guard(values[0].device):
        sources = _aligned_sources(values)
        first = sources[0]
        width = first.shape[-1]
        num_tokens = first.numel() // width
        pointers = _build_ptr_table(sources)
        grad_sources = [torch.empty_like(value) for value in sources]
        grad_pointers = _build_ptr_table(grad_sources)
        grad_qw = torch.empty_like(first, dtype=torch.float32)
        grad_query, grad_scale = torch.empty_like(query), torch.empty_like(key_scale)
        grad_weight, grad_bias = torch.empty_like(output_weight), torch.empty_like(output_bias)
        grad_weight_partial = (
            torch.empty_like(grad_qw) if output_weight.numel() else first.new_empty(0)
        )
        grad_output = grad_output.contiguous()
        attnres_fused_norm_bwd_kernel[(num_tokens,)](
            q=query.contiguous(),
            res=pointers,
            w=key_scale.contiguous(),
            ow=output_weight.contiguous(),
            ob=output_bias.contiguous(),
            o_pre=pre_norm,
            rstd=rstd,
            logit=logits,
            lse=lse,
            do=grad_output,
            dres=grad_pointers,
            dqw=grad_qw,
            dow_partial=grad_weight_partial,
            N=num_tokens,
            L=len(sources),
            L2=len(pointers),
            D=width,
            eps=eps,
            norm_eps=norm_eps,
            scale=1.0,
            BD=triton.next_power_of_2(width),
            HAS_ONORM=True,
            HAS_WEIGHT=output_weight.numel() > 0,
            HAS_BIAS=output_bias.numel() > 0,
            SAVE_OPRE=checkpoint_level == 0,
            enable_fp_fusion=False,
        )
        attnres_fused_norm_reduce_kernel[lambda meta: (triton.cdiv(width, meta["BD"]),)](
            q=query.contiguous(),
            w=key_scale.contiguous(),
            dqw=grad_qw,
            dow_partial=grad_weight_partial,
            dq=grad_query,
            dw=grad_scale,
            dow=grad_weight,
            do=grad_output,
            dob=grad_bias,
            N=num_tokens,
            D=width,
            HAS_ONORM=True,
            HAS_WEIGHT=output_weight.numel() > 0,
            HAS_BIAS=output_bias.numel() > 0,
            enable_fp_fusion=False,
        )
    return grad_sources, grad_query, grad_scale, grad_weight, grad_bias


@_optimized_backward.register_fake
def _optimized_backward_fake(values, query, key_scale, output_weight, output_bias, *args):
    return (
        [torch.empty_like(value) for value in values],
        torch.empty_like(query),
        torch.empty_like(key_scale),
        torch.empty_like(output_weight),
        torch.empty_like(output_bias),
    )


def _optimized_setup_context(ctx, inputs, output):
    (
        values,
        query,
        key_scale,
        _cached_rms,
        weight,
        bias,
        ctx.eps,
        ctx.norm_eps,
        ctx.checkpoint_level,
    ) = inputs
    ctx.save_for_backward(query, key_scale, weight, bias, *output[1:], *values)
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)


def _optimized_autograd_backward(ctx, grad_output, *grad_stats):
    query, key_scale, weight, bias, pre_norm, rstd, logits, lse, *values = ctx.saved_tensors
    grad_values, grad_query, grad_scale, grad_weight, grad_bias = _optimized_backward(
        values,
        query,
        key_scale,
        weight,
        bias,
        pre_norm,
        rstd,
        logits,
        lse,
        grad_output,
        ctx.eps,
        ctx.norm_eps,
        ctx.checkpoint_level,
    )
    return grad_values, grad_query, grad_scale, None, grad_weight, grad_bias, None, None, None


_optimized_forward.register_autograd(
    _optimized_autograd_backward, setup_context=_optimized_setup_context
)


def attention_residual_fla_optimized(
    values: tuple[torch.Tensor, ...],
    query: torch.Tensor,
    key_scale: torch.Tensor,
    eps: float,
    checkpoint_level: int,
    *,
    cached_rms: torch.Tensor | None = None,
    output_weight: torch.Tensor | None = None,
    output_bias: torch.Tensor | None = None,
    norm_eps: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregate sources with optional RMSNorm and a valid prefix of source RMS statistics.

    Cached statistics must belong to the unchanged leading sources with the same
    epsilon. They are auxiliary values, not independent differentiable inputs:
    backward includes the full key-normalization derivative for every source.
    Only first-order gradients are supported.
    """
    _validate_sources(values, query, key_scale)
    first = values[0]
    if first.numel() == 0:
        raise ValueError("Optimized FLA AttnRes requires non-empty sources")
    if norm_eps is None and (output_weight is not None or output_bias is not None):
        raise ValueError("Output normalization parameters require norm_eps")
    for param in (output_weight, output_bias):
        if param is not None and (param.shape != query.shape or param.device != first.device):
            raise ValueError(
                "Output normalization parameters must match the sources' hidden size and device"
            )
    if cached_rms is None:
        cached_rms = first.new_empty((0, *first.shape[:-1]), dtype=torch.float32)
    if (
        cached_rms.ndim != first.ndim
        or cached_rms.shape[1:] != first.shape[:-1]
        or cached_rms.shape[0] > len(values)
        or cached_rms.dtype != torch.float32
        or cached_rms.device != first.device
        or not cached_rms.is_contiguous()
    ):
        raise ValueError("Cached RMS statistics must match a contiguous prefix of the sources")
    output, _, rstd, _, _ = _optimized_forward(
        list(values),
        query,
        key_scale,
        cached_rms,
        output_weight if output_weight is not None else first.new_empty(0),
        output_bias if output_bias is not None else first.new_empty(0),
        eps,
        norm_eps,
        checkpoint_level,
    )
    return output, rstd
