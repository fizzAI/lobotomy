# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Adapted from FLA's MIT-licensed fla/ops/attnres/fused.py at
# 6c8909f99aa8251d2a567c813dde34961222a2da.
# See LICENSE.attention_residual for the upstream license.

"""AttnRes kernels preserving the residual rounding boundary before output RMSNorm."""

import triton
import triton.language as tl
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp
from fla.utils import autotune_cache_kwargs


@fla_cache_autotune(
    configs=[
        triton.Config({"BL": BL}, num_warps=num_warps, num_stages=num_stages)
        for BL in [1, 2, 4, 8]
        for num_warps in [4, 8, 16]
        for num_stages in [2, 3]
    ],
    key=["L2", "D", "HAS_ONORM", "SAVE_OPRE", "HAS_WEIGHT", "HAS_BIAS"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["L", "cached_depth"])
def attnres_fused_norm_fwd_kernel(
    q,
    res,
    w,
    ow,
    ob,
    o,
    o_pre,
    cached_rms,
    cached_depth,
    rstd,
    logit,
    lse,
    N,
    L,
    L2: tl.constexpr,
    D: tl.constexpr,
    eps: tl.constexpr,
    norm_eps: tl.constexpr,
    scale: tl.constexpr,
    BL: tl.constexpr,
    BD: tl.constexpr,
    HAS_ONORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SAVE_OPRE: tl.constexpr,
):
    """Mix sources, reusing complete cached tiles, and optionally normalize the result."""
    i_n = tl.program_id(0).to(tl.int64)

    o_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BD), BD), BD)
    m_d = o_d < D
    b_qw = tl.load(q + o_d, mask=m_d, other=0.0).to(tl.float32) * tl.load(
        w + o_d, mask=m_d, other=0.0
    ).to(tl.float32)

    b_m = tl.full([], float("-inf"), dtype=tl.float32)
    b_acc = tl.zeros([], dtype=tl.float32)
    b_o = tl.zeros([BD], dtype=tl.float32)
    for i_l in range(tl.cdiv(L, BL)):
        o_l = (i_l * BL).to(tl.int64) + tl.arange(0, BL)
        m_l = o_l < L
        p_v = res[0] + o_l * 0
        for i in tl.static_range(1, L2):
            p_v = tl.where(o_l == i, res[i], p_v)
        p_v = tl.multiple_of(p_v, 16)

        b_v = tl.load(
            tl.multiple_of(p_v[:, None] + (i_n * D + o_d[None, :]), (1, 16)),
            mask=m_l[:, None] & m_d[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        if (i_l + 1) * BL <= cached_depth:
            b_rstd = tl.load(cached_rms + o_l * N + i_n, mask=m_l, other=0.0)
        else:
            b_rstd = tl.rsqrt(tl.sum(b_v * b_v, axis=1) / D + eps)
        b_logit = tl.sum(b_v * b_qw[None, :], axis=1) * b_rstd
        b_s = tl.where(m_l, b_logit * scale, float("-inf"))

        b_m, b_mp = tl.maximum(b_m, tl.max(b_s, axis=0)), b_m
        b_r = exp(b_mp - b_m)
        b_p = exp(b_s - b_m)
        b_acc = b_acc * b_r + tl.sum(b_p, axis=0)
        b_o = b_o * b_r + tl.sum(b_p[:, None] * b_v, axis=0)

        p_rstd = rstd + i_n + o_l * N
        p_logit = logit + i_n + o_l * N
        tl.store(p_rstd, b_rstd.to(rstd.dtype.element_ty), mask=m_l)
        tl.store(p_logit, b_logit.to(logit.dtype.element_ty), mask=m_l)

    tl.store(lse + i_n, b_m + tl.log(b_acc))

    b_o = b_o / b_acc
    if SAVE_OPRE:
        p_o_pre = o_pre + i_n * D + o_d
        tl.store(p_o_pre, b_o.to(p_o_pre.dtype.element_ty), mask=m_d)
    if HAS_ONORM:
        b_o = b_o.to(o.dtype.element_ty).to(tl.float32)
        b_o_rstd = tl.rsqrt(tl.sum(tl.where(m_d, b_o * b_o, 0.0), axis=0) / D + norm_eps)
        b_o = b_o * b_o_rstd
        if HAS_WEIGHT:
            b_ow = tl.load(ow + o_d, mask=m_d, other=0.0).to(tl.float32)
            b_o = b_o * b_ow
        if HAS_BIAS:
            b_o += tl.load(ob + o_d, mask=m_d, other=0.0).to(tl.float32)
    p_o = o + i_n * D + o_d
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_d)


@fla_cache_autotune(
    configs=[
        triton.Config({"BL": BL}, num_warps=num_warps, num_stages=num_stages)
        for BL in [1, 2, 4, 8]
        for num_warps in [4, 8, 16]
        for num_stages in [2, 3]
    ],
    key=["L2", "D", "HAS_ONORM", "SAVE_OPRE", "HAS_WEIGHT", "HAS_BIAS"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["L"])
def attnres_fused_norm_bwd_kernel(
    q,
    res,
    w,
    ow,
    ob,
    o_pre,
    rstd,
    logit,
    lse,
    do,
    dres,
    dqw,
    dow_partial,
    N,
    L,
    L2: tl.constexpr,
    D: tl.constexpr,
    eps: tl.constexpr,
    norm_eps: tl.constexpr,
    scale: tl.constexpr,
    BL: tl.constexpr,
    BD: tl.constexpr,
    HAS_ONORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SAVE_OPRE: tl.constexpr,
):
    """Differentiate output RMSNorm and aggregation, including the residual dtype casts."""
    i_n = tl.program_id(0).to(tl.int64)

    o_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BD), BD), BD)
    m_d = o_d < D
    b_qw = tl.load(q + o_d, mask=m_d, other=0.0).to(tl.float32) * tl.load(
        w + o_d, mask=m_d, other=0.0
    ).to(tl.float32)
    b_lse = tl.load(lse + i_n).to(tl.float32)
    p_do = do + i_n * D + o_d
    b_do = tl.load(p_do, mask=m_d, other=0.0).to(tl.float32)
    if SAVE_OPRE:
        p_o_pre = o_pre + i_n * D + o_d
        b_o_pre = tl.load(p_o_pre, mask=m_d, other=0.0).to(tl.float32)
    else:
        b_o_pre = tl.zeros([BD], dtype=tl.float32)
        for i_l in range(tl.cdiv(L, BL)):
            o_l = (i_l * BL).to(tl.int64) + tl.arange(0, BL)
            m_l = o_l < L
            p_v = res[0] + o_l * 0
            for i in tl.static_range(1, L2):
                p_v = tl.where(o_l == i, res[i], p_v)
            p_v = tl.multiple_of(p_v, 16)
            b_v = tl.load(
                tl.multiple_of(p_v[:, None] + (i_n * D + o_d[None, :]), (1, 16)),
                mask=m_l[:, None] & m_d[None, :],
                other=0.0,
            ).to(tl.float32)
            p_logit = logit + i_n + o_l * N
            b_logit = tl.load(p_logit, mask=m_l, other=0.0).to(tl.float32)
            b_p = tl.where(m_l, exp(b_logit * scale - b_lse), 0.0)
            b_o_pre += tl.sum(b_p[:, None] * b_v, axis=0)

    if HAS_ONORM:
        b_norm_input = b_o_pre.to(res[0].dtype.element_ty).to(tl.float32)
        b_o_rstd = tl.rsqrt(
            tl.sum(tl.where(m_d, b_norm_input * b_norm_input, 0.0), axis=0) / D + norm_eps
        )
        b_ow = tl.full([BD], 1.0, tl.float32)
        if HAS_WEIGHT:
            b_ow = tl.load(ow + o_d, mask=m_d, other=0.0).to(tl.float32)
        b_xhat = b_norm_input * b_o_rstd
        b_c1 = tl.sum(tl.where(m_d, b_xhat * b_ow * b_do, 0.0), axis=0) / D
        if HAS_WEIGHT:
            p_dow = dow_partial + i_n * D + o_d
            tl.store(p_dow, b_xhat * b_do, mask=m_d)
        b_do = ((b_ow * b_do - b_xhat * b_c1) * b_o_rstd).to(res[0].dtype.element_ty).to(tl.float32)
    b_delta = tl.sum(tl.where(m_d, b_do * b_o_pre, 0.0), axis=0)

    b_dqw = tl.zeros([BD], dtype=tl.float32)
    for i_l in range(tl.cdiv(L, BL)):
        o_l = (i_l * BL).to(tl.int64) + tl.arange(0, BL)
        m_l = o_l < L
        m_v = m_l[:, None] & m_d[None, :]
        p_v = res[0] + o_l * 0
        p_dv = dres[0] + o_l * 0
        for i in tl.static_range(1, L2):
            p_v = tl.where(o_l == i, res[i], p_v)
            p_dv = tl.where(o_l == i, dres[i], p_dv)
        p_v = tl.multiple_of(p_v, 16)
        p_dv = tl.multiple_of(p_dv, 16)
        b_v = tl.load(
            tl.multiple_of(p_v[:, None] + (i_n * D + o_d[None, :]), (1, 16)),
            mask=m_v,
            other=0.0,
        ).to(tl.float32)

        p_rstd = rstd + i_n + o_l * N
        p_logit = logit + i_n + o_l * N
        b_rstd = tl.load(p_rstd, mask=m_l, other=0.0).to(tl.float32)
        b_logit = tl.load(p_logit, mask=m_l, other=0.0).to(tl.float32)
        b_p = tl.where(m_l, exp(b_logit * scale - b_lse), 0.0)

        b_dp = tl.sum(b_v * b_do[None, :], axis=1)
        b_ds = b_p * (b_dp - b_delta) * scale
        b_k = b_v * b_rstd[:, None]
        b_dv = b_p[:, None] * b_do[None, :] + (b_ds * b_rstd)[:, None] * (
            b_qw[None, :] - b_k * (b_logit / D)[:, None]
        )
        tl.store(
            tl.multiple_of(p_dv[:, None] + (i_n * D + o_d[None, :]), (1, 16)),
            b_dv.to(dres[0].dtype.element_ty),
            mask=m_v,
        )
        b_dqw += tl.sum(b_ds[:, None] * b_k, axis=0)

    p_dqw = dqw + i_n * D + o_d
    tl.store(p_dqw, b_dqw, mask=m_d)


@fla_cache_autotune(
    configs=[
        triton.Config({"BN": BN, "BD": BD}, num_warps=num_warps, num_stages=num_stages)
        for BN, BD, num_warps in [
            (1024, 16, 4),
            (2048, 32, 4),
            (2048, 32, 8),
            (4096, 32, 8),
            (4096, 64, 8),
        ]
        for num_stages in [3, 4]
    ],
    key=["N", "D", "HAS_ONORM", "HAS_WEIGHT", "HAS_BIAS"],
    **autotune_cache_kwargs,
)
@triton.jit
def attnres_fused_norm_reduce_kernel(
    q,
    w,
    dqw,
    dow_partial,
    dq,
    dw,
    dow,
    do,
    dob,
    N,
    D: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    HAS_ONORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Reduce query, key-scale, and optional output affine gradients over tokens."""
    i_d = tl.program_id(0).to(tl.int64)

    o_d = i_d * BD + tl.arange(0, BD)
    m_d = o_d < D

    b_dqw = tl.zeros([BD], dtype=tl.float32)
    b_dow = tl.zeros([BD], dtype=tl.float32)
    b_dob = tl.zeros([BD], dtype=tl.float32)
    for i_n in range(0, N, BN):
        o_n = i_n + tl.arange(0, BN).to(tl.int64)
        m_nd = (o_n[:, None] < N) & m_d[None, :]
        p_dqw = dqw + o_n[:, None] * D + o_d[None, :]
        b_dqw += tl.sum(tl.load(p_dqw, mask=m_nd, other=0.0).to(tl.float32), axis=0)
        if HAS_WEIGHT:
            p_dow = dow_partial + o_n[:, None] * D + o_d[None, :]
            b_dow += tl.sum(tl.load(p_dow, mask=m_nd, other=0.0).to(tl.float32), axis=0)
        if HAS_BIAS:
            b_dob += tl.sum(
                tl.load(do + o_n[:, None] * D + o_d[None, :], mask=m_nd, other=0.0).to(tl.float32),
                axis=0,
            )

    b_q = tl.load(q + o_d, mask=m_d, other=0.0).to(tl.float32)
    b_w = tl.load(w + o_d, mask=m_d, other=0.0).to(tl.float32)
    tl.store(dq + o_d, b_dqw * b_w, mask=m_d)
    tl.store(dw + o_d, b_dqw * b_q, mask=m_d)
    if HAS_WEIGHT:
        tl.store(dow + o_d, b_dow, mask=m_d)
    if HAS_BIAS:
        tl.store(dob + o_d, b_dob, mask=m_d)
