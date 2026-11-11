from typing import Any

import torch

from lobotomy.modeling.nn.attention import VirtualHeadAttention
from lobotomy.modeling.nn.transformer.model import Transformer


def fold_virtual_attention(
    model: Transformer,
    state: dict[str, Any],
    *,
    fold_premix: bool = True,
    fold_postmix: bool = True,
) -> dict[str, Any]:
    """Fold VHA into GQA projections without changing the native model or state."""
    folded = dict(state)
    for name, att in model.named_modules():
        if not isinstance(att, VirtualHeadAttention):
            continue
        if att.dynamic_conv_q is not None:
            raise NotImplementedError("VHA export does not support dynamic convolution")
        if fold_premix and att.clip_qkv is not None:
            raise NotImplementedError("VHA query folding cannot cross clipping or convolution")
        if fold_postmix and att.gate is not None:
            raise NotImplementedError("VHA postmix folding cannot cross attention gating")
        prefix = f"{name}."
        q = folded[prefix + "w_q.weight"]
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        if fold_premix:
            q_work = q.to(dtype).reshape(att.n_physical_heads, att.head_dim, att.d_model)
            premix = folded.pop(prefix + "premix").to(dtype)
            folded[prefix + "w_q.weight"] = (
                torch.einsum("idm,gde->giem", q_work, premix)
                .reshape(att.n_heads * att.head_dim, att.d_model)
                .to(q.dtype)
            )
            bias_key = prefix + "w_q.bias"
            if bias_key in folded:
                bias = folded[bias_key]
                folded[bias_key] = (
                    torch.einsum(
                        "id,gde->gie",
                        bias.to(dtype).reshape(att.n_physical_heads, att.head_dim),
                        premix,
                    )
                    .reshape(-1)
                    .to(bias.dtype)
                )
        if fold_postmix:
            a = folded.pop(prefix + "postmix_a").to(dtype)
            b = folded.pop(prefix + "postmix_b").to(dtype)
            out = folded[prefix + "w_out.weight"]
            out_work = out.to(dtype).reshape(att.d_model, att.n_heads, att.head_dim)
            correction = torch.einsum("ohd,hr,jr->ojd", out_work, b, a)
            folded[prefix + "w_out.weight"] = (out_work + correction).reshape_as(out).to(out.dtype)
    return folded
