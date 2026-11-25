import logging
from typing import Any

from transformers import Olmo2Config, PretrainedConfig

from lobotomy.modeling.doc_utils import beta_feature
from lobotomy.modeling.nn.attention import Attention, VirtualHeadAttention
from lobotomy.modeling.nn.attention.recurrent import GatedDeltaNet
from lobotomy.modeling.nn.feed_forward import (
    ActivationFunction,
    BottleneckGatedFeedForward,
    FeedForward,
    UngatedFeedForward,
)
from lobotomy.modeling.nn.layer_norm import RMSNorm
from lobotomy.modeling.nn.moe.mlp import DroplessMoEMLP, MoEMLP
from lobotomy.modeling.nn.rope import (
    PIRoPEScalingConfig,
    RoPEScalingConfig,
    YaRNRoPEScalingConfig,
)
from lobotomy.modeling.nn.transformer.block import (
    AttentionResidualTransformerBlock,
    MoEReorderedNormTransformerBlock,
    ReorderedNormTransformerBlock,
    TransformerBlock,
)
from lobotomy.modeling.nn.transformer.model import (
    MoETransformer,
    NormalizedTransformer,
    Transformer,
)

log = logging.getLogger(__name__)

#: MLP activations that the portable Rambley v2 modeling file reproduces.
_PORTABLE_MLP_ACTIVATIONS = {
    ActivationFunction.silu: "silu",
    ActivationFunction.relu2: "relu2",
}


def _get_portable_rope_scaling(scaling: RoPEScalingConfig | None) -> dict | None:
    if scaling is None:
        return None
    if not isinstance(scaling, (PIRoPEScalingConfig, YaRNRoPEScalingConfig)):
        raise NotImplementedError("Standalone HF export supports only PI or YaRN scaling")
    parameters = scaling.to_hf_config()
    if isinstance(scaling, PIRoPEScalingConfig):
        parameters["attention_factor"] = scaling.attention_rescale_factor
    return parameters


def _get_rambley_v2_hf_config(
    model: Transformer, *, vha_export: str = "unfolded"
) -> PretrainedConfig:
    """Build a portable dense config, rejecting features its inference code cannot reproduce."""
    from .config_rambley_v2 import RambleyV2Config

    if model.engrams or model.embedding_norm is not None:
        raise NotImplementedError("HF rambley_v2 export does not support Engram or embedding norm")
    gr = model.final_stream_read
    hc = model.hyper_connection
    hc_preset = None
    if model.hyper_connection is not None:
        from lobotomy.modeling.nn.hyper_connection import HyperConnectionConfig

        for preset in ("gated_residual", "identity_hc"):
            expected = HyperConnectionConfig.preset(preset)
            expected.streams = hc.streams
            expected.eps = hc.eps
            expected.combine_gate_projections = hc.combine_gate_projections
            expected.kernel_backend = hc.kernel_backend
            if preset == "gated_residual":
                expected.read.rank = hc.read.rank
            if hc.as_dict() == expected.as_dict():
                hc_preset = preset
                break
        else:
            raise NotImplementedError(
                "HF export supports only the gated_residual and identity_hc hyperconnection presets"
            )
    if (
        gr is None and not isinstance(model.lm_head.norm, RMSNorm)
    ) or model.lm_head.w_out.bias is not None:
        raise NotImplementedError("HF rambley_v2 export requires an unbiased RMSNorm LM head")

    def validate_norm(norm):
        if (
            type(norm) is not RMSNorm
            or norm.bias is not None
            or norm.weight is None
            or not norm.full_precision
        ):
            raise NotImplementedError("HF rambley_v2 export requires affine full precision RMSNorm")

    if gr is None:
        validate_norm(model.lm_head.norm)

    def block_config(block):
        if type(block) not in (
            TransformerBlock,
            AttentionResidualTransformerBlock,
        ):
            raise NotImplementedError(
                f"Unsupported block for HF rambley_v2 export: {type(block).__name__}"
            )
        if isinstance(block, AttentionResidualTransformerBlock) and block.reordered_norm:
            raise NotImplementedError("HF rambley_v2 export requires default pre-norm blocks")
        att = block.attention
        ff = block.feed_forward
        if type(att) not in (Attention, VirtualHeadAttention) or type(ff) not in (
            FeedForward,
            BottleneckGatedFeedForward,
            UngatedFeedForward,
        ):
            raise NotImplementedError(
                "HF rambley_v2 export requires standard attention and a dense MLP"
            )
        if att.dynamic_conv_q is not None:
            raise NotImplementedError("HF export does not support dynamic convolution")
        if isinstance(att, VirtualHeadAttention):
            if vha_export in ("folded", "fold-premix") and att.clip_qkv is not None:
                raise NotImplementedError(
                    "VHA query folding does not support QKV clipping; use fold-postmix or unfolded export"
                )
            if vha_export in ("folded", "fold-postmix") and att.gate is not None:
                raise NotImplementedError(
                    "VHA postmix folding does not support attention gating; use fold-premix or unfolded export"
                )
        eps = (
            (att.q_norm.eps if att.q_norm is not None else gr.config.eps)
            if gr is not None
            else block.attention_norm.eps
        )
        if gr is None:
            validate_norm(block.attention_norm)
            validate_norm(block.feed_forward_norm)
            if block.attention_norm.eps != block.feed_forward_norm.eps:
                raise NotImplementedError(
                    "HF rambley_v2 export requires matching branch norm epsilons"
                )
        if att.q_norm is not None:
            assert att.k_norm is not None
            validate_norm(att.q_norm)
            validate_norm(att.k_norm)
            if att.q_norm.eps != eps or att.k_norm.eps != eps:
                raise NotImplementedError(
                    "HF rambley_v2 export requires matching Q/K norm epsilons"
                )
        ff_projections = [ff.w1, ff.w2]
        if isinstance(ff, FeedForward):
            ff_projections.append(ff.w3)
        if type(ff) is BottleneckGatedFeedForward:
            ff_projections += [ff.wb1, ff.wb2]
        if any(
            proj.bias is not None
            for proj in (att.w_q, att.w_k, att.w_v, att.w_out, *ff_projections)
        ):
            raise NotImplementedError("HF rambley_v2 export requires unbiased projections")
        activation = _PORTABLE_MLP_ACTIVATIONS.get(ff.activation)
        if activation is None:
            raise NotImplementedError(
                f"HF rambley_v2 export does not support the '{ff.activation}' MLP activation"
            )
        rope = att.rope
        if rope is not None and (rope.rotary_dim != rope.dim or not rope.full_precision):
            raise NotImplementedError(
                "HF rambley_v2 export requires full precision, full-head rotary embeddings"
            )
        scaling = rope.scaling if rope is not None else None
        scaling_config = _get_portable_rope_scaling(scaling)
        is_attnres = isinstance(block, AttentionResidualTransformerBlock)
        result = {
            "n_heads": att.n_heads,
            "n_kv_heads": att.n_kv_heads,
            "head_dim": att.head_dim,
            "qk_norm": att.q_norm is not None,
            "use_head_qk_norm": att.use_head_qk_norm,
            "eps": eps,
            "hidden_size": ff.hidden_size,
            "gated": ff.gated,
            "activation": activation,
            "swiglu_limit": ff.swiglu_limit,
            "bottleneck_rank": (
                ff.bottleneck_rank if type(ff) is BottleneckGatedFeedForward else None
            ),
            "use_attention_sink": att.sink_bias is not None,
            "clip_qkv": att.clip_qkv,
            "gate": str(att.gate.granularity) if att.gate is not None else None,
            "gate_full_precision": att.gate.full_precision if att.gate is not None else False,
            "rope_theta": rope.theta if rope is not None else None,
            "rope_scaling": scaling_config,
            "hope_length": (
                rope.hope.training_sequence_length
                if rope is not None and rope.hope is not None
                else None
            ),
            "window": att.backend.window_size[0],
            "softmax_scale": att.backend.scale,
            "starts_block": (
                [
                    block.attention_starts_residual_block,
                    block.feed_forward_starts_residual_block,
                ]
                if is_attnres
                else [False, False]
            ),
            "alphas": [
                block.attention_residual_stream.alpha,
                block.feed_forward_residual_stream.alpha,
            ],
        }
        if isinstance(att, VirtualHeadAttention) and vha_export in ("unfolded", "fold-postmix"):
            result["virtual_expansion"] = att.virtual_expansion
        if isinstance(att, VirtualHeadAttention) and vha_export in ("unfolded", "fold-premix"):
            result["postmix_rank"] = att.postmix_rank
        return result

    mtp_configs = []
    for module in model.mtp_modules.values():
        validate_norm(module.hidden_norm)
        validate_norm(module.embedding_norm)
        if module.hidden_norm.eps != module.embedding_norm.eps:
            raise NotImplementedError("HF rambley_v2 export requires matching MTP norm epsilons")
        mtp_configs.append(
            {"norm_eps": module.hidden_norm.eps, "block": block_config(module.block)}
        )
    blocks = [block_config(block) for block in model.blocks.values()]
    first_block = blocks[0]
    return RambleyV2Config(
        vocab_size=model.vocab_size,
        hidden_size=model.d_model,
        num_hidden_layers=model.n_layers,
        num_attention_heads=first_block["n_heads"],
        num_key_value_heads=first_block["n_kv_heads"],
        head_dim=first_block["head_dim"],
        intermediate_size=first_block["hidden_size"],
        rope_theta=first_block["rope_theta"],
        rope_scaling=first_block["rope_scaling"],
        hope_training_sequence_length=first_block["hope_length"],
        block_configs=blocks,
        mtp_configs=mtp_configs,
        embed_scale=model.embed_scale,
        attention_residual_eps=(
            model.final_attention_residual.eps
            if model.final_attention_residual is not None
            else None
        ),
        gated_residual=(
            {
                "num_streams": hc.streams,
                "rank": gr.read_gate.down.out_features if gr is not None else None,
                "eps": hc.eps,
                "preset": hc_preset,
            }
            if hc is not None
            else None
        ),
        residual_dtype=str(model.residual_dtype).removeprefix("torch.")
        if hc is not None and model.residual_dtype is not None
        else None,
        rms_norm_eps=gr.config.eps if gr is not None else model.lm_head.norm.eps,
        tie_word_embeddings=model.tie_word_embeddings,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
    )


try:
    from transformers import FlexOlmoConfig  # type: ignore
except ImportError:
    FlexOlmoConfig = None

try:
    from transformers import Olmo3Config  # type: ignore
except ImportError:
    Olmo3Config = None


def _get_flex_olmo_config(model: MoETransformer) -> PretrainedConfig:
    blocks = list(model.blocks.values())
    for block in blocks:
        if not isinstance(block, MoEReorderedNormTransformerBlock):
            raise NotImplementedError(
                f"Block is not a {MoEReorderedNormTransformerBlock.__name__}, unable to build HF config for {model.__class__.__name__}"
            )

        if not isinstance(block.experts.mlp, (DroplessMoEMLP, MoEMLP)):
            raise NotImplementedError(
                f"MoE mlp is not a {DroplessMoEMLP.__name__} or {MoEMLP.__name__}, unable to build HF config for {model.__class__.__name__}"
            )

        if not isinstance(block.attention, Attention):
            raise NotImplementedError(
                f"Attention is not a {Attention.__name__}, unable to build HF config for {model.__class__.__name__}"
            )
        if block.attention.rope is None:
            raise NotImplementedError(
                f"Attention does not use rope, unable to build HF config for {model.__class__.__name__}"
            )

    block = blocks[0]
    assert isinstance(block, MoEReorderedNormTransformerBlock)
    assert isinstance(block.attention, Attention)
    assert block.attention.rope is not None

    if FlexOlmoConfig is None:
        raise RuntimeError("The installed transformers version does not support FlexOlmo")

    return FlexOlmoConfig(
        vocab_size=model.vocab_size,
        hidden_size=model.d_model,
        intermediate_size=block.feed_forward_moe.experts.mlp.hidden_size,
        num_hidden_layers=model.n_layers,
        num_attention_heads=block.attention.n_heads,
        num_key_value_heads=block.attention.n_kv_heads,
        hidden_act="silu",
        max_position_embeddings=-1,
        attention_bias=block.attention.w_out.bias is not None,
        rope_theta=block.attention.rope.theta,
        pad_token_id=None,  # type: ignore
        bos_token_id=None,
        eos_token_id=None,  # type: ignore
        rms_norm_eps=block.feed_forward_norm.eps,
        num_experts_per_tok=block.feed_forward_moe.router.top_k,
        num_experts=block.feed_forward_moe.router.num_experts,
        tie_word_embeddings=model.tie_word_embeddings,
    )


@beta_feature
def get_hf_config(model: Transformer, *, vha_export: str = "unfolded") -> PretrainedConfig:
    if vha_export not in ("folded", "unfolded", "fold-premix", "fold-postmix"):
        raise ValueError("vha_export must be unfolded, folded, fold-premix, or fold-postmix")
    if isinstance(model, NormalizedTransformer):
        raise NotImplementedError(
            f"Building HF config not implemented for {model.__class__.__name__}"
        )

    if isinstance(model, MoETransformer):
        if any(isinstance(module, VirtualHeadAttention) for module in model.modules()):
            raise NotImplementedError("VHA export is not supported for MoE models")
        return _get_flex_olmo_config(model)

    blocks = list(model.blocks.values())
    first_block = blocks[0]
    if (
        type(first_block) is TransformerBlock
        or model.final_attention_residual is not None
        or model.hyper_connection is not None
        or model.mtp_modules
        or any(
            isinstance(block.attention, Attention)
            and (block.attention.gate is not None or block.attention.sink_bias is not None)
            for block in blocks
        )
    ):
        return _get_rambley_v2_hf_config(model, vha_export=vha_export)
    if any(isinstance(module, VirtualHeadAttention) for module in model.modules()):
        raise NotImplementedError("VHA export requires Rambley v2 pre-norm blocks")
    if not isinstance(first_block, ReorderedNormTransformerBlock):
        raise NotImplementedError(
            f"Block is not a {ReorderedNormTransformerBlock.__name__}, unable to build HF config for {model.__class__.__name__}"
        )

    if not isinstance(first_block.attention, Attention):
        raise NotImplementedError(
            f"Attention is not a {Attention.__name__}, unable to build HF config for {model.__class__.__name__}"
        )
    if first_block.attention.backend is None:
        raise ValueError("Attention backend is not set.")

    has_rope = first_block.attention.rope is not None
    if any(getattr(block.attention.rope, "hope", None) is not None for block in blocks):
        raise NotImplementedError("HF HoPE export requires default pre-norm Rambley v2 blocks")
    if has_rope:
        assert first_block.attention.rope is not None
        rope_scaling = _get_and_validate_rope_scaling_config(blocks)
        rope_theta = first_block.attention.rope.theta
    else:
        rope_scaling = None
        rope_theta = None

    # Extract common configuration parameters
    common_config_args = {
        "vocab_size": model.vocab_size,
        "hidden_size": model.d_model,
        "intermediate_size": first_block.feed_forward.hidden_size,
        "num_hidden_layers": model.n_layers,
        "head_dim": first_block.attention.head_dim,
        "num_attention_heads": first_block.attention.n_heads,
        "num_key_value_heads": first_block.attention.n_kv_heads,
        "hidden_act": "silu",
        "max_position_embeddings": -1,
        "attention_bias": first_block.attention.w_out.bias is not None,
        "rope_theta": rope_theta,
        "rope_scaling": rope_scaling,
        "pad_token_id": None,
        "bos_token_id": None,
        "eos_token_id": None,
        "rms_norm_eps": first_block.feed_forward_norm.eps,
        "tie_word_embeddings": model.tie_word_embeddings,
    }

    # The OLMo 3 model family is identical to the OLMo 2 model family, except:
    # - Sliding window attention is used for 3 out of 4 layers.
    # - RoPE scaling is not applied to sliding window attention layers.
    # Therefore, if any layer uses sliding window attention, we assume the model is OLMo 3.
    # Identify layers that use sliding window attention.
    sliding_window_blocks = [
        block for block in blocks if block.attention.backend.window_size != (-1, -1)
    ]

    if sliding_window_blocks:
        if Olmo3Config is None:
            raise RuntimeError("The installed transformers version does not support Olmo3")

        found_window_sizes = {
            block.attention.backend.window_size[0] for block in sliding_window_blocks
        }

        if len(found_window_sizes) > 1:
            raise ValueError(
                "All sliding window attention layers must have the same window size for "
                f"OLMo3Config. Found different window sizes: {found_window_sizes}."
            )

        # This sliding window sizes value is configured to be fed to flash_attention -
        # it is one smaller than the actual window size because FA implicitly includes the
        # current position in the window. HF expects a value one larger than this and will
        # manually adjust the window size down by 1 for FA.
        # See https://github.com/huggingface/transformers/pull/40163
        common_window_size_value = found_window_sizes.pop()

        olmo3_specific_args = {
            "sliding_window": common_window_size_value + 1,
            "layer_types": [
                (
                    "sliding_attention"
                    if block.attention.backend.window_size != (-1, -1)
                    else "full_attention"
                )
                for block in blocks
            ],
        }
        return Olmo3Config(**common_config_args, **olmo3_specific_args)
    return Olmo2Config(**common_config_args)


def _get_and_validate_rope_scaling_config(blocks) -> dict | None:
    """
    Validate RoPE scaling configuration across transformer blocks.

    :param blocks: The list of transformer blocks to validate.
    :returns: The validated RoPE scaling config dict for HF, or None if no scaling.
    :raises NotImplementedError: If RoPE scaling is applied to sliding window layers or if
                               full attention layers have different RoPE scaling configs.
    """
    # Separate full attention layers from sliding window layers
    full_attention_layers = [
        (idx, block)
        for idx, block in enumerate(blocks)
        if block.attention.backend.window_size == (-1, -1)
    ]
    sliding_window_layers = [
        (idx, block)
        for idx, block in enumerate(blocks)
        if block.attention.backend.window_size != (-1, -1)
    ]

    # Check for RoPE scaling on sliding window layers (not allowed)
    sliding_with_scaling = [
        (idx, block)
        for idx, block in sliding_window_layers
        if block.attention.rope is not None and block.attention.rope.scaling is not None
    ]
    if sliding_with_scaling:
        sliding_indices = [idx for idx, _ in sliding_with_scaling]
        raise NotImplementedError(
            f"RoPE scaling is configured on sliding window attention layers {sliding_indices}, "
            f"but HuggingFace only supports RoPE scaling on full attention layers. "
            f"Please remove RoPE scaling from sliding window layers or convert them to full attention."
        )

    # Collect RoPE scaling configs from full attention layers only
    full_layers_with_scaling = [
        (idx, block)
        for idx, block in full_attention_layers
        if block.attention.rope is not None and block.attention.rope.scaling is not None
    ]
    if not full_layers_with_scaling:
        return None

    rope_scaling_configs: list[RoPEScalingConfig] = [
        block.attention.rope.scaling for _, block in full_layers_with_scaling
    ]

    # Validate that all full attention layers with RoPE scaling use the same configuration
    first_config = rope_scaling_configs[0]
    first_config_dict = first_config.to_hf_config()

    for i, rope_config in enumerate(rope_scaling_configs[1:], 1):
        config_dict = rope_config.to_hf_config()
        if config_dict != first_config_dict:
            scaling_indices = [idx for idx, _ in full_layers_with_scaling]
            raise NotImplementedError(
                f"Full attention layers have different RoPE scaling configurations but HuggingFace "
                "only supports a single RoPE scaling configuration per model. "
                f"Full attention layers with scaling: {scaling_indices}. "
                f"First config: {first_config_dict}, Different config at layer {i}: {config_dict}"
            )

    return first_config_dict


# ---------------------------------------------------------------------------
# Hybrid model helpers
# ---------------------------------------------------------------------------


@beta_feature
def is_olmo_hybrid_model(model: Transformer) -> bool:
    """Return ``True`` if the model has both :class:`GatedDeltaNet` and :class:`Attention` layers."""
    has_gdn = False
    has_attn = False
    for block in model.blocks.values():
        if isinstance(block.attention, GatedDeltaNet):
            has_gdn = True
        elif isinstance(block.attention, Attention):
            has_attn = True
        if has_gdn and has_attn:
            return True
    return False


@beta_feature
def get_hybrid_layer_types(model: Transformer) -> list[str]:
    """
    Return a per-layer type list for a hybrid model.

    Each entry is ``"linear_attention"`` (GDN) or ``"full_attention"`` (standard attention),
    matching the HF ``olmo_hybrid`` config format.
    """
    layer_types: list[str] = []
    for idx, block in model.blocks.items():
        if isinstance(block.attention, GatedDeltaNet):
            layer_types.append("linear_attention")
        elif isinstance(block.attention, Attention):
            layer_types.append("full_attention")
        else:
            raise ValueError(f"Unknown sequence mixer type at layer {idx}: {type(block.attention)}")
    return layer_types


def _get_hybrid_rope_scaling(model: Transformer, layer_types: list[str]) -> dict | None:
    """
    Extract the RoPE scaling config from attention blocks.  GDN layers are skipped
    because they don't use RoPE.
    """
    attn_blocks = [
        (int(idx), block)
        for idx, block in model.blocks.items()
        if layer_types[int(idx)] == "full_attention"
    ]

    layers_with_scaling = [
        (idx, block)
        for idx, block in attn_blocks
        if block.attention.rope is not None and block.attention.rope.scaling is not None
    ]
    if not layers_with_scaling:
        return None

    first_config = layers_with_scaling[0][1].attention.rope.scaling.to_hf_config()
    for idx, block in layers_with_scaling[1:]:
        cfg = block.attention.rope.scaling.to_hf_config()
        if cfg != first_config:
            raise NotImplementedError(
                f"Inconsistent RoPE scaling configs. First: {first_config}, Layer {idx}: {cfg}"
            )
    return first_config


@beta_feature
def get_hybrid_hf_config(
    model: Transformer,
    layer_types: list[str],
    max_seq_len: int = 65536,
) -> dict[str, Any]:
    """
    Build the ``config.json`` dict for a HF ``olmo_hybrid`` model.

    Returns a plain dict (not :class:`PretrainedConfig`) to avoid a hard dependency
    on a specific ``transformers`` version.

    :param model: The OLMo-core hybrid transformer model.
    :param layer_types: Per-layer type list from :func:`get_hybrid_layer_types`.
    :param max_seq_len: Maximum sequence length for ``max_position_embeddings``.
    """
    blocks = list(model.blocks.values())

    attn_block: TransformerBlock | None = None
    gdn_block: TransformerBlock | None = None
    for lt, block in zip(layer_types, blocks, strict=False):
        if lt == "full_attention" and attn_block is None:
            attn_block = block
        elif lt == "linear_attention" and gdn_block is None:
            gdn_block = block

    if attn_block is None:
        raise ValueError("Hybrid model must have at least one attention layer")
    if gdn_block is None:
        raise ValueError("Hybrid model must have at least one GDN layer")

    attn: Attention = attn_block.attention
    gdn: GatedDeltaNet = gdn_block.attention

    # RoPE (from attention blocks only)
    rope_parameters: dict | None = None
    if attn.rope is not None:
        rope_theta = float(attn.rope.theta)
        rope_scaling = _get_hybrid_rope_scaling(model, layer_types)
        rope_parameters = {"rope_theta": rope_theta}
        if rope_scaling:
            rope_parameters.update(rope_scaling)
        else:
            rope_parameters["rope_type"] = "default"
        log.info(f"RoPE: {rope_parameters}")
    else:
        log.info("No RoPE configured")

    # Warn if GDN blocks are post-norm but HF expects pre-norm.
    if isinstance(gdn_block, ReorderedNormTransformerBlock):
        log.warning(
            "GDN block uses post-norm (ReorderedNormTransformerBlock) but HF olmo_hybrid "
            "expects pre-norm for linear_attention layers. The conversion will proceed, but "
            "outputs may not match exactly."
        )

    config: dict[str, Any] = {
        "model_type": "olmo_hybrid",
        "architectures": ["OlmoHybridForCausalLM"],
        # Standard transformer fields
        "vocab_size": model.vocab_size,
        "hidden_size": model.d_model,
        "intermediate_size": attn_block.feed_forward.hidden_size,
        "num_hidden_layers": len(blocks),
        "num_attention_heads": attn.n_heads,
        "num_key_value_heads": attn.n_kv_heads,
        "hidden_act": "silu",
        "max_position_embeddings": max_seq_len,
        "initializer_range": 0.02,
        "use_cache": True,
        "attention_bias": attn.w_out.bias is not None,
        "attention_dropout": 0.0,
        "rms_norm_eps": attn_block.feed_forward_norm.eps,  # TODO: revisit
        "tie_word_embeddings": model.tie_word_embeddings,
        # Hybrid layer configuration
        "layer_types": layer_types,
        # GDN (linear attention) parameters
        "linear_num_key_heads": gdn.n_heads,
        "linear_num_value_heads": gdn.n_v_heads,
        "linear_key_head_dim": gdn.head_k_dim,
        "linear_value_head_dim": gdn.head_v_dim,
        "linear_conv_kernel_dim": gdn.conv_size,
        "linear_allow_neg_eigval": gdn.allow_neg_eigval,
        # Token IDs (updated later after tokenizer is saved)
        "pad_token_id": None,
        "bos_token_id": None,
        "eos_token_id": None,
    }

    if rope_parameters is not None:
        config["rope_parameters"] = rope_parameters
    else:
        config["rope_theta"] = None

    return config
