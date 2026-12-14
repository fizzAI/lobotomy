import math
from types import SimpleNamespace

import torch

from lobotomy.modeling.nn.hf.convert import convert_state_from_hf
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.testing.utils import requires_fla
from lobotomy.runtime.dtypes import DType


def _config(**overrides) -> TransformerConfig:
    params = {
        "d_model": 16,
        "vocab_size": 32,
        "n_layers": 5,
        "n_heads": 2,
        "n_kv_heads": 1,
        "head_dim": 8,
        "intermediate_size": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 8,
    }
    params.update(overrides)
    return TransformerConfig.olmicro_like(**params)


def _hf_state(hf_config, config: TransformerConfig) -> dict[str, torch.Tensor]:
    d_model = config.d_model
    state = {
        "model.embed_tokens.weight": torch.randn(config.vocab_size, d_model),
        "model.embed_norm.weight": torch.randn(d_model),
        "model.norm.weight": torch.randn(d_model),
        "lm_head.weight": torch.randn(config.vocab_size, d_model),
    }
    for layer_idx, layer_type in enumerate(hf_config.layer_types):
        prefix = f"model.layers.{layer_idx}."
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "ffn_layernorm",
            "post_feedforward_layernorm",
        ):
            state[f"{prefix}{name}.weight"] = torch.randn(d_model)
        state[f"{prefix}mlp.gate_proj.weight"] = torch.randn(32, d_model)
        state[f"{prefix}mlp.up_proj.weight"] = torch.randn(32, d_model)
        state[f"{prefix}mlp.down_proj.weight"] = torch.randn(d_model, 32)
        if layer_type == "full_attention":
            state[f"{prefix}self_attn.q_proj.weight"] = torch.randn(16, d_model)
            state[f"{prefix}self_attn.k_proj.weight"] = torch.randn(8, d_model)
            state[f"{prefix}self_attn.v_proj.weight"] = torch.randn(8, d_model)
            state[f"{prefix}self_attn.o_proj.weight"] = torch.randn(d_model, 16)
            state[f"{prefix}self_attn.q_norm.weight"] = torch.randn(8)
            state[f"{prefix}self_attn.k_norm.weight"] = torch.randn(8)
            state[f"{prefix}self_attn.attn_gate.weight"] = torch.randn(16, d_model)
        else:
            state[f"{prefix}linear_attn.q_proj.weight"] = torch.randn(8, d_model)
            state[f"{prefix}linear_attn.k_proj.weight"] = torch.randn(8, d_model)
            state[f"{prefix}linear_attn.v_proj.weight"] = torch.randn(16, d_model)
            state[f"{prefix}linear_attn.a_proj.weight"] = torch.randn(2, d_model)
            state[f"{prefix}linear_attn.b_proj.weight"] = torch.randn(2, d_model)
            state[f"{prefix}linear_attn.g_proj.weight"] = torch.randn(16, d_model)
            state[f"{prefix}linear_attn.o_proj.weight"] = torch.randn(d_model, 16)
            state[f"{prefix}linear_attn.q_conv1d.weight"] = torch.randn(8, 1, 4)
            state[f"{prefix}linear_attn.k_conv1d.weight"] = torch.randn(8, 1, 4)
            state[f"{prefix}linear_attn.v_conv1d.weight"] = torch.randn(16, 1, 4)
            state[f"{prefix}linear_attn.A_log"] = torch.randn(2)
            state[f"{prefix}linear_attn.dt_bias"] = torch.randn(2)
            state[f"{prefix}linear_attn.o_norm.weight"] = torch.randn(8)
    return state


def test_olmicro_2_7b_config():
    config = TransformerConfig.olmicro_2_7B(vocab_size=16384)
    assert config.d_model == 1536
    assert config.n_layers == 30
    assert config.embed_scale == math.sqrt(1536)
    assert config.embedding_norm is not None
    assert config.embedding_norm.eps == 1e-6
    assert config.dtype == DType.bfloat16
    assert config.block_pattern == [
        "attn" if i % 5 == 4 else "gdn" for i in range(30)
    ]
    assert not config.tie_word_embeddings


def _layer_types(config: TransformerConfig) -> list[str]:
    return [
        "full_attention" if name == "attn" else "linear_attention"
        for name in config.block_pattern
    ]


def test_olmicro_state_conversion():
    config = _config()
    hf_config = SimpleNamespace(
        model_type="olmicro",
        num_hidden_layers=config.n_layers,
        layer_types=_layer_types(config),
        tie_word_embeddings=False,
    )
    hf_state = _hf_state(hf_config, config)

    converted = convert_state_from_hf(hf_config, hf_state, model_type="olmicro")

    assert len(converted) == len(hf_state)
    torch.testing.assert_close(
        converted["blocks.0.attention.w_g.weight"],
        hf_state["model.layers.0.linear_attn.g_proj.weight"],
    )
    torch.testing.assert_close(
        converted["blocks.0.attention.q_conv1d.weight"],
        hf_state["model.layers.0.linear_attn.q_conv1d.weight"],
    )
    torch.testing.assert_close(
        converted["blocks.4.attention.w_g.weight"],
        hf_state["model.layers.4.self_attn.attn_gate.weight"],
    )
    torch.testing.assert_close(
        converted["blocks.4.attention_norm.weight"],
        hf_state["model.layers.4.input_layernorm.weight"],
    )
    torch.testing.assert_close(
        converted["blocks.4.post_feed_forward_norm.weight"],
        hf_state["model.layers.4.post_feedforward_layernorm.weight"],
    )
    torch.testing.assert_close(
        converted["embedding_norm.weight"], hf_state["model.embed_norm.weight"]
    )
    torch.testing.assert_close(converted["lm_head.norm.weight"], hf_state["model.norm.weight"])


@requires_fla
def test_olmicro_config_matches_converted_state():
    config = _config()
    hf_config = SimpleNamespace(
        model_type="olmicro",
        num_hidden_layers=config.n_layers,
        layer_types=_layer_types(config),
        tie_word_embeddings=False,
    )
    converted = convert_state_from_hf(
        hf_config, _hf_state(hf_config, config), model_type="olmicro"
    )
    model = config.build(init_device="meta")

    assert set(converted) == set(model.state_dict())
    for key, tensor in model.state_dict().items():
        assert converted[key].shape == tensor.shape
    assert config.num_params == sum(parameter.numel() for parameter in model.parameters())
