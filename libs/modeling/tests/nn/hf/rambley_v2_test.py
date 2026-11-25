"""HF model interfaces and inference optimizations for Rambley v2."""

import json
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM

from lobotomy.modeling.nn.hf import (
    RambleyV2Config,
    RambleyV2ForCausalLM,
    RambleyV2Model,
)
from lobotomy.modeling.nn.hf.modeling_rambley_v2 import (
    RambleyV2RotaryEmbedding,
    compute_rotary_parameters,
)
from lobotomy.modeling.testing import requires_gpu


def _config(**kwargs):
    return RambleyV2Config(
        vocab_size=31,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        max_position_embeddings=16,
        **kwargs,
    )


def test_post_norm_matches_olmo3():
    from transformers import Olmo3Config, Olmo3ForCausalLM

    reference = Olmo3ForCausalLM(
        Olmo3Config(
            vocab_size=31,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            layer_types=["full_attention"] * 3,
            max_position_embeddings=16,
            rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 10000.0}},
            eos_token_id=None,
            attn_implementation="eager",
        )
    ).eval()
    config = _config(attn_implementation="eager")
    for cfg in config.block_configs:
        cfg["post_norm"] = True
    model = RambleyV2ForCausalLM(config).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    ids = torch.tensor([[2, 3, 4, 5]])
    with torch.no_grad():
        actual = model(ids, use_cache=False).logits
        expected = reference(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("tie_embeddings", [False, True])
def test_backbone_interfaces_and_remote_loading(tmp_path, tie_embeddings):
    """Both auto classes load the same portable weights and expose standard outputs."""
    config = _config(tie_word_embeddings=tie_embeddings)
    model = RambleyV2ForCausalLM(config).eval()
    ids = torch.tensor([[2, 3, 4, 5]])
    with torch.no_grad():
        expected = model(ids, use_cache=False, output_hidden_states=True, output_attentions=True)
        backbone = model.model(ids, use_cache=False, output_hidden_states=True)
        torch.testing.assert_close(model.lm_head(backbone.last_hidden_state), expected.logits)
        assert len(expected.hidden_states) == config.num_hidden_layers + 1
        assert len(expected.attentions) == config.num_hidden_layers
        for attention in expected.attentions:
            assert attention.shape == (1, 4, 4, 4)
            assert torch.count_nonzero(attention.triu(1)) == 0
        assert len(model(ids, use_cache=False, return_dict=False)) == 1
        assert len(model.model(ids, use_cache=False, return_dict=False)) == 1
    model.save_pretrained(tmp_path / "lm")
    saved_config = json.loads((tmp_path / "lm" / "config.json").read_text())
    assert saved_config["auto_map"]["AutoModel"] == "modeling_rambley_v2.RambleyV2Model"
    restored, info = AutoModelForCausalLM.from_pretrained(
        tmp_path / "lm", trust_remote_code=True, output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    bare, info = AutoModel.from_pretrained(
        tmp_path / "lm", trust_remote_code=True, output_loading_info=True
    )
    assert not info["missing_keys"]
    with torch.no_grad():
        torch.testing.assert_close(restored(ids, use_cache=False).logits, expected.logits)
        torch.testing.assert_close(
            bare(ids, use_cache=False).last_hidden_state, backbone.last_hidden_state
        )
    bare.save_pretrained(tmp_path / "bare")
    reloaded = AutoModel.from_pretrained(tmp_path / "bare", trust_remote_code=True)
    assert reloaded.get_input_embeddings().weight.shape == (31, 32)
    restored.resize_token_embeddings(37)
    assert restored.get_input_embeddings().weight.shape == (37, 32)
    assert restored.get_output_embeddings().weight.shape == (37, 32)
    assert (
        restored.get_input_embeddings().weight is restored.get_output_embeddings().weight
    ) == tie_embeddings


@pytest.mark.parametrize("sinks", [False, True])
def test_eager_attention_and_cached_decoding(sinks):
    """GQA eager attention matches SDPA, including offset masks and left padding."""
    config = _config()
    for cfg in config.block_configs:
        cfg["use_attention_sink"] = sinks
    config.block_configs[1]["window"] = 2
    sdpa = RambleyV2ForCausalLM(config).eval()
    if sinks:
        for layer in sdpa.model.layers:
            layer.self_attn.sink_bias.data.copy_(torch.tensor([-1.0, 0.5, 1.0, 2.0]))
    eager = RambleyV2ForCausalLM(
        RambleyV2Config(**config.to_dict(), attn_implementation="eager")
    ).eval()
    eager.load_state_dict(sdpa.state_dict())
    ids = torch.tensor([[0, 0, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7, 8]])
    mask = ids.ne(0)
    with torch.no_grad():
        expected = sdpa(ids, attention_mask=mask, use_cache=False).logits
        actual = eager(ids, attention_mask=mask, use_cache=False, output_attentions=True)
        torch.testing.assert_close(actual.logits, expected, rtol=1e-5, atol=1e-6)
        prefix = eager(ids[:, :3], attention_mask=mask[:, :3])
        suffix = eager(
            ids[:, 3:6], attention_mask=mask[:, :6], past_key_values=prefix.past_key_values
        )
        torch.testing.assert_close(suffix.logits, expected[:, 3:6], rtol=1e-5, atol=1e-6)
        last = eager(ids[:, 6:], attention_mask=mask, past_key_values=suffix.past_key_values)
        torch.testing.assert_close(last.logits, expected[:, 6:], rtol=1e-5, atol=1e-6)
        # K/V stay in their smaller head count even though queries have four heads.
        assert last.past_key_values.layers[0].keys.shape[1] == 2
        for attention in actual.attentions:
            torch.testing.assert_close(
                attention[..., :2] * (~mask[:, None, None, :2]),
                torch.zeros_like(attention[..., :2]),
            )


def test_sdpa_sink_gradients_match_eager():
    config = _config()
    for cfg in config.block_configs:
        cfg["use_attention_sink"] = True
    sdpa = RambleyV2ForCausalLM(config)
    eager = RambleyV2ForCausalLM(RambleyV2Config(**config.to_dict(), attn_implementation="eager"))
    eager.load_state_dict(sdpa.state_dict())
    ids = torch.tensor([[0, 2, 3, 4], [2, 3, 4, 5]])
    mask = ids.ne(0)
    with patch(
        "torch.nn.functional.scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
    ) as attention:
        sdpa(ids, attention_mask=mask, use_cache=False).logits.square().sum().backward()
        assert attention.call_count == config.num_hidden_layers
    eager(ids, attention_mask=mask, use_cache=False).logits.square().sum().backward()
    for (name, parameter), (_, reference) in zip(
        sdpa.named_parameters(), eager.named_parameters(), strict=False
    ):
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=2e-3, atol=1e-5, msg=name)


@requires_gpu
def test_cuda_sdpa_sink_gradients_match_eager():
    config = RambleyV2Config(
        vocab_size=31,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        max_position_embeddings=64,
    )
    for cfg in config.block_configs:
        cfg["use_attention_sink"] = True
    sdpa = RambleyV2ForCausalLM(config).cuda().bfloat16()
    eager = (
        RambleyV2ForCausalLM(RambleyV2Config(**config.to_dict(), attn_implementation="eager"))
        .cuda()
        .bfloat16()
    )
    eager.load_state_dict(sdpa.state_dict())
    ids = torch.tensor([[0, 2, 3, 4], [2, 3, 4, 5]], device="cuda")
    mask = ids.ne(0)
    actual = sdpa(ids, attention_mask=mask, use_cache=False).logits
    expected = eager(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-3)
    actual.float().square().sum().backward()
    expected.float().square().sum().backward()
    for (name, parameter), (_, reference) in zip(
        sdpa.named_parameters(), eager.named_parameters(), strict=False
    ):
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=1e-1, atol=3e-3, msg=name)


@pytest.mark.parametrize("sinks", [False, True])
def test_flex_attention_matches_eager_with_cache(sinks):
    config = _config(attn_implementation="flex_attention")
    for cfg in config.block_configs:
        cfg["use_attention_sink"] = sinks
    config.block_configs[1]["window"] = 2
    config.block_configs[0]["softmax_scale"] = 0.3
    flex = RambleyV2ForCausalLM(config)
    eager = RambleyV2ForCausalLM(RambleyV2Config(**config.to_dict(), attn_implementation="eager"))
    eager.load_state_dict(flex.state_dict())
    ids = torch.tensor([[0, 0, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]])
    mask = ids.ne(0)
    with torch.no_grad():
        expected = eager(ids, attention_mask=mask, use_cache=False).logits
        actual = flex(ids, attention_mask=mask, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        prefix = flex(ids[:, :3], attention_mask=mask[:, :3])
        suffix = flex(
            ids[:, 3:5], attention_mask=mask[:, :5], past_key_values=prefix.past_key_values
        )
        last = flex(ids[:, 5:], attention_mask=mask, past_key_values=suffix.past_key_values)
        torch.testing.assert_close(suffix.logits, expected[:, 3:5], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(last.logits, expected[:, 5:], rtol=1e-4, atol=1e-5)
        attentions = flex(ids, attention_mask=mask, use_cache=False, output_attentions=True)
        torch.testing.assert_close(attentions.logits, expected, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            flex(ids, use_cache=False).logits,
            eager(ids, use_cache=False).logits,
            rtol=1e-4,
            atol=1e-5,
        )


def test_flex_attention_remote_loading(tmp_path):
    model = RambleyV2ForCausalLM(_config()).eval()
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(
        tmp_path, trust_remote_code=True, attn_implementation="flex_attention"
    ).eval()
    ids = torch.tensor([[2, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=1e-4, atol=1e-5)


@requires_gpu
@pytest.mark.parametrize("sinks", [False, True])
def test_flex_attention_gradients_match_eager(sinks):
    config = RambleyV2Config(
        vocab_size=31,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        max_position_embeddings=16,
        attn_implementation="flex_attention",
    )
    for cfg in config.block_configs:
        cfg["use_attention_sink"] = sinks
    flex = RambleyV2ForCausalLM(config).cuda()
    eager = RambleyV2ForCausalLM(
        RambleyV2Config(**config.to_dict(), attn_implementation="eager")
    ).cuda()
    eager.load_state_dict(flex.state_dict())
    ids = torch.tensor([[0, 2, 3, 4], [2, 3, 4, 5]], device="cuda")
    mask = ids.ne(0)
    flex(ids, attention_mask=mask, use_cache=False).logits.square().sum().backward()
    eager(ids, attention_mask=mask, use_cache=False).logits.square().sum().backward()
    for (name, parameter), (_, reference) in zip(
        flex.named_parameters(), eager.named_parameters(), strict=False
    ):
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=2e-3, atol=1e-5, msg=name)


@requires_gpu
def test_cuda_flex_short_gqa_with_padding_and_sinks():
    config = RambleyV2Config(
        vocab_size=31,
        hidden_size=896,
        num_hidden_layers=1,
        num_attention_heads=28,
        num_key_value_heads=7,
        intermediate_size=256,
        max_position_embeddings=64,
        attn_implementation="flex_attention",
    )
    config.block_configs[0]["use_attention_sink"] = True
    flex = RambleyV2ForCausalLM(config).cuda().bfloat16()
    eager = (
        RambleyV2ForCausalLM(RambleyV2Config(**config.to_dict(), attn_implementation="eager"))
        .cuda()
        .bfloat16()
    )
    eager.load_state_dict(flex.state_dict())
    ids = torch.randint(1, 31, (2, 36), device="cuda")
    ids[0, :2] = 0
    mask = ids.ne(0)
    actual = flex(ids, attention_mask=mask, use_cache=False).logits
    expected = eager(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=5e-3)
    actual.float().square().sum().backward()
    expected.float().square().sum().backward()
    for (name, parameter), (_, reference) in zip(
        flex.named_parameters(), eager.named_parameters(), strict=False
    ):
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=1e-1, atol=5e-3, msg=name)


@pytest.mark.parametrize(
    "scaling",
    [
        None,
        {"rope_type": "linear", "factor": 4.0, "attention_factor": 1.3},
        {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32,
            "beta_slow": 1,
        },
    ],
)
def test_rotary_cache_reuse_precision_and_extension(scaling):
    """Cached tables match direct rotary equations across growth, casts, and custom IDs."""
    config = _config(hope_training_sequence_length=16, rope_scaling=scaling)
    rotary = RambleyV2RotaryEmbedding(config.block_configs[0], config.max_position_embeddings)
    inv_freq, factor = compute_rotary_parameters(10000.0, 8, 16, scaling)
    for length in (9, 10, 35):
        positions = torch.arange(length)[None]
        cos, sin = rotary(positions, length)
        phases = positions.float().unsqueeze(-1) * inv_freq
        phases = torch.cat((phases, phases), -1)
        torch.testing.assert_close(cos, phases.cos() * factor, rtol=0, atol=0)
        torch.testing.assert_close(sin, phases.sin() * factor, rtol=0, atol=0)
        cos_ptr = rotary.cos_cached.data_ptr()
        freq_ptr = rotary.inv_freq.data_ptr()
        rotary(positions[:, -1:], length)
        assert rotary.cos_cached.data_ptr() == cos_ptr
        assert rotary.inv_freq.data_ptr() == freq_ptr
    rotary.bfloat16()
    positions = torch.tensor([[1, 4097, 7]])
    cos, sin = rotary(positions)
    phases = positions.float().unsqueeze(-1) * inv_freq
    phases = torch.cat((phases, phases), -1)
    torch.testing.assert_close(cos, phases.cos() * factor, rtol=0, atol=0)
    torch.testing.assert_close(sin, phases.sin() * factor, rtol=0, atol=0)
    assert rotary.inv_freq.dtype == torch.float32
    assert not rotary.state_dict()


def test_shared_rotary_cache_used_in_generation():
    """Repeated generation reuses tables, while frequency overrides stay independent."""
    config = _config()
    # Default blocks must be independent so one layer override affects only it.
    config.block_configs[1]["hope_length"] = 16
    assert config.block_configs[0]["hope_length"] is None
    model = RambleyV2ForCausalLM(config).eval()
    assert len(model.model.rotary_emb) == 2
    ids = torch.tensor([[2, 3, 4]])
    with torch.no_grad():
        generated = model.generate(ids, max_new_tokens=3, do_sample=False, eos_token_id=None)
        pointers = [module.cos_cached.data_ptr() for module in model.model.rotary_emb.values()]
        model.generate(ids, max_new_tokens=3, do_sample=False, eos_token_id=None)
        assert pointers == [
            module.cos_cached.data_ptr() for module in model.model.rotary_emb.values()
        ]
        assert generated.shape == (1, 6)
        ordinary = model(ids, use_cache=False).logits
        explicit = model(ids, position_ids=torch.arange(3)[None], use_cache=False).logits
        torch.testing.assert_close(ordinary, explicit, rtol=0, atol=0)
        model.bfloat16()
        model(ids, use_cache=False)
        for module in model.model.rotary_emb.values():
            assert module.inv_freq.dtype == module.cos_cached.dtype == torch.float32


@pytest.mark.parametrize("sinks", [False, True])
def test_loss_and_backward_with_selected_logits(sinks):
    """Logit selection preserves full-sequence shifted loss and gradients."""
    config = _config(tie_word_embeddings=False)
    for cfg in config.block_configs:
        cfg["use_attention_sink"] = sinks
    model = RambleyV2ForCausalLM(config)
    ids = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]])
    labels = ids.clone()
    labels[0, 2] = -100
    expected_logits = model(ids, use_cache=False).logits
    expected_loss = F.cross_entropy(
        expected_logits[:, :-1].reshape(-1, 31), labels[:, 1:].reshape(-1)
    )
    output = model(ids, labels=labels, logits_to_keep=1, use_cache=False)
    torch.testing.assert_close(output.loss, expected_loss)
    torch.testing.assert_close(output.logits, expected_logits[:, -1:])
    output.loss.backward()
    assert model.model.embed_tokens.weight.grad is not None
    assert model.model.layers[0].self_attn.q_proj.weight.grad is not None
    if sinks:
        assert model.model.layers[0].self_attn.sink_bias.grad is not None


def test_sdpa_prefill_and_single_token_fast_paths():
    """Global unpadded attention avoids materializing causal masks in SDPA."""
    model = RambleyV2ForCausalLM(_config()).eval()
    ids = torch.tensor([[2, 3, 4, 5]])
    with (
        torch.no_grad(),
        patch(
            "torch.nn.functional.scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
        ) as sdpa,
    ):
        prefix = model(ids[:, :3])
        assert all(
            call.kwargs["attn_mask"] is None and call.kwargs["is_causal"]
            for call in sdpa.call_args_list
        )
        sdpa.reset_mock()
        model(ids[:, 3:], past_key_values=prefix.past_key_values)
        assert all(
            call.kwargs["attn_mask"] is None and not call.kwargs["is_causal"]
            for call in sdpa.call_args_list
        )


@requires_gpu
def test_cuda_grouped_sdpa_matches_eager():
    """CUDA SDPA consumes compact grouped keys/values without explicit repetition."""
    config = _config()
    sdpa = RambleyV2ForCausalLM(config).cuda().eval()
    eager = (
        RambleyV2ForCausalLM(RambleyV2Config(**config.to_dict(), attn_implementation="eager"))
        .cuda()
        .eval()
    )
    eager.load_state_dict(sdpa.state_dict())
    ids = torch.tensor([[2, 3, 4, 5]], device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(sdpa(ids).logits, eager(ids).logits, rtol=1e-4, atol=1e-5)


def test_base_auto_model_from_config():
    """The registered base model is constructible without a language-model head."""
    model = AutoModel.from_config(_config())
    assert isinstance(model, RambleyV2Model)
    assert not hasattr(model, "lm_head")


def test_bf16_sdpa_sink_bias_matches_query_dtype_and_eager():
    config = _config()
    for cfg in config.block_configs:
        cfg["use_attention_sink"] = True
    sdpa = RambleyV2ForCausalLM(config).bfloat16().eval()
    eager = (
        RambleyV2ForCausalLM(RambleyV2Config(**config.to_dict(), attn_implementation="eager"))
        .bfloat16()
        .eval()
    )
    eager.load_state_dict(sdpa.state_dict())
    ids = torch.tensor([[0, 2, 3, 4], [2, 3, 4, 5]])
    mask = ids.ne(0)
    native_sdpa = F.scaled_dot_product_attention

    def check_dtype(q, k, v, **kwargs):
        assert kwargs["attn_mask"].dtype == q.dtype
        return native_sdpa(q, k, v, **kwargs)

    with (
        torch.no_grad(),
        patch("torch.nn.functional.scaled_dot_product_attention", side_effect=check_dtype),
    ):
        actual = sdpa(ids, attention_mask=mask, use_cache=False).logits
    with torch.no_grad():
        expected = eager(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("preset", ["identity_hc", "gated_residual"])
@pytest.mark.parametrize("residual_dtype", ["bfloat16", "float32"])
def test_hyper_connection_inference_with_mixed_residual_dtype(dtype, preset, residual_dtype):
    config = _config(
        gated_residual={"preset": preset, "num_streams": 2, "rank": 4, "eps": 1e-6},
        residual_dtype=residual_dtype,
    )
    for cfg in config.block_configs:
        cfg.update(virtual_expansion=2, postmix_rank=2, use_attention_sink=True)
    model = RambleyV2ForCausalLM(config).to(dtype).eval()
    ids = torch.tensor([[2, 3, 4, 5]])
    with torch.no_grad():
        full = model(ids, use_cache=False).logits
        prefix = model(ids[:, :-1], use_cache=True)
        last = model(ids[:, -1:], past_key_values=prefix.past_key_values, use_cache=True).logits
    assert full.dtype == dtype
    assert torch.isfinite(full).all()
    torch.testing.assert_close(last, full[:, -1:], rtol=3e-2, atol=3e-3)


def test_bottleneck_mlp_matches_core_module():
    """The HF bottleneck gate reproduces BottleneckGatedFeedForward exactly."""
    from lobotomy.modeling.nn.feed_forward import BottleneckGatedFeedForward
    from lobotomy.modeling.nn.hf.modeling_rambley_v2 import RambleyV2MLP

    d_model, hidden, rank = 32, 64, 8
    torch.manual_seed(0)
    core = BottleneckGatedFeedForward(
        d_model=d_model, hidden_size=hidden, bottleneck_rank=rank, bias=False
    )
    cfg = {"hidden_size": hidden, "swiglu_limit": None, "bottleneck_rank": rank}

    class _Config:
        hidden_size = d_model

    mlp = RambleyV2MLP(_Config(), cfg)
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(core.w1.weight)
        mlp.up_proj.weight.copy_(core.w3.weight)
        mlp.down_proj.weight.copy_(core.w2.weight)
        mlp.bottleneck_in_proj.weight.copy_(core.wb1.weight)
        mlp.bottleneck_out_proj.weight.copy_(core.wb2.weight)

    x = torch.randn(2, 5, d_model)
    torch.testing.assert_close(mlp(x), core(x))


def test_bottleneck_gate_end_to_end_and_remote_loading(tmp_path):
    """Bottleneck blocks run, serialize, and reload through the auto classes."""
    config = _config()
    for cfg in config.block_configs:
        cfg["bottleneck_rank"] = 4
    model = RambleyV2ForCausalLM(config).eval()
    ids = torch.tensor([[2, 3, 4, 5]])
    with torch.no_grad():
        expected = model(ids, use_cache=False).logits
    model.save_pretrained(tmp_path / "lm")
    restored, info = AutoModelForCausalLM.from_pretrained(
        tmp_path / "lm", trust_remote_code=True, output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    with torch.no_grad():
        actual = restored(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("activation", "core_activation"),
    [("relu2", "relu2"), ("silu", "silu")],
)
def test_ungated_mlp_matches_core_module(activation, core_activation):
    """The HF ungated MLP reproduces UngatedFeedForward exactly."""
    from lobotomy.modeling.nn.feed_forward import ActivationFunction, UngatedFeedForward
    from lobotomy.modeling.nn.hf.modeling_rambley_v2 import RambleyV2MLP

    d_model, hidden = 32, 64
    torch.manual_seed(0)
    core = UngatedFeedForward(
        d_model=d_model,
        hidden_size=hidden,
        bias=False,
        activation=ActivationFunction(core_activation),
    )
    cfg = {
        "hidden_size": hidden,
        "swiglu_limit": None,
        "bottleneck_rank": None,
        "gated": False,
        "activation": activation,
    }

    class _Config:
        hidden_size = d_model

    mlp = RambleyV2MLP(_Config(), cfg)
    assert mlp.up_proj is None
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(core.w1.weight)
        mlp.down_proj.weight.copy_(core.w2.weight)

    x = torch.randn(2, 5, d_model)
    torch.testing.assert_close(mlp(x), core(x))


def test_ungated_mlp_end_to_end_and_remote_loading(tmp_path):
    """Ungated blocks run, serialize without gate weights, and reload through the auto classes."""
    config = _config()
    for cfg in config.block_configs:
        cfg["gated"] = False
        cfg["activation"] = "relu2"
    model = RambleyV2ForCausalLM(config).eval()
    assert not any("up_proj" in name for name in model.state_dict())

    ids = torch.tensor([[2, 3, 4, 5]])
    with torch.no_grad():
        expected = model(ids, use_cache=False).logits
    model.save_pretrained(tmp_path / "lm")
    restored, info = AutoModelForCausalLM.from_pretrained(
        tmp_path / "lm", trust_remote_code=True, output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    with torch.no_grad():
        actual = restored(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"gated": False, "swiglu_limit": 1.0}, "swiglu_limit requires a gated"),
        ({"activation": "relu2", "swiglu_limit": 1.0}, "swiglu_limit requires the silu"),
        ({"gated": False, "bottleneck_rank": 4}, "bottleneck_rank requires a gated"),
        ({"activation": "gelu"}, "Unsupported MLP activation"),
        ({"gated": "no"}, "MLP gated must be a boolean"),
        ({"swiglu_limit": -1.0}, "swiglu_limit must be finite and positive"),
    ],
)
def test_mlp_config_validation(updates, match):
    default_block = _config().block_configs[0]
    block = {**default_block, **updates}
    with pytest.raises(ValueError, match=match):
        _config(block_configs=[{**block} for _ in range(3)])
