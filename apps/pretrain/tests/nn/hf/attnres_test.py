"""HF export parity and standalone generation for the configurable Rambley v2 architecture."""

import os
import subprocess
import sys
from copy import deepcopy

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from lobotomy.runtime.dtypes import DType
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state
from lobotomy.modeling.nn.attention import (
    AttentionBackendName,
    GateConfig,
    SlidingWindowAttentionConfig,
)
from lobotomy.modeling.nn.hf import (
    convert_checkpoint_to_hf,
    convert_state_from_hf,
    convert_state_to_hf,
    get_hf_config,
    load_hf_model,
)
from lobotomy.modeling.nn.lm_head import LMLossImplementation
from lobotomy.modeling.nn.rope import HoPEConfig, YaRNRoPEScalingConfig
from lobotomy.modeling.nn.transformer import (
    AttentionResidualConfig,
    MTPConfig,
    TransformerBlockType,
    TransformerConfig,
)
from lobotomy.pretrain.models import build_model
from lobotomy.pretrain.recipe import Recipe


def _model_config(block_size=1, reordered=False, gate="headwise", sinks=False, mtp_layers=0):
    config = TransformerConfig.llama_like(
        d_model=48,
        vocab_size=64,
        n_layers=3,
        n_heads=6,
        n_kv_heads=2,
        head_dim=8,
        qk_norm=True,
        hidden_size_multiplier=2.5,
        hidden_size_multiple_of=32,
        attn_backend=AttentionBackendName.torch,
        layer_norm_eps=1e-6,
        rope_theta=10_000,
        tie_word_embeddings=True,
        gate=GateConfig(granularity=gate, full_precision=True) if gate else None,
        attention_residual=AttentionResidualConfig(block_size=block_size) if block_size else None,
        block_name=(
            TransformerBlockType.reordered_norm if reordered else TransformerBlockType.default
        ),
        sliding_window=SlidingWindowAttentionConfig(pattern=[4, 4, -1]),
    )
    config.block.sequence_mixer.rope.hope = HoPEConfig(training_sequence_length=32)
    config.block.sequence_mixer.use_attention_sink = sinks
    if mtp_layers:
        config.mtp = MTPConfig(num_layers=mtp_layers)
    return config


@pytest.mark.parametrize(
    "block_size,gate,sinks,mtp_layers",
    [
        (1, "headwise", False, 0),
        (3, "elementwise", True, 2),
        (4, None, True, 1),
        (None, "headwise", False, 1),
        (None, None, True, 0),
        (None, None, False, 0),
    ],
)
def test_export_logits_and_cached_generation(tmp_path, block_size, gate, sinks, mtp_layers):
    config = _model_config(block_size, gate=gate, sinks=sinks, mtp_layers=mtp_layers)
    config.tie_word_embeddings = gate != "elementwise"
    model = config.build()
    model.init_weights()
    model.eval()
    # Uniform zero queries would miss broken depth weighting or omitted learned parameters.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith((".query", ".key_scale", ".w_g.weight", ".sink_bias")):
                parameter.normal_(mean=0.2, std=0.3)
    tokenizer = TokenizerConfig(vocab_size=61, eos_token_id=1, pad_token_id=0)
    output = tmp_path / "hf"
    convert_checkpoint_to_hf(
        None,
        output,
        config.as_config_dict(),
        tokenizer.as_config_dict(),
        model_state_dict=model.state_dict(),
        max_sequence_length=128,
        validate=True,
        debug=True,
    )
    hf_config = AutoConfig.from_pretrained(output, trust_remote_code=True)
    assert hf_config.model_type == "rambley_v2"
    assert hf_config.vocab_size == 61
    assert hf_config.max_position_embeddings == 128
    assert {path.name for path in output.glob("*.py")} == {
        "config_rambley_v2.py",
        "modeling_rambley_v2.py",
    }
    hf_model, info = AutoModelForCausalLM.from_pretrained(
        output, trust_remote_code=True, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert len(hf_model.mtp_modules) == mtp_layers
    exported_state = convert_state_to_hf(hf_config, model.state_dict())
    for name, tensor in exported_state.items():
        if name.startswith("mtp_modules.") or name.endswith("sink_bias"):
            torch.testing.assert_close(hf_model.state_dict()[name], tensor, rtol=0, atol=0)
    for module in hf_model.mtp_modules.values():
        module.register_forward_pre_hook(lambda *_: pytest.fail("Causal generation ran MTP"))
    assert (
        hf_model.get_input_embeddings().weight is hf_model.get_output_embeddings().weight
    ) == config.tie_word_embeddings
    ids = torch.randint(2, 61, (2, 11))
    with torch.no_grad():
        expected = model(ids)[..., :61]
        actual = hf_model(ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        prefix = hf_model(ids[:, :7], use_cache=True)
        continuation = hf_model(ids[:, 7:], past_key_values=prefix.past_key_values, use_cache=True)
        torch.testing.assert_close(continuation.logits, actual[:, 7:], rtol=1e-5, atol=1e-6)
        mask = torch.ones_like(ids)
        mask[0, :3] = 0
        padded = hf_model(ids, attention_mask=mask, use_cache=False).logits
        unpadded = hf_model(ids[:1, 3:], use_cache=False).logits
        torch.testing.assert_close(padded[:1, 3:], unpadded, rtol=1e-5, atol=1e-6)
        prefix = hf_model(ids[:, :7], attention_mask=mask[:, :7], use_cache=True)
        continuation = hf_model(
            ids[:, 7:], attention_mask=mask, past_key_values=prefix.past_key_values, use_cache=True
        )
        torch.testing.assert_close(continuation.logits[:, :], padded[:, 7:], rtol=1e-5, atol=1e-6)
        generated = hf_model.generate(
            ids[:1, :4], max_new_tokens=3, do_sample=False, eos_token_id=None
        )
        assert generated.shape == (1, 7)


@pytest.mark.parametrize("mtp_layers", [0, 1, 4])
def test_native_weights_roundtrip(mtp_layers):
    model = _model_config(sinks=True, mtp_layers=mtp_layers).build()
    config = get_hf_config(model)
    state = model.state_dict()
    exported = convert_state_to_hf(config, state)
    restored = convert_state_from_hf(config, exported, model_type=config.model_type)
    assert state.keys() == restored.keys()
    for key in state:
        assert torch.equal(state[key], restored[key])


@pytest.mark.parametrize("factor", [4, 8])
def test_hope_yarn_export_and_cached_generation(tmp_path, factor):
    """Rambley exports retain full-layer YaRN and local HoPE."""
    config = _model_config(sinks=True, mtp_layers=1).with_rope_scaling(
        YaRNRoPEScalingConfig(factor=factor, old_context_len=32)
    )
    model = config.build()
    model.init_weights()
    model.eval()
    output = tmp_path / "hf"
    convert_checkpoint_to_hf(
        None,
        output,
        config.as_config_dict(),
        TokenizerConfig(vocab_size=64, eos_token_id=1, pad_token_id=0).as_config_dict(),
        model_state_dict=model.state_dict(),
        max_sequence_length=32 * factor,
        validate=True,
    )
    hf_model = AutoModelForCausalLM.from_pretrained(output, trust_remote_code=True)
    ids = torch.randint(2, 64, (1, 41))
    with torch.no_grad():
        expected = model(ids)
        actual = hf_model(ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        prefix = hf_model(ids[:, :35], use_cache=True)
        continuation = hf_model(ids[:, 35:], past_key_values=prefix.past_key_values, use_cache=True)
        torch.testing.assert_close(continuation.logits, actual[:, 35:], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("variant", ["rope", "no_rope", "head_qk_norm", "no_qk_norm", "mixed"])
def test_configurable_attention_variants(variant):
    """One modeling class reproduces position encodings, norms, and per-layer overrides."""
    config = _model_config(block_size=3, gate=None, sinks=True)
    att = config.block.sequence_mixer
    if variant == "rope":
        att.rope.hope = None
    elif variant == "no_rope":
        att.rope = None
    elif variant == "head_qk_norm":
        att.use_head_qk_norm = True
    elif variant == "no_qk_norm":
        att.qk_norm = None
    else:
        override = deepcopy(config.block)
        override.sequence_mixer.rope.hope = None
        override.sequence_mixer.rope.theta = 20_000
        override.sequence_mixer.n_heads = 4
        override.sequence_mixer.use_attention_sink = False
        override.sequence_mixer.qk_norm = None
        override.sequence_mixer.clip_qkv = 0.05
        override.sequence_mixer.gate = GateConfig(granularity="elementwise")
        override.feed_forward.hidden_size = 128
        override.feed_forward.swiglu_limit = 0.05
        override.attention_residual_alpha = 0.7
        override.feed_forward_residual_alpha = 1.1
        config.block_overrides = {1: override}
        config.embed_scale = 0.8
    model = config.build()
    model.init_weights()
    model.eval()
    hf_config = get_hf_config(model)
    assert hf_config.model_type == "rambley_v2"
    hf_model = AutoModelForCausalLM.from_config(hf_config)
    hf_model.load_state_dict(convert_state_to_hf(hf_config, model.state_dict()), strict=True)
    hf_model.eval()
    ids = torch.randint(0, config.vocab_size, (2, 9))
    with torch.no_grad():
        torch.testing.assert_close(
            hf_model(ids, use_cache=False).logits, model(ids), rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize("reordered", [False, True])
def test_rambley_v2_rejects_reordered_norm(reordered):
    """The portable architecture has a fixed default block normalization order."""
    model = _model_config(block_size=1 if reordered else None, reordered=True).build()
    with pytest.raises(NotImplementedError, match="pre-norm|Unsupported block"):
        get_hf_config(model)


def test_custom_mtp_block_export_and_resave(tmp_path):
    """Retain custom auxiliary blocks without adding depth attention or running them in generation."""
    config = _model_config(sinks=True)
    block = deepcopy(config.block)
    block.sequence_mixer.n_heads = 4
    block.sequence_mixer.rope.hope = None
    block.feed_forward.hidden_size = 128
    config.mtp = MTPConfig(num_layers=2, block=block, norm_eps=1e-5)
    model = config.build()
    model.init_weights()
    model.eval()
    export_config = config.as_config_dict()
    export_config["mtp"]["block"]["sequence_mixer"]["backend"] = "flash_4"
    output = tmp_path / "hf"
    convert_checkpoint_to_hf(
        None,
        output,
        export_config,
        TokenizerConfig(vocab_size=64, eos_token_id=1, pad_token_id=0).as_config_dict(),
        model_state_dict=model.state_dict(),
        validate=True,
    )
    hf_model = AutoModelForCausalLM.from_pretrained(output, trust_remote_code=True)
    for index, module in hf_model.mtp_modules.items():
        assert not hasattr(module.block, "attention_residual")
        hidden, embeds = torch.randn(2, 7, 48), torch.randn(2, 7, 48)
        with torch.no_grad():
            torch.testing.assert_close(
                module(hidden, embeds, torch.arange(7)[None]),
                model.mtp_modules[index](hidden, embeds),
                rtol=1e-5,
                atol=1e-6,
            )
    hf_model.save_pretrained(tmp_path / "resaved")
    restored, info = AutoModelForCausalLM.from_pretrained(
        tmp_path / "resaved", trust_remote_code=True, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for name, tensor in hf_model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], tensor, rtol=0, atol=0)
    native_state = {name: torch.empty_like(tensor) for name, tensor in model.state_dict().items()}
    load_hf_model(tmp_path / "resaved", native_state, trust_remote_code=True)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(native_state[name], tensor, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [DType.float32, DType.bfloat16])
def test_fizz_10m_checkpoint_export(tmp_path, dtype):
    tokenizer = TokenizerConfig(vocab_size=16384, eos_token_id=1, pad_token_id=0)
    config = build_model(Recipe(model_shape="10m"), tokenizer)
    config.block.name = TransformerBlockType.default
    config.block.sequence_mixer.gate = GateConfig(granularity="headwise", full_precision=True)
    config.attention_residual = AttentionResidualConfig(block_size=1)
    config.block.sequence_mixer.use_attention_sink = True
    config.mtp = MTPConfig(num_layers=1)
    config.residual_dtype = DType.bfloat16
    config.lm_head.loss_implementation = LMLossImplementation.fused_linear
    export_config = config.as_config_dict()
    # Train-time FlashAttention 4 is replaced with SDPA by the converter.
    config.block.sequence_mixer.backend = AttentionBackendName.torch
    model = config.build()
    model.init_weights()
    save_model_and_optim_state(tmp_path / "checkpoint" / "model_and_optim", model)
    output = tmp_path / "hf"
    convert_checkpoint_to_hf(
        tmp_path / "checkpoint",
        output,
        export_config,
        tokenizer.as_config_dict(),
        dtype=dtype,
        max_sequence_length=2048,
        validate=True,
    )
    hf_model = AutoModelForCausalLM.from_pretrained(output, trust_remote_code=True, dtype="auto")
    assert hf_model.config.hidden_size == 192
    assert len(hf_model.model.layers) == 8
    assert hf_model.config.block_configs[0]["hidden_size"] == 1280
    assert hf_model.config.block_configs[0]["n_heads"] == 6
    assert hf_model.config.block_configs[0]["n_kv_heads"] == 2
    assert hf_model.config.block_configs[0]["hope_length"] == 2048
    assert hf_model.config.block_configs[0]["use_attention_sink"]
    assert len(hf_model.mtp_modules) == 1
    assert hf_model.get_input_embeddings().weight.dtype == dtype.as_pt()


def test_export_loads_without_olmo_core(tmp_path):
    config = _model_config(sinks=True, mtp_layers=2)
    config.residual_dtype = DType.bfloat16
    model = config.build()
    model.init_weights()
    output = tmp_path / "hf"
    convert_checkpoint_to_hf(
        None,
        output,
        config.as_config_dict(),
        TokenizerConfig(vocab_size=64, eos_token_id=1, pad_token_id=0).as_config_dict(),
        model_state_dict=model.state_dict(),
        max_sequence_length=128,
        validate=True,
    )
    # Isolated Python drops PYTHONPATH and the repo cwd; prohibit package imports even
    # if OLMo Core happens to be installed editable in the interpreter environment.
    code = """
import sys
class NoCore:
    def find_spec(self, fullname, *args):
        if fullname.startswith("lobotomy.modeling"):
            raise ImportError("Export must not depend on lobotomy.modeling")
sys.meta_path.insert(0, NoCore())
import torch
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(sys.argv[1], trust_remote_code=True)
ids = torch.tensor([[2, 3, 4]])
assert model.generate(ids, max_new_tokens=2, do_sample=False, eos_token_id=None).shape == (1, 5)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(output)],
        cwd=tmp_path,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("preset", ["gated_residual", "identity_hc"])
@pytest.mark.parametrize("bottleneck", [False, True])
def test_gated_residual_export_and_cached_generation(tmp_path, bottleneck, preset):
    from lobotomy.modeling.nn.transformer import HyperConnectionConfig

    config = _model_config(block_size=None, gate=None)
    config.hyper_connection = HyperConnectionConfig.preset(preset)
    config.hyper_connection.streams = 3
    if preset == "gated_residual":
        config.hyper_connection.read.rank = 7
    config.hyper_connection.eps = 1e-5
    if bottleneck:
        config.block.feed_forward.name = "bottleneck_gated"
        config.block.feed_forward.bottleneck_rank = 8
    model = config.build()
    model.init_weights()
    model.eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".attention_residual_stream." in name or ".feed_forward_residual_stream." in name or name.startswith("final_stream_read."):
                parameter.normal_(mean=0.1, std=0.2)
    from lobotomy.modeling.nn.hf.config import get_hf_config
    from lobotomy.modeling.nn.hf.convert import convert_state_from_hf, convert_state_to_hf

    hf_config = get_hf_config(model)
    hf_state = convert_state_to_hf(hf_config, model.state_dict())
    roundtrip = convert_state_from_hf(hf_config, hf_state, model_type="rambley_v2")
    assert roundtrip.keys() == model.state_dict().keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(roundtrip[key], value)
    output = tmp_path / "gr"
    convert_checkpoint_to_hf(
        None,
        output,
        config.as_config_dict(),
        TokenizerConfig(vocab_size=64, eos_token_id=1, pad_token_id=0).as_config_dict(),
        model_state_dict=model.state_dict(),
        max_sequence_length=32,
        validate=False,
    )
    hf, info = AutoModelForCausalLM.from_pretrained(
        output, trust_remote_code=True, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    ids = torch.randint(2, 64, (2, 11))
    with torch.no_grad():
        expected = model(ids)
        actual = hf(ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        prefix = hf(ids[:, :7], use_cache=True)
        continuation = hf(ids[:, 7:], past_key_values=prefix.past_key_values, use_cache=True)
        torch.testing.assert_close(continuation.logits, actual[:, 7:], atol=1e-6, rtol=1e-5)
