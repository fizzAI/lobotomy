from pathlib import Path

import torch

from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.hf.convert_checkpoint import convert_checkpoint_to_hf
from lobotomy.modeling.nn.transformer.config import TransformerBlockType, TransformerConfig
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.runtime.dtypes import DType


def test_export_with_bf16_residuals_and_fp32_weights(tmp_path: Path):
    config = TransformerConfig.llama_like(
        d_model=32,
        n_layers=2,
        n_heads=2,
        vocab_size=64,
        block_name=TransformerBlockType.reordered_norm,
        qk_norm=True,
        attn_backend=AttentionBackendName.torch,
        residual_dtype=DType.bfloat16,
    )
    model = config.build(init_device="cpu")
    model.init_weights()
    state = model.state_dict()
    config_dict = config.as_config_dict()
    tokenizer = TokenizerConfig(vocab_size=64, eos_token_id=1, pad_token_id=0)
    convert_checkpoint_to_hf(
        None,
        tmp_path / "hf",
        config_dict,
        tokenizer.as_config_dict(),
        model_state_dict=state,
        validate=True,
        max_sequence_length=128,
    )
    assert model.residual_dtype == torch.bfloat16
    assert config_dict["residual_dtype"] == DType.bfloat16
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_bf16_export_validates_without_losing_weight_mismatch_detection(tmp_path: Path):
    import pytest
    from safetensors.torch import load_file, save_file

    from lobotomy.modeling.nn.attention import GateConfig, SlidingWindowAttentionConfig
    from lobotomy.modeling.nn.hf.convert_checkpoint import validate_conversion
    from lobotomy.modeling.nn.rope import HoPEConfig

    config = TransformerConfig.llama_like(
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        vocab_size=512,
        dtype=DType.bfloat16,
        gate=GateConfig(),
        qk_norm=True,
        sliding_window=SlidingWindowAttentionConfig(pattern=[128, 128, -1]),
        attn_backend=AttentionBackendName.torch,
        tie_word_embeddings=True,
    )
    config.block.sequence_mixer.use_attention_sink = True
    config.block.sequence_mixer.rope.hope = HoPEConfig(training_sequence_length=2048)
    model = config.build(init_device="cpu")
    model.init_weights()
    output = tmp_path / "hf"
    tokenizer = TokenizerConfig(vocab_size=512, eos_token_id=1, pad_token_id=0)
    convert_checkpoint_to_hf(
        None,
        output,
        config.as_config_dict(),
        tokenizer.as_config_dict(),
        model_state_dict=model.state_dict(),
        validate=True,
        max_sequence_length=128,
    )
    weights_path = output / "model.safetensors"
    weights = load_file(weights_path)
    assert weights["model.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16
    weights["model.layers.0.self_attn.q_proj.weight"] = torch.zeros_like(
        weights["model.layers.0.self_attn.q_proj.weight"]
    )
    save_file(weights, weights_path, metadata={"format": "pt"})
    with pytest.raises(AssertionError):
        validate_conversion(output, model, tokenizer.vocab_size)


def test_export_preserves_diverged_checkpoint_embedding_and_head(tmp_path: Path):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = TransformerConfig.llama_like(
        d_model=32,
        n_layers=2,
        n_heads=2,
        vocab_size=64,
        dtype=DType.bfloat16,
        tie_word_embeddings=True,
    )
    model = config.build(init_device="cpu")
    model.init_weights()
    model.lm_head.w_out.weight = torch.nn.Parameter(model.embeddings.weight.detach().clone())
    with torch.no_grad():
        model.embeddings.weight.add_(0.05)
    assert not torch.equal(model.embeddings.weight, model.lm_head.w_out.weight)
    output = tmp_path / "hf"
    tokenizer = TokenizerConfig(vocab_size=64, eos_token_id=1, pad_token_id=0)
    convert_checkpoint_to_hf(
        None,
        output,
        config.as_config_dict(),
        tokenizer.as_config_dict(),
        model_state_dict=model.state_dict(),
        validate=True,
        max_sequence_length=128,
    )
    hf_config = AutoConfig.from_pretrained(output, trust_remote_code=True)
    assert not hf_config.tie_word_embeddings
    hf_model = AutoModelForCausalLM.from_pretrained(output, trust_remote_code=True, dtype="auto")
    torch.testing.assert_close(
        hf_model.model.embed_tokens.weight, model.embeddings.weight, rtol=0, atol=0
    )
    torch.testing.assert_close(hf_model.lm_head.weight, model.lm_head.w_out.weight, rtol=0, atol=0)


def test_gated_residual_bf16_export_validation(tmp_path: Path):
    import pytest
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig

    from lobotomy.modeling.nn.hf.convert_checkpoint import validate_conversion
    from lobotomy.modeling.nn.hyper_connection import HyperConnectionConfig

    config = TransformerConfig.llama_like(
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=512,
        dtype=DType.bfloat16,
        residual_dtype=DType.bfloat16,
        hyper_connection=HyperConnectionConfig.preset("gated_residual"),
        attn_backend=AttentionBackendName.torch,
    )
    config.block.feed_forward.name = "bottleneck_gated"
    config.block.feed_forward.bottleneck_rank = 16
    model = config.build(init_device="cpu")
    model.init_weights()
    tokenizer = TokenizerConfig(vocab_size=512, eos_token_id=1, pad_token_id=0)
    output = tmp_path / "hf"
    convert_checkpoint_to_hf(
        None,
        output,
        config.as_config_dict(),
        tokenizer.as_config_dict(),
        model_state_dict=model.state_dict(),
        dtype=DType.bfloat16,
        validate=True,
        max_sequence_length=128,
    )
    assert AutoConfig.from_pretrained(output, trust_remote_code=True).residual_dtype == "bfloat16"
    validate_conversion(output, model, tokenizer.vocab_size, dtype=DType.bfloat16)
    assert model.residual_dtype == torch.bfloat16

    weights_path = output / "model.safetensors"
    weights = load_file(weights_path)
    weights["model.layers.0.self_attn.q_proj.weight"].zero_()
    save_file(weights, weights_path, metadata={"format": "pt"})
    with pytest.raises(AssertionError):
        validate_conversion(output, model, tokenizer.vocab_size, dtype=DType.bfloat16)
