import json
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModelForCausalLM, Olmo2Config, PreTrainedTokenizerFast

from lobotomy.modeling.nn.attention import AttentionBackendName, AttentionType
from lobotomy.modeling.nn.attention.config import AttentionConfig
from lobotomy.modeling.nn.attention.dynamic_conv import DynamicConvConfig
from lobotomy.modeling.nn.attention.recurrent import GatedDeltaNetConfig
from lobotomy.modeling.nn.hf.checkpoint import (
    load_hf_model,
    prepare_block_for_hf_conversion,
    save_hf_model,
)
from lobotomy.modeling.nn.moe.moe import MoEConfig
from lobotomy.modeling.nn.transformer.config import TransformerBlockConfig, TransformerConfig


def _block(sequence_mixer, **kwargs) -> TransformerBlockConfig:
    return TransformerBlockConfig(sequence_mixer=sequence_mixer, **kwargs)


def test_prepare_block_rejects_non_attention_mixer_when_unsupported():
    block = _block(GatedDeltaNetConfig())
    with pytest.raises(NotImplementedError, match="unsupported sequence mixing config"):
        prepare_block_for_hf_conversion(
            "base block", block, device=None, validation_device=None, validate=True
        )


def test_prepare_block_skips_non_attention_mixer_when_supported():
    block = _block(GatedDeltaNetConfig())
    assert prepare_block_for_hf_conversion(
        "base block",
        block,
        device=torch.device("cpu"),
        validation_device=None,
        validate=True,
        supports_non_attention_mixers=True,
    ) == (torch.device("cpu"), None)


def test_prepare_block_rejects_dynamic_convolution():
    attention = AttentionConfig(
        name=AttentionType.default,
        backend=AttentionBackendName.torch,
        dynamic_conv=DynamicConvConfig(),
    )
    with pytest.raises(NotImplementedError, match="dynamic convolution"):
        prepare_block_for_hf_conversion(
            "base block",
            _block(attention),
            device=None,
            validation_device=None,
            validate=True,
        )


def test_prepare_block_switches_to_torch_backend_for_validation():
    attention = AttentionConfig(name=AttentionType.default, backend=AttentionBackendName.flash_2)
    device, validation_device = prepare_block_for_hf_conversion(
        "base block",
        _block(attention),
        device=torch.device("cpu"),
        validation_device=None,
        validate=True,
    )
    assert attention.backend == AttentionBackendName.torch
    assert (device, validation_device) == (torch.device("cpu"), None)


def test_prepare_block_keeps_backend_when_not_validating():
    attention = AttentionConfig(name=AttentionType.default, backend=AttentionBackendName.flash_2)
    prepare_block_for_hf_conversion(
        "base block",
        _block(attention),
        device=None,
        validation_device=None,
        validate=False,
    )
    assert attention.backend == AttentionBackendName.flash_2


def test_prepare_block_applies_moe_capacity_factor():
    moe = MoEConfig(num_experts=2)
    block = _block(AttentionConfig(backend=AttentionBackendName.torch), feed_forward_moe=moe)
    prepare_block_for_hf_conversion(
        "base block",
        block,
        device=None,
        validation_device=None,
        validate=False,
        moe_capacity_factor=1.5,
    )
    assert moe.capacity_factor == 1.5


def test_load_hf_model(tmp_path: Path):
    vocab_size = 200
    padded_vocab_size = 256
    model_config = TransformerConfig.olmo2_190M(padded_vocab_size)

    hf_config = Olmo2Config(
        vocab_size=vocab_size,
        hidden_size=model_config.d_model,
        intermediate_size=3072,
        num_hidden_layers=model_config.n_layers,
        num_attention_heads=12,
        rope_theta=500_000,
        rms_norm_eps=1e-6,
    )
    hf_model = AutoModelForCausalLM.from_config(hf_config)
    hf_model.save_pretrained(tmp_path / "hf")

    model = model_config.build()

    state_dict_options = dist_cp_sd.StateDictOptions(
        flatten_optimizer_state_dict=True, cpu_offload=True
    )
    model_state_dict = dist_cp_sd.get_model_state_dict(model, options=state_dict_options)
    load_hf_model(
        tmp_path / "hf",
        model_state_dict,
        num_embeddings=padded_vocab_size,
    )
    model.load_state_dict(model_state_dict)

    rand_input = torch.randint(0, vocab_size, (2, 3))
    with torch.no_grad():
        hf_logits, *_ = hf_model(input_ids=rand_input, return_dict=False)

    model.eval()
    with torch.no_grad():
        logits = model(input_ids=rand_input)

    assert hf_logits.shape[-1] == vocab_size
    assert logits.shape[-1] == padded_vocab_size
    torch.testing.assert_close(hf_logits, logits[..., :vocab_size])


def test_save_hf_model_uses_tokenizer_special_token_ids(tmp_path: Path):
    raw = Tokenizer(models.WordLevel({"[PAD]": 0, "[EOS]": 1, "[UNK]": 2}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )

    model_config = TransformerConfig.olmo2_190M(256)
    model = model_config.build()

    state_dict_options = dist_cp_sd.StateDictOptions(
        flatten_optimizer_state_dict=True, cpu_offload=True
    )
    model_state_dict = dist_cp_sd.get_model_state_dict(model, options=state_dict_options)
    save_hf_model(
        tmp_path / "hf",
        model_state_dict,
        model,
        huggingface_tokenizer=tokenizer,
        vocab_size=200,
    )

    generation_config = json.loads((tmp_path / "hf" / "generation_config.json").read_text())
    assert generation_config["eos_token_id"] == tokenizer.eos_token_id
    assert generation_config["pad_token_id"] == tokenizer.pad_token_id


def test_save_hf_model(tmp_path: Path):
    vocab_size = 200
    padded_vocab_size = 256
    model_config = TransformerConfig.olmo2_190M(padded_vocab_size)
    model = model_config.build()

    state_dict_options = dist_cp_sd.StateDictOptions(
        flatten_optimizer_state_dict=True, cpu_offload=True
    )
    model_state_dict = dist_cp_sd.get_model_state_dict(model, options=state_dict_options)
    save_hf_model(
        tmp_path / "hf",
        model_state_dict,
        model,
        vocab_size=vocab_size,
    )
    model.load_state_dict(model_state_dict)

    hf_model = AutoModelForCausalLM.from_pretrained(tmp_path / "hf")

    rand_input = torch.randint(0, vocab_size, (2, 3))
    with torch.no_grad():
        hf_logits, *_ = hf_model(input_ids=rand_input, return_dict=False)

    model.eval()
    with torch.no_grad():
        logits = model(input_ids=rand_input)

    assert hf_logits.shape[-1] == vocab_size
    assert logits.shape[-1] == padded_vocab_size
    torch.testing.assert_close(hf_logits, logits[..., :vocab_size])
