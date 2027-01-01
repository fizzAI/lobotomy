"""Hugging Face export of looped transformers."""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.hf import convert_checkpoint_to_hf, get_hf_config
from lobotomy.modeling.nn.transformer import (
    DynamicSigmoidResidualGateConfig,
    LoopConfig,
    TransformerConfig,
    TransformerType,
)
from lobotomy.modeling.tokenizer import TokenizerConfig


def _looped_config(**loop_kwargs):
    return TransformerConfig.llama_like(
        d_model=48,
        vocab_size=64,
        n_layers=4,
        n_heads=6,
        n_kv_heads=2,
        head_dim=8,
        qk_norm=True,
        attn_backend=AttentionBackendName.torch,
        tie_word_embeddings=True,
        name=TransformerType.looped,
        loop=LoopConfig(
            loop_counts=loop_kwargs.pop("loop_counts", [2, 3]),
            num_prelude_blocks=loop_kwargs.pop("num_prelude_blocks", 1),
            num_loop_blocks=loop_kwargs.pop("num_loop_blocks", 2),
            num_coda_blocks=loop_kwargs.pop("num_coda_blocks", 1),
            **loop_kwargs,
        ),
    )


def test_looped_export_uses_first_loop_count_and_caches_each_iteration(tmp_path):
    config = _looped_config()
    model = config.build()
    model.init_weights()
    model.eval()
    tokenizer = TokenizerConfig(vocab_size=61, eos_token_id=1, pad_token_id=0)
    output = tmp_path / "hf"
    convert_checkpoint_to_hf(
        None,
        output,
        config.as_config_dict(),
        tokenizer.as_config_dict(),
        model_state_dict=model.state_dict(),
        validate=True,
        max_sequence_length=64,
    )
    hf_config = AutoConfig.from_pretrained(output, trust_remote_code=True)
    assert hf_config.num_hidden_layers == 4
    assert hf_config.num_prelude_blocks == 1
    assert hf_config.num_loop_blocks == 2
    assert hf_config.num_coda_blocks == 1
    assert hf_config.default_loop_count == 2
    assert hf_config.unrolled_num_layers == 6

    hf_model = AutoModelForCausalLM.from_pretrained(output, trust_remote_code=True).eval()
    ids = torch.randint(2, 61, (2, 9))
    with torch.no_grad():
        expected = model(ids, num_loops=2)[..., :61]
        actual = hf_model(ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        assert not torch.allclose(model(ids, num_loops=3)[..., :61], expected)
        prefix = hf_model(ids[:, :5], use_cache=True)
        continuation = hf_model(ids[:, 5:], past_key_values=prefix.past_key_values, use_cache=True)
        torch.testing.assert_close(continuation.logits, actual[:, 5:], rtol=1e-5, atol=1e-6)
        generated = hf_model.generate(
            ids[:1, :4], max_new_tokens=3, do_sample=False, eos_token_id=None
        )
        assert generated.shape == (1, 7)


def test_looped_export_rejects_residual_gate():
    model = _looped_config(residual_gate=DynamicSigmoidResidualGateConfig()).build(
        init_device="meta"
    )
    with pytest.raises(NotImplementedError, match="loop residual gates"):
        get_hf_config(model)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_prelude_blocks": 2, "num_loop_blocks": 2, "num_coda_blocks": 1}, "must equal"),
        ({"num_loop_blocks": 0}, "num_loop_blocks"),
        ({"default_loop_count": 0}, "default_loop_count"),
    ],
)
def test_looped_hf_config_validation(kwargs, match):
    from lobotomy.modeling.nn.hf import RambleyV2Config

    with pytest.raises(ValueError, match=match):
        RambleyV2Config(
            vocab_size=64,
            hidden_size=48,
            num_hidden_layers=4,
            num_attention_heads=6,
            num_key_value_heads=2,
            intermediate_size=96,
            **kwargs,
        )
