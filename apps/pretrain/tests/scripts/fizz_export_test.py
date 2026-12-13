"""Export a fully-featured Fizz 10m recipe to the standalone Hugging Face model.

The export parity checks themselves live with the modeling code in
``libs/modeling/tests/nn/hf/attnres_test.py``; this test only covers the recipe-built
configuration, which is what the pretraining app contributes.
"""

import pytest
from transformers import AutoModelForCausalLM

from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state
from lobotomy.modeling.nn.attention import AttentionBackendName, GateConfig
from lobotomy.modeling.nn.hf import convert_checkpoint_to_hf
from lobotomy.modeling.nn.lm_head import LMLossImplementation
from lobotomy.modeling.nn.transformer import (
    AttentionResidualConfig,
    MTPConfig,
    TransformerBlockType,
)
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.pretrain.models import build_model
from lobotomy.pretrain.recipe import Recipe
from lobotomy.runtime.dtypes import DType


@pytest.mark.parametrize("dtype", [DType.float32, DType.bfloat16])
def test_fizz_10m_checkpoint_export(tmp_path, dtype):
    tokenizer = TokenizerConfig(vocab_size=16384, eos_token_id=1, pad_token_id=0)
    config = build_model(Recipe(model_shape="10m-v3"), tokenizer)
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
    assert len(hf_model.model.layers) == 16
    assert hf_model.config.block_configs[0]["hidden_size"] == 480
    assert hf_model.config.block_configs[0]["n_heads"] == 12
    assert hf_model.config.block_configs[0]["n_kv_heads"] == 2
    assert hf_model.config.block_configs[0]["hope_length"] == 2048
    assert hf_model.config.block_configs[0]["use_attention_sink"]
    assert len(hf_model.mtp_modules) == 1
    assert hf_model.get_input_embeddings().weight.dtype == dtype.as_pt()
