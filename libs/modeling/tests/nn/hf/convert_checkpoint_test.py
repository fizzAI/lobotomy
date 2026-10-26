from pathlib import Path

import torch

from lobotomy.modeling.config import DType
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.hf.convert_checkpoint import convert_checkpoint_to_hf
from lobotomy.modeling.nn.transformer.config import TransformerBlockType, TransformerConfig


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
