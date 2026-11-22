import pytest
import torch
from transformers import AutoModelForCausalLM

from lobotomy.modeling.nn.attention import AttentionBackendName, AttentionType, GateConfig
from lobotomy.modeling.nn.hf import save_hf_model
from lobotomy.modeling.nn.transformer import TransformerConfig


@pytest.mark.parametrize("mode", ["folded", "fold-premix", "fold-postmix", "unfolded"])
@pytest.mark.parametrize("expansion", [2, 4])
def test_vha_hf_export_and_cached_decode(tmp_path, mode, expansion):
    config = TransformerConfig.llama_like(
        d_model=32,
        vocab_size=48,
        n_layers=2,
        n_heads=8,
        n_kv_heads=2,
        head_dim=4,
        hidden_size_multiplier=0.5,
        hidden_size_multiple_of=16,
        qk_norm=True,
        attn_backend=AttentionBackendName.torch,
        tie_word_embeddings=True,
    )
    config.block.sequence_mixer.name = AttentionType.virtual
    config.block.sequence_mixer.virtual_expansion = expansion
    model = config.build()
    model.init_weights(device=torch.device("cpu"))
    with torch.no_grad():
        for block in model.blocks.values():
            block.attention.premix.add_(torch.randn_like(block.attention.premix) * 0.1)
            block.attention.postmix_b.normal_(std=0.2)
    model.eval()
    path = tmp_path / mode
    save_hf_model(path, model.state_dict(), model, vha_export=mode)
    exported, info = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    attention = exported.model.layers[0].self_attn
    assert (attention.premix is None) == (mode in ("folded", "fold-premix"))
    assert (attention.postmix_a is None) == (mode in ("folded", "fold-postmix"))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        native = model(ids)
        full = exported(ids, use_cache=False).logits
        prefix = exported(ids[:, :3], use_cache=True)
        suffix = exported(ids[:, 3:], past_key_values=prefix.past_key_values, use_cache=True)
    torch.testing.assert_close(full, native, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(suffix.logits, full[:, 3:], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("option", ["clip", "gate"])
def test_vha_folding_rejects_nonlinear_intervening_operations(tmp_path, option):
    config = TransformerConfig.llama_like(
        d_model=32,
        vocab_size=48,
        n_layers=1,
        n_heads=8,
        n_kv_heads=2,
        head_dim=4,
        hidden_size_multiplier=0.5,
        hidden_size_multiple_of=16,
        attn_backend=AttentionBackendName.torch,
    )
    config.block.sequence_mixer.name = AttentionType.virtual
    if option == "clip":
        config.block.sequence_mixer.clip_qkv = 1.0
    else:
        config.block.sequence_mixer.gate = GateConfig()
    model = config.build()
    with pytest.raises(NotImplementedError, match="unfolded"):
        save_hf_model(tmp_path / "folded", model.state_dict(), model, vha_export="folded")
    model.init_weights(device=torch.device("cpu"))
    with torch.no_grad():
        for block in model.blocks.values():
            block.attention.postmix_b.normal_(std=0.2)
    model.eval()
    save_hf_model(tmp_path / "unfolded", model.state_dict(), model, vha_export="unfolded")
    exported = AutoModelForCausalLM.from_pretrained(tmp_path / "unfolded", trust_remote_code=True)
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(exported(ids, use_cache=False).logits, model(ids))
    if option == "clip":
        with pytest.raises(NotImplementedError, match="clipping"):
            save_hf_model(
                tmp_path / "fold-premix", model.state_dict(), model, vha_export="fold-premix"
            )
        compatible = "fold-postmix"
    else:
        with pytest.raises(NotImplementedError, match="gating"):
            save_hf_model(
                tmp_path / "fold-postmix", model.state_dict(), model, vha_export="fold-postmix"
            )
        compatible = "fold-premix"
    save_hf_model(tmp_path / compatible, model.state_dict(), model, vha_export=compatible)
    partial = AutoModelForCausalLM.from_pretrained(tmp_path / compatible, trust_remote_code=True)
    with torch.no_grad():
        torch.testing.assert_close(partial(ids, use_cache=False).logits, model(ids))
