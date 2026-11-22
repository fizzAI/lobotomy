import json
import sys

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lobotomy.embedding.train import embed, tokenize_texts
from lobotomy.modeling.distributed.checkpoint import save_model_and_optim_state
from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.tokenizer import TokenizerConfig


@pytest.mark.parametrize("diverged", [False, True])
def test_export_embeddings_match_native_after_reload(tmp_path, monkeypatch, diverged):
    sentence_transformers = pytest.importorskip("sentence_transformers")
    from lobotomy.embedding.export import main

    tokenizer_dir = tmp_path / "tokenizer"
    raw = Tokenizer(
        models.WordLevel(
            {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "hello": 3, "world": 4},
            unk_token="[UNK]",
        )
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    tokenizer.chat_template = (
        "{{ raise_exception('embedding inputs must not use chat templates') }}"
    )
    tokenizer.save_pretrained(tokenizer_dir)
    tokenizer_config = TokenizerConfig(
        vocab_size=5, eos_token_id=1, pad_token_id=0, identifier=str(tokenizer_dir)
    )
    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=5,
        n_layers=2,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        tie_word_embeddings=diverged,
    )
    model = config.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    if diverged:
        model.lm_head.w_out.weight = torch.nn.Parameter(model.embeddings.weight.detach().clone())
        with torch.no_grad():
            model.embeddings.weight.add_(0.05)
    model.eval()
    checkpoint, output = tmp_path / "checkpoint", tmp_path / "output"
    checkpoint.mkdir()
    save_model_and_optim_state(str(checkpoint / "model_and_optim"), model)
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model": config.as_config_dict(),
                "dataset": {"tokenizer": tokenizer_config.as_config_dict()},
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["export", str(checkpoint), str(output), "--max-length", "8"])
    main()
    exported = sentence_transformers.SentenceTransformer(
        str(output), trust_remote_code=True, device="cpu"
    )
    texts = ["hello world", "hello " * 20]
    expected = embed(model, tokenize_texts(tokenizer, tokenizer_config, texts, 8)).detach()
    actual = exported.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    assert (output / "modeling_rambley_v2.py").is_file()


def test_existing_eos_tokenizer_is_preserved(tmp_path):
    from tokenizers.processors import TemplateProcessing
    from transformers import AutoTokenizer

    from lobotomy.embedding.export import prepare_tokenizer

    raw = Tokenizer(
        models.WordLevel({"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "hello": 3}, unk_token="[UNK]")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.post_processor = TemplateProcessing(single="$A [EOS]", special_tokens=[("[EOS]", 1)])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    tokenizer.save_pretrained(tmp_path)
    config = TokenizerConfig(vocab_size=4, eos_token_id=1, pad_token_id=0)
    prepare_tokenizer(tmp_path, config, 4)
    loaded = AutoTokenizer.from_pretrained(tmp_path)
    assert loaded.encode("hello hello hello hello") == [3, 3, 3, 3, 1]
    assert loaded("hello hello hello hello", truncation=True, max_length=4)["input_ids"] == [
        3,
        3,
        3,
        1,
    ]
