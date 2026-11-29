import pytest

from lobotomy.modeling.tokenizer import TokenizerConfig


def test_raw_bytes_and_unicode():
    tokenizer = TokenizerConfig.bytes().build()
    raw = bytes(range(256))
    assert tokenizer.decode_bytes(tokenizer.encode_bytes(raw)) == raw
    for text in ("", "hello\x00world", "中文 हिन्दी 👩🏽‍💻", "é e\u0301", "<|eos|>"):
        assert tokenizer.decode(tokenizer.encode(text)) == text
        assert tokenizer.encode(text) == list(text.encode("utf-8"))
    with pytest.raises(ValueError, match="Invalid byte token ID: 999"):
        tokenizer.decode_bytes([999])


def test_specials_and_incremental_decoding():
    config = TokenizerConfig.bytes({"<|im_model|>": 259})
    tokenizer = TokenizerConfig.from_dict(config.as_config_dict()).build()
    assert tokenizer.encode("<|im_model|>") != [259]
    assert tokenizer.decode([259, 65, 256]) == "A"
    decoder = tokenizer.incremental_decoder()
    encoded = tokenizer.encode("你😀")
    pieces = [decoder.decode(bytes([i])) for i in encoded]
    assert "".join(pieces) + decoder.decode(b"", final=True) == "你😀"
    assert tokenizer.decode([255]) == "\ufffd"
    assert tokenizer.fingerprint != TokenizerConfig.bytes().build().fingerprint
