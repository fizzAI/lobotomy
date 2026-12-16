import pytest

from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.tokenize.parquet_source import Cursor
from lobotomy.tokenize.templating import ChatTemplate, TemplatingConfig
from lobotomy.tokenize.tokenize_config import TokenizeConfig
from lobotomy.tokenize.tokenize_hf_stream import (
    ByteTokenizerAdapter,
    ShardBuilder,
    build_run_identity,
    build_tokenizer_config,
    flush_shard,
    load_resume_state,
    resolve_dtype,
)


def test_byte_adapter_shard_resume_and_template(tmp_path):
    import numpy as np

    special = {"<|im_system|>": 259, "<|im_human|>": 260, "<|im_model|>": 261, "<|im_end|>": 262}
    adapter = ByteTokenizerAdapter(special)
    assert list(adapter.encode_batch(["你好", "abc"], 1024)) == [
        list("你好".encode()),
        [97, 98, 99],
    ]
    with pytest.raises(ValueError, match="bytes of text storage"):
        list(adapter.encode_batch(["a" * 200], 100))
    config = build_tokenizer_config(adapter, "utf8-bytes-v1", eos_token_id=None, pad_token_id=None)
    assert resolve_dtype(config, None) == np.uint16
    with pytest.raises(RuntimeError):
        resolve_dtype(config, "uint8")
    template = ChatTemplate(adapter, TemplatingConfig(format="chat"))
    assert template.token_ids["<|im_model|>"] == 261
    options = TokenizeConfig(
        tokenizer="utf8-bytes-v1", tokenizer_backend="bytes", special_tokens=special
    )
    identity = build_run_identity(options, config, np.uint16, 1)
    identity["tokenizer_fingerprint"] = adapter.fingerprint
    builder = ShardBuilder(100, np.uint16)
    builder.add([*adapter.encode("hello"), 256])
    chunks, offsets = builder.take()
    flush_shard(
        chunks,
        offsets,
        dest=str(tmp_path),
        prefix="shards",
        rank=0,
        part_index=0,
        source_cursor=Cursor(0, 1, 1),
        run_identity=identity,
    )
    assert np.fromfile(tmp_path / "shards/part-00-00000.npy", dtype=np.uint16).tolist() == [
        104,
        101,
        108,
        108,
        111,
        256,
    ]
    assert load_resume_state(str(tmp_path), "shards", 0, identity) == (1, Cursor(0, 1, 1))
    altered = dict(identity, tokenizer_fingerprint=TokenizerConfig.bytes().build().fingerprint)
    with pytest.raises(RuntimeError, match="different settings"):
        load_resume_state(str(tmp_path), "shards", 0, altered)
