import json

import numpy as np
import pytest
from lobotomy.tokenize import tokenize_hf_stream as stream
from lobotomy.tokenize.templating import ChatTemplate, TemplatingConfig
from lobotomy.tokenize.tokenize_config import TokenizeConfig, parse_config
from tokenizers import Tokenizer, decoders, models, pre_tokenizers


@pytest.fixture
def adapter(tmp_path):
    specials = [
        "<|eos|>",
        "<|pad|>",
        "<|im_system|>",
        "<|im_human|>",
        "<|im_model|>",
        "<|im_end|>",
        "<|think|>",
        "<|think_end|>",
    ]
    vocab = {text: i for i, text in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(specials)
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|eos|>", "pad_token": "<|pad|>"})
    )
    return stream.TokenizerAdapter(str(tmp_path))


def conversation():
    return {
        "messages": [
            {"role": "system", "content": "Be precise."},
            {"role": "user", "content": "Explain <think> literally.\n"},
            {"role": "assistant", "content": " <think>\nReason.\n</think>\n\nAnswer."},
            {"role": "user", "content": "Again?"},
            {"role": "assistant", "content": "<think>More.</think>Yes."},
        ]
    }


def test_reasoning_serialization_and_opt_out(adapter):
    cfg = TemplatingConfig(format="chat", parse_reasoning_tags=True)
    template = ChatTemplate(adapter, cfg)
    ids = next(template.encode_batch([template.prepare(conversation())], 10000))
    assert adapter.decode(ids) == (
        "<|im_system|>Be precise.<|im_end|><|im_human|>Explain <think> literally.\n<|im_end|>"
        "<|im_model|> <|think|>Reason.<|think_end|>Answer.<|im_end|>"
        "<|im_human|>Again?<|im_end|><|im_model|><|think|>More.<|think_end|>Yes.<|im_end|>"
    )
    cfg.parse_reasoning_tags = False
    plain = adapter.decode(next(template.encode_batch([template.prepare(conversation())], 10000)))
    assert " <think>\nReason.\n</think>\n\nAnswer." in plain


@pytest.mark.parametrize(
    "content", ["answer", "<think>unfinished", "<think>a</think><think>b</think>"]
)
def test_invalid_reasoning(adapter, content):
    template = ChatTemplate(adapter, TemplatingConfig(format="chat", parse_reasoning_tags=True))
    with pytest.raises(ValueError, match="leading"):
        template.prepare({"messages": [{"role": "assistant", "content": content}]})


def test_nested_cli():
    cfg = parse_config(
        stream.get_parser().parse_args(
            [
                "--tokenize.dataset=test",
                "--tokenize.dest=test",
                "--tokenize.templating.format=chat",
                "--tokenize.templating.parse_reasoning_tags=True",
            ]
        )
    )
    assert cfg.templating.parse_reasoning_tags is True
    assert TokenizeConfig.from_dict(cfg.as_config_dict()) == cfg


def test_worker_roundtrip_boundaries_and_resume(adapter, tmp_path, monkeypatch):
    from lobotomy.data.composable.numpy_document_source import NumpyDocumentSourceConfig
    from lobotomy.modeling.tokenizer import TokenizerConfig

    cfg = TokenizeConfig(
        dataset="fixture",
        tokenizer=str(tmp_path),
        dest=str(tmp_path / "out"),
        prefix="chat",
        shuffle_buffer=0,
        min_doc_tokens=1,
        num_workers=1,
        templating=TemplatingConfig(format="chat", parse_reasoning_tags=True),
    )
    monkeypatch.setattr(
        stream, "load_streaming_dataset", lambda opts: [conversation(), conversation()]
    )
    monkeypatch.setattr(stream, "shard_dataset", lambda ds, *args: ds)
    stream.run_worker(0, 1, cfg)
    shard = next((tmp_path / "out/chat").glob("*.npy"))
    ids = np.memmap(shard, mode="r", dtype=np.uint16)
    assert adapter.token_to_id("<|eos|>") not in ids
    tokenizer = TokenizerConfig(
        vocab_size=adapter.vocab_size,
        eos_token_id=adapter.token_to_id("<|im_end|>"),
        pad_token_id=adapter.token_to_id("<|pad|>"),
    )
    sources = NumpyDocumentSourceConfig(
        source_paths=[str(shard)], tokenizer=tokenizer, use_array_if_local=False
    ).build(tmp_path / "work")
    assert list(sources[0].get_document_offsets()) == [
        (0, len(ids) // 2),
        (len(ids) // 2, len(ids)),
    ]
    loaded = sources[0].get_token_range(0, len(ids) // 2)
    assert "label_mask" not in loaded
    assert adapter.decode(loaded["input_ids"]).count("<|im_end|>") == 5
    from lobotomy.data.composable import PackingInstanceSource

    packed = PackingInstanceSource(
        *sources,
        sequence_length=len(ids),
        work_dir=tmp_path / "packed",
        tokenizer=tokenizer,
    )
    assert len(packed) == 1
    assert list(packed[0]["input_ids"]) == list(ids)
    assert all(packed[0].get("label_mask", [True] * len(ids)))
    marker = json.loads(shard.with_suffix(".json").read_text())
    identity = stream.build_run_identity(cfg, tokenizer, np.uint16, 1)
    identity = {key: marker[key] for key in identity}
    identity["tokenizer_fingerprint"] = "changed"
    with pytest.raises(RuntimeError, match="incompatible"):
        stream.load_resume_state(cfg.dest, cfg.prefix, 0, identity)


@pytest.mark.parametrize(
    "messages",
    [[], [{"role": "tool", "content": "result"}], [{"role": "user", "content": None}]],
)
def test_invalid_messages(adapter, messages):
    template = ChatTemplate(adapter, TemplatingConfig(format="chat"))
    with pytest.raises((TypeError, ValueError)):
        template.prepare({"messages": messages})


def test_missing_control_token_and_fingerprint(adapter):
    original = adapter.fingerprint
    adapter._tok.add_special_tokens(["<|new_token|>"])
    assert adapter.fingerprint != original
    adapter.token_to_id = lambda token: None
    with pytest.raises(ValueError, match="single token"):
        ChatTemplate(adapter, TemplatingConfig(format="chat"))


def test_chat_parquet_projection(tmp_path, monkeypatch):
    import datasets
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets.packaged_modules.parquet.parquet import Parquet

    row = conversation()
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([{**row, "unused": "metadata"}]), path)
    builder = Parquet(cache_dir=str(tmp_path / "cache"), data_files={"train": [str(path)]})
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda *args, **kwargs: builder)
    cfg = TokenizeConfig(dataset="fixture", templating=TemplatingConfig(format="chat"))
    assert list(stream.load_streaming_dataset(cfg)) == [row]
    assert builder.config.columns == ["messages"]


def test_chat_length_limit_counts_control_tokens(adapter, tmp_path, monkeypatch):
    cfg = TokenizeConfig(
        dataset="fixture",
        tokenizer=str(tmp_path),
        dest=str(tmp_path / "out"),
        prefix="chat",
        shuffle_buffer=0,
        min_doc_tokens=1,
        max_doc_tokens=2,
        templating=TemplatingConfig(format="chat"),
    )
    monkeypatch.setattr(
        stream,
        "load_streaming_dataset",
        lambda opts: [
            {"messages": [{"role": "assistant", "content": "A"}]},
            {"messages": [{"role": "assistant", "content": ""}]},
        ],
    )
    monkeypatch.setattr(stream, "shard_dataset", lambda ds, *args: ds)
    counters, _ = stream.run_worker(0, 1, cfg)
    assert counters["skipped_long"] == 1
    assert counters["docs_written"] == 1
    shard = next((tmp_path / "out/chat").glob("*.npy"))
    assert adapter.decode(np.memmap(shard, mode="r", dtype=np.uint16)) == "<|im_model|><|im_end|>"
