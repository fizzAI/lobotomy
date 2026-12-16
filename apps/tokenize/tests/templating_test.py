import json

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from lobotomy.tokenize import tokenize_hf_stream as stream
from lobotomy.tokenize.parquet_source import Cursor
from lobotomy.tokenize.templating import ChatTemplate, TemplatingConfig
from lobotomy.tokenize.tokenize_config import TokenizeConfig, parse_config


class FakeSource:
    """Stand-in for :class:`~lobotomy.tokenize.parquet_source.ParquetSource`."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.order = [0]
        self.columns = ["messages"]

    def iter_rows(self, start=None):
        begin = 0 if start is None else start.stream_row
        for index in range(begin, len(self.rows)):
            yield Cursor(0, index + 1, index + 1), self.rows[index]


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
        *ChatTemplate.tool_tokens,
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


def test_reasoning_field_serialization(adapter):
    template = ChatTemplate(adapter, TemplatingConfig(format="chat", reasoning_field="thinking"))
    parts = template.prepare(
        {
            "messages": [
                {"role": "user", "content": "Why?"},
                {"role": "assistant", "content": "Answer.", "thinking": "Reason.\n"},
                {"role": "user", "content": "Again?"},
                {"role": "assistant", "content": "Yes.", "thinking": None},
            ]
        }
    )
    assert adapter.decode(next(template.encode_batch([parts], 10000))) == (
        "<|im_human|>Why?<|im_end|>"
        "<|im_model|><|think|>Reason.\n<|think_end|>Answer.<|im_end|>"
        "<|im_human|>Again?<|im_end|>"
        "<|im_model|>Yes.<|im_end|>"
    )


def test_reasoning_field_with_tool_call(adapter):
    template = ChatTemplate(adapter, TemplatingConfig(format="chat", reasoning_field="thinking"))
    parts = template.prepare(
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "thinking": "Need weather.",
                    "function_calls": 'weather.forecast(city="Paris")',
                }
            ]
        }
    )
    output = adapter.decode(next(template.encode_batch([parts], 100000)))
    assert output.startswith("<|im_model|><|think|>Need weather.<|think_end|><|tool_call|>")


@pytest.mark.parametrize(
    ("message", "error"),
    [
        ({"role": "user", "content": "Hi", "thinking": "Leak."}, ValueError),
        ({"role": "assistant", "content": "Hi", "thinking": ["Leak."]}, TypeError),
    ],
)
def test_invalid_reasoning_field(adapter, message, error):
    template = ChatTemplate(adapter, TemplatingConfig(format="chat", reasoning_field="thinking"))
    with pytest.raises(error):
        template.prepare({"messages": [message]})


def test_reasoning_field_config(adapter):
    with pytest.raises(ValueError, match="not both"):
        ChatTemplate(
            adapter,
            TemplatingConfig(format="chat", parse_reasoning_tags=True, reasoning_field="thinking"),
        )
    with pytest.raises(ValueError, match="format=chat"):
        parse_config(
            stream.get_parser().parse_args(
                [
                    "--tokenize.dataset=test",
                    "--tokenize.dest=test",
                    "--tokenize.templating.reasoning_field=reasoning_content",
                ]
            )
        )
    cfg = parse_config(
        stream.get_parser().parse_args(
            [
                "--tokenize.dataset=test",
                "--tokenize.dest=test",
                "--tokenize.templating.format=chat",
                "--tokenize.templating.reasoning_field=reasoning_content",
            ]
        )
    )
    assert cfg.templating.reasoning_field == "reasoning_content"
    assert TokenizeConfig.from_dict(cfg.as_config_dict()) == cfg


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
        min_doc_tokens=1,
        num_workers=1,
        templating=TemplatingConfig(format="chat", parse_reasoning_tags=True),
    )
    monkeypatch.setattr(
        stream,
        "open_source",
        lambda *args: FakeSource([conversation(), conversation()]),
    )
    stream.run_worker(0, 1, cfg, stream.WorkerInput(files=["fixture"]))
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
    [[], [{"role": "unknown", "content": "result"}], [{"role": "user", "content": None}]],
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


def test_chat_parquet_projection(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    row = conversation()
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([{**row, "unused": "metadata"}]), path)
    cfg = TokenizeConfig(
        dataset=str(path), split="train", templating=TemplatingConfig(format="chat")
    )
    files = stream.parquet_source.discover_files(cfg)
    source = stream.open_source(cfg, files, 0, 1)
    assert source.columns == ["messages"]
    assert [row for _, row in source.iter_rows()] == [conversation()]


def test_chat_length_limit_counts_control_tokens(adapter, tmp_path, monkeypatch):
    cfg = TokenizeConfig(
        dataset="fixture",
        tokenizer=str(tmp_path),
        dest=str(tmp_path / "out"),
        prefix="chat",
        min_doc_tokens=1,
        max_doc_tokens=2,
        templating=TemplatingConfig(format="chat"),
    )
    monkeypatch.setattr(
        stream,
        "open_source",
        lambda *args: FakeSource(
            [
                {"messages": [{"role": "assistant", "content": "A"}]},
                {"messages": [{"role": "assistant", "content": ""}]},
            ]
        ),
    )
    counters, _ = stream.run_worker(0, 1, cfg, stream.WorkerInput(files=["fixture"]))
    assert counters["skipped_long"] == 1
    assert counters["docs_written"] == 1
    shard = next((tmp_path / "out/chat").glob("*.npy"))
    assert adapter.decode(np.memmap(shard, mode="r", dtype=np.uint16)) == "<|im_model|><|im_end|>"


def tool_conversation():
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Function signatures are within <functions></functions> XML tags. "
                    "Output calls within <function_calls></function_calls> XML tags."
                ),
                "functions": json.dumps(
                    [
                        {
                            "type": "function",
                            "function": {
                                "name": "weather.forecast",
                                "description": "Forecast weather.",
                                "parameters": {
                                    "type": "object",
                                    "required": ["city"],
                                    "additionalProperties": False,
                                    "properties": {
                                        "city": {
                                            "type": "string",
                                            "description": "City name.",
                                            "examples": ["Paris"],
                                            "default": "London",
                                        },
                                        "days": {"type": "integer", "minimum": 1, "default": 3},
                                    },
                                },
                            },
                        }
                    ]
                ),
            },
            {"role": "user", "content": "Compare Paris and Madrid."},
            {
                "role": "assistant",
                "content": None,
                "function_calls": (
                    'weather.forecast(city="Paris", days=5)\n'
                    'weather.forecast(city="Madrid", days=5)'
                ),
            },
            {"role": "environment", "content": '{"temperature": 20}\n{"temperature": 25}'},
            {"role": "assistant", "content": "Madrid is warmer."},
        ]
    }


def test_tool_serialization(adapter):
    template = ChatTemplate(adapter, TemplatingConfig(format="chat"))
    parts = template.prepare(tool_conversation())
    ids = next(template.encode_batch([parts], 100000))
    output = adapter.decode(ids)
    system, rest = output.split("<|im_end|>", 1)
    assert "XML tags" not in system
    assert "<functions>" not in system
    assert "<|tool_argument_type|>string<|tool_argument_type_end|>" in system
    assert "<|tool_argument_type|>integer<|tool_argument_type_end|>" in system
    for text in [
        "required",
        "additionalProperties",
        "false",
        "minimum",
        "default",
        "London",
        "Forecast weather.",
    ]:
        assert text in system
    assert "<|tool_argument_example|>" in system
    assert "<|tool_argument_type|>" not in rest
    assert "<|tool_argument_example|>" not in rest
    expected_call = (
        "<|tool_call|><|tool_name|>weather.forecast<|tool_name_end|><|tool_arguments|>"
        "<|tool_argument|><|tool_argument_name|>city<|tool_argument_name_end|>"
        "<|tool_argument_value|>Paris<|tool_argument_value_end|><|tool_argument_end|>"
        "<|tool_argument|><|tool_argument_name|>days<|tool_argument_name_end|>"
        "<|tool_argument_value|>5<|tool_argument_value_end|><|tool_argument_end|><|tool_call_end|>"
    )
    assert expected_call + expected_call.replace("Paris", "Madrid") in rest
    assert '<|im_tool_response|>{"temperature": 20}\n{"temperature": 25}<|im_end|>' in rest
    assert output.endswith("<|im_model|>Madrid is warmer.<|im_end|>")
    assert "<|eos|>" not in output
    assert "<|bos|>" not in output


def test_nested_call_values_and_scalar_types(adapter):
    from lobotomy.tokenize.templating import parse_function_calls

    call = (
        "api.run(options={'enabled': true, 'items': [None, -2, 1.5, 'café']}, "
        "empty={}, flags=[], label='false')"
    )
    assert parse_function_calls(call) == [
        (
            "api.run",
            {
                "options": {"enabled": True, "items": [None, -2, 1.5, "café"]},
                "empty": {},
                "flags": [],
                "label": "false",
            },
        )
    ]
    template = ChatTemplate(adapter, TemplatingConfig(format="chat"))
    parts = template.prepare(
        {"messages": [{"role": "assistant", "content": "Calling now.", "function_calls": call}]}
    )
    output = adapter.decode(next(template.encode_batch([parts], 100000)))
    assert output.startswith("<|im_model|>Calling now.<|tool_call|>")
    assert "<|tool_argument_type|>" not in output
    assert "{'" not in output
    assert "[None" not in output
    assert (
        "<|tool_argument_name|>items<|tool_argument_name_end|><|tool_argument_value|><|tool_argument|><|tool_argument_name|>0<|tool_argument_name_end|><|tool_argument_value|>null"
        in output
    )
    assert "café<|tool_argument_value_end|>" in output
    assert (
        "<|tool_argument_name|>empty<|tool_argument_name_end|><|tool_argument_value|><|tool_argument_value_end|>"
        in output
    )


@pytest.mark.parametrize(
    "call",
    [
        "x = 1",
        "run(1)",
        "run(**kwargs)",
        "run(x=1, x=2)",
        "run(x=side_effect())",
        "run(x=[i for i in range(3)])",
        "run(x={1: 2})",
        "run(x={1, 2})",
        'run(x=float("inf"))',
        "factory().run()",
        "run(",
    ],
)
def test_rejects_unsupported_call_expressions(call):
    from lobotomy.tokenize.templating import parse_function_calls

    with pytest.raises((ValueError, TypeError)):
        parse_function_calls(call)


def test_missing_tool_response_token_does_not_break_plain_chat(adapter):
    lookup = adapter.token_to_id
    adapter.token_to_id = lambda token: None if token == "<|im_tool_response|>" else lookup(token)
    template = ChatTemplate(adapter, TemplatingConfig(format="chat"))
    template.prepare(conversation())
    with pytest.raises(ValueError, match="im_tool_response"):
        template.prepare(tool_conversation())


def test_tool_rows_stream_and_write_without_masks(adapter, tmp_path):
    import gzip

    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [tool_conversation(), conversation()]
    path = tmp_path / "tools.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    cfg = TokenizeConfig(
        dataset=str(path),
        split="train",
        tokenizer=str(tmp_path),
        dest=str(tmp_path / "out"),
        prefix="chat",
        min_doc_tokens=1,
        templating=TemplatingConfig(format="chat"),
    )
    work = stream.WorkerInput(files=stream.parquet_source.discover_files(cfg))
    counters, _ = stream.run_worker(0, 1, cfg, work)
    assert counters["docs_written"] == 2
    shard = next((tmp_path / "out/chat").glob("*.npy"))
    ids = np.memmap(shard, mode="r", dtype=np.uint16)
    with gzip.open(shard.with_suffix(".csv.gz"), "rt") as f:
        offsets = [tuple(map(int, line.split(","))) for line in f]
    assert len(offsets) == 2
    first = adapter.decode(ids[slice(*offsets[0])])
    assert "<|im_tool_response|>" in first
    assert first.count("<|im_end|>") == len(rows[0]["messages"])
    assert "Madrid is warmer." in first
    assert not list(shard.parent.glob("*mask*"))


def test_invalid_rows_and_interrupted_batch_resume(adapter, tmp_path, monkeypatch):
    from dataclasses import replace

    def row(text):
        return {"messages": [{"role": "assistant", "content": text}]}

    rows = [row("A"), row(None), row("B"), row("C"), row(None), row("D")]
    source = FakeSource(rows)
    monkeypatch.setattr(stream, "open_source", lambda *args: source)
    work = stream.WorkerInput(files=["fixture"])
    cfg = TokenizeConfig(
        dataset="fixture",
        tokenizer=str(tmp_path),
        dest=str(tmp_path / "interrupted"),
        prefix="chat",
        min_doc_tokens=1,
        shard_tokens=3,
        encode_batch_size=4,
        templating=TemplatingConfig(format="chat"),
    )
    publish = stream.flush_shard

    def interrupt_second_shard(*args, **kwargs):
        if kwargs["part_index"] == 1:
            raise OSError("upload interrupted")
        return publish(*args, **kwargs)

    monkeypatch.setattr(stream, "flush_shard", interrupt_second_shard)
    with pytest.raises(OSError, match="upload interrupted"):
        stream.run_worker(0, 1, cfg, work)
    marker = json.loads((tmp_path / "interrupted/chat/part-00-00000.json").read_text())
    assert marker["source_cursor"] == {"file_index": 0, "row_offset": 1, "stream_row": 1}
    monkeypatch.setattr(stream, "flush_shard", publish)
    counters, _ = stream.run_worker(0, 1, cfg, work)
    assert counters["skipped_invalid"] == 2
    assert counters["docs_written"] == 3
    baseline = replace(cfg, dest=str(tmp_path / "baseline"))
    baseline_counters, _ = stream.run_worker(0, 1, baseline, work)
    assert baseline_counters["skipped_invalid"] == 2
    actual = sorted((tmp_path / "interrupted/chat").glob("*.npy"))
    expected = sorted((tmp_path / "baseline/chat").glob("*.npy"))
    assert len(actual) == len(expected) == 4
    assert [p.read_bytes() for p in actual] == [p.read_bytes() for p in expected]
    assert [
        json.loads(p.with_suffix(".json").read_text())["source_cursor"]["stream_row"]
        for p in actual
    ] == [
        1,
        3,
        4,
        6,
    ]
    assert stream.run_worker(0, 1, cfg, work)[0]["docs_written"] == 0


def test_missing_token_is_still_fatal_in_worker(adapter, tmp_path, monkeypatch):
    from lobotomy.tokenize.templating import MissingTemplateTokenError

    lookup = adapter.token_to_id
    adapter.token_to_id = lambda token: None if token == "<|im_tool_response|>" else lookup(token)
    monkeypatch.setattr(stream, "TokenizerAdapter", lambda identifier: adapter)
    monkeypatch.setattr(stream, "open_source", lambda *args: FakeSource([tool_conversation()]))
    cfg = TokenizeConfig(
        dataset="fixture",
        tokenizer=str(tmp_path),
        dest=str(tmp_path / "out"),
        prefix="chat",
        templating=TemplatingConfig(format="chat"),
    )
    with pytest.raises(MissingTemplateTokenError, match="im_tool_response"):
        stream.run_worker(0, 1, cfg, stream.WorkerInput(files=["fixture"]))
