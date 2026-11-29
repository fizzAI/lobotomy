"""Tests for publishing locally staged token shards."""

import pytest

from lobotomy.tokenize import tokenize_hf_stream as tokenize


def test_local_publish_streams_without_reading_entire_shard(tmp_path, monkeypatch):
    """Local publication should avoid a shard-sized Python bytes allocation."""
    source = tmp_path / "staged.npy"
    destination = tmp_path / "output" / "shard.npy"
    source.write_bytes(b"tokens")

    def reject_read_bytes(path):
        raise AssertionError("Whole-file reads should not be used for publication")

    monkeypatch.setattr(type(source), "read_bytes", reject_read_bytes)
    tokenize._publish(source, str(destination))
    with destination.open("rb") as f:
        assert f.read() == b"tokens"
    assert list(destination.parent.iterdir()) == [destination]


def test_local_publish_failure_preserves_previous_shard(tmp_path, monkeypatch):
    """A failed copy must preserve the destination and remove its staging file."""
    source = tmp_path / "staged.npy"
    destination = tmp_path / "output" / "shard.npy"
    source.write_bytes(b"new")
    destination.parent.mkdir()
    destination.write_bytes(b"original")

    def fail_copy(source, target):
        from pathlib import Path

        Path(target).write_bytes(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(tokenize.shutil, "copyfile", fail_copy)
    with pytest.raises(OSError, match="interrupted"):
        tokenize._publish(source, str(destination))
    assert destination.read_bytes() == b"original"
    assert list(destination.parent.iterdir()) == [destination]


def test_bucket_uploader_publishes_data_before_markers(tmp_path, monkeypatch):
    """A failed data batch must never publish completion markers."""
    from unittest.mock import Mock

    uploader = tokenize.HfBucketBatchUploader(None, None, "hf://buckets/test/data/train", 1, 8)
    data = tmp_path / "shard.npy"
    marker = tmp_path / "shard.json"
    data.write_bytes(b"data")
    marker.write_text("{}")
    upload = Mock(side_effect=OSError("failed data batch"))
    monkeypatch.setattr(tokenize._hf_bucket, "upload_files", upload)
    messages = [{"files": [(str(data), "shard.npy", False), (str(marker), "shard.json", True)]}]
    with pytest.raises(OSError, match="failed data batch"):
        uploader._upload_batch(messages)
    upload.assert_called_once_with(uploader.dest, [(data, "shard.npy")])
    assert data.exists()
    assert marker.exists()
    upload.reset_mock(side_effect=True)
    uploader._upload_batch(messages)
    assert upload.call_args_list[0].args[1] == [(data, "shard.npy")]
    assert upload.call_args_list[1].args[1] == [(marker, "shard.json")]
    assert not data.exists()
    assert not marker.exists()


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_worker_pool_failure_stops_running_workers(failure):
    """Errors and interrupts must stop workers even when they are blocked in a stream."""
    import os
    import time

    captured: dict = {}

    def occupy_and_fail(pool):
        pool.submit(os.getpid).result(timeout=10)
        captured["blocked"] = pool.submit(time.sleep, 30)
        captured["processes"] = list(pool._processes.values())
        raise failure("stop")

    started = time.monotonic()
    with pytest.raises(failure), tokenize._worker_pool(1) as pool:
        occupy_and_fail(pool)
    assert time.monotonic() - started < 15
    assert all(not process.is_alive() for process in captured["processes"])
    assert captured["blocked"].done()


def test_worker_pool_sigterm_stops_other_workers():
    """A terminated worker must break the pool without waiting for other stream readers."""
    import os
    import signal
    import time

    def terminate_worker(pool):
        pid = pool.submit(os.getpid).result(timeout=10)
        blocked = pool.submit(time.sleep, 30)
        os.kill(pid, signal.SIGTERM)
        blocked.result(timeout=10)

    with (
        pytest.raises(tokenize.cf.process.BrokenProcessPool),
        tokenize._worker_pool(2) as pool,
    ):
        terminate_worker(pool)


@pytest.mark.parametrize(
    ("name", "value"),
    [("memory.events", "oom 3\noom_kill 1\n"), ("memory/memory.failcnt", "5\n")],
)
def test_container_diagnostics_reads_available_counters(tmp_path, name, value):
    """Read v1 and v2 counters while tolerating absent controller files."""
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)
    result = tokenize._container_diagnostics(tmp_path)
    assert result[name] == value.strip().replace("\n", "; ")
    assert "memory.max" not in result


def test_worker_failure_reports_baseline_and_resume_constraint(monkeypatch):
    """Old OOM events must remain distinguishable from events during this run."""
    monkeypatch.setattr(tokenize, "_container_diagnostics", lambda: {"memory.events": "oom_kill 4"})
    message = tokenize._worker_failure_message(
        RuntimeError("worker died"), {"memory.events": "oom_kill 3"}
    )
    assert "before=oom_kill 3 | after=oom_kill 4" in message
    assert "NEW" in message
    assert "--tokenize.prefix" in message
    assert "does not identify the killed process" in message


@pytest.mark.parametrize("dtype", ["uint16", "uint32"])
def test_compact_shards_preserve_documents_and_reset(dtype):
    """Documents may cross storage blocks without changing bytes or offsets."""
    import numpy as np

    builder = tokenize.ShardBuilder(10, dtype)
    docs = [[1, 2, 3], list(range(15)), [42]]
    for doc in docs:
        builder.add(doc)
    assert builder.num_docs == 3
    assert builder.full()
    chunks, offsets = builder.take()
    expected = np.asarray([token for doc in docs for token in doc], dtype=dtype)
    assert b"".join(chunk.tobytes() for chunk in chunks) == expected.tobytes()
    assert offsets.tolist() == [[0, 3], [3, 18], [18, 19]]
    builder.add([8, 9])
    next_chunks, next_offsets = builder.take()
    assert next_offsets.tolist() == [[0, 2]]
    assert np.concatenate(next_chunks).tolist() == [8, 9]
    assert offsets.tolist() == [[0, 3], [3, 18], [18, 19]]
    assert builder.num_docs == builder.num_tokens == 0


def test_short_documents_use_packed_storage():
    """Tiny documents must not allocate a numpy array and Python tuple each."""
    builder = tokenize.ShardBuilder(100_000, "uint16")
    for _ in range(10_000):
        builder.add([1, 2, 3, 4, 5])
    assert len(builder.chunks) == 1
    assert len(builder.offsets) * builder.offsets.itemsize == 10_000 * 16


def test_tokenizer_microbatches_preserve_ids_and_bound_input():
    """Real tokenization must match the original batch regardless of microbatch size."""
    import sys
    from unittest.mock import Mock

    from tokenizers import Tokenizer, models, pre_tokenizers

    native = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    native.pre_tokenizer = pre_tokenizers.Whitespace()
    texts = ["hello world", "world", "hello", "unknown", ""]
    adapter = tokenize.TokenizerAdapter.__new__(tokenize.TokenizerAdapter)
    adapter._tok = Mock(wraps=native)
    budget = 120
    assert list(adapter.encode_batch(texts, budget)) == [
        enc.ids for enc in native.encode_batch(texts, add_special_tokens=False)
    ]
    assert adapter._tok.encode_batch.call_count > 1
    for call in adapter._tok.encode_batch.call_args_list:
        assert sum(sys.getsizeof(text) for text in call.args[0]) <= budget
    with pytest.raises(ValueError, match=r"--tokenize\.encode_batch_bytes"):
        list(adapter.encode_batch(["x" * 1000], budget))
    assert list(adapter.encode_batch([], budget)) == []


def test_worker_compact_storage_preserves_shards_and_samples(tmp_path, monkeypatch):
    """Exercise filtering, multiple flushes, samples, and final publication together."""
    import gzip
    import json

    import numpy as np

    class Adapter:
        fingerprint = "fixture"
        vocab_size = 100

        def __init__(self, identifier):
            pass

        def encode_batch(self, texts, max_bytes):
            for text in texts:
                yield [int(text)] * int(text)

        def decode(self, ids):
            return str(ids)

    opts = tokenize.finalize_opts(
        tokenize.parse_config(
            tokenize.get_parser().parse_args(
                [
                    "--tokenize.dataset=fake",
                    f"--tokenize.dest={tmp_path}",
                    "--tokenize.prefix=test/data",
                    "--tokenize.shard_tokens=1000",
                    "--tokenize.max_doc_tokens=900",
                    "--tokenize.shuffle_buffer=0",
                    "--tokenize.encode_batch_size=3",
                ]
            )
        )
    )
    opts.shard_mode = "file"
    monkeypatch.setattr(tokenize, "TokenizerAdapter", Adapter)
    monkeypatch.setattr(
        tokenize,
        "build_tokenizer_config",
        lambda *args, **kwargs: tokenize.TokenizerConfig(
            vocab_size=1000, eos_token_id=0, pad_token_id=0
        ),
    )
    monkeypatch.setattr(
        tokenize,
        "load_streaming_dataset",
        lambda opts: [{"text": text} for text in ["600", "600", "2", "901", "500"]],
    )
    counters, stats = tokenize.run_worker(0, 1, opts)
    assert counters["skipped_short"] == counters["skipped_long"] == 1
    assert counters["shards_written"] == 2
    for index, docs in enumerate([[[600] * 600 + [0]] * 2, [[500] * 500 + [0]]]):
        stem = tmp_path / "test/data" / f"part-00-{index:05d}"
        assert np.fromfile(str(stem) + ".npy", dtype="uint16").tolist() == [
            token for doc in docs for token in doc
        ]
        marker = json.loads(stem.with_suffix(".json").read_text())
        assert marker["sample_ids"] == docs[0]
        with gzip.open(str(stem) + ".csv.gz", "rt") as f:
            assert f.read() == ("0,601\n601,1202\n" if index == 0 else "0,501\n")
    assert stats[0]["rows_consumed"] == 2
    assert stats[1]["rows_consumed"] == 5


@pytest.mark.parametrize("file_format", ["parquet", "json"])
def test_stream_reader_projects_columns_and_preserves_rows(tmp_path, monkeypatch, file_format):
    """Real readers retain row order; only Parquet gets reader-specific configuration."""
    import json
    from types import SimpleNamespace

    import datasets
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets.packaged_modules.json.json import Json
    from datasets.packaged_modules.parquet.parquet import Parquet

    rows = [{"text": f"document {i}", "metadata": "x" * 1000} for i in range(20)]
    path = tmp_path / f"train.{file_format}"
    if file_format == "parquet":
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=20)
        builder_type = Parquet
    else:
        path.write_text("\n".join(json.dumps(row) for row in rows))
        builder_type = Json
    builder = builder_type(cache_dir=str(tmp_path / "cache"), data_files={"train": [str(path)]})
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda *args, **kwargs: builder)
    opts = SimpleNamespace(
        templating=tokenize.TokenizeConfig().templating,
        dataset="local",
        dataset_config=None,
        trust_remote_code=False,
        split="train",
        text_fields=["text"],
        parquet_batch_size=3,
    )
    ds = tokenize.load_streaming_dataset(opts)
    assert list(ds) == [{"text": row["text"]} for row in rows]
    if file_format == "parquet":
        # Inspect actual generated Arrow tables, not just the requested configuration.
        tables = list(builder._generate_tables([str(path)], row_groups_list=[None]))
        assert max(len(table) for _, table in tables) <= 3
        assert all(table.column_names == ["text"] for _, table in tables)
        # Reader batching must not change seeded shuffle order or resume skipping.
        expected = list(ds.shuffle(seed=42, buffer_size=5).skip(7))
        builder.config.batch_size = 9
        other = builder.as_streaming_dataset(split="train").with_format(None)
        assert list(other.shuffle(seed=42, buffer_size=5).skip(7)) == expected


def test_dotted_tokenizer_config_and_serialization():
    import pickle

    from lobotomy.tokenize.tokenize_config import TokenizeConfig

    args = tokenize.get_parser().parse_args(
        [
            "--tokenize.dataset=test",
            "--tokenize.dest=/tmp/test",
            "--tokenize.store_sample=false",
            "--tokenize.text_fields=[title,text]",
            "--tokenize.num_workers=2",
        ]
    )
    cfg = tokenize.finalize_opts(tokenize.parse_config(args))
    assert cfg.text_fields == ["title", "text"]
    assert not cfg.store_sample
    assert pickle.loads(pickle.dumps(cfg)) == cfg  # noqa: S301
    assert TokenizeConfig.from_dict(cfg.as_config_dict()) == cfg


def test_tokenizer_dry_run_does_not_access_data(monkeypatch):
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tokenize",
            "--tokenize.dataset=test",
            "--tokenize.dest=/tmp/test",
            "--dry-run",
        ],
    )
    monkeypatch.setattr(
        tokenize, "load_streaming_dataset", lambda *a: pytest.fail("dataset access")
    )
    monkeypatch.setattr(tokenize, "_list_shard_dir", lambda *a: pytest.fail("destination access"))
    monkeypatch.setattr(tokenize, "TokenizerAdapter", lambda *a: pytest.fail("tokenizer load"))
    tokenize.main()


@pytest.mark.parametrize(
    "arg",
    ["--tokenize.typo=1", "--tokenize.num_workers=nope", "--tokenize.shard_mode=row"],
)
def test_tokenizer_invalid_fields(arg):
    from lobotomy.config.exceptions import OLMoConfigurationError

    with pytest.raises((ValueError, OLMoConfigurationError)):
        tokenize.parse_config(
            tokenize.get_parser().parse_args(
                ["--tokenize.dataset=test", "--tokenize.dest=/tmp/test", arg]
            )
        )


@pytest.fixture
def tiktoken_export(tmp_path):
    import base64
    import json

    from tokenizers import (
        AddedToken,
        Regex,
        Tokenizer,
        decoders,
        models,
        pre_tokenizers,
    )

    alphabet = {}
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = 256
    for value in range(256):
        if value in visible:
            alphabet[value] = chr(value)
        else:
            alphabet[value] = chr(extra)
            extra += 1
    native = Tokenizer(
        models.BPE({**{alphabet[i]: i for i in range(256)}, "ab": 256}, [("a", "b")])
    )
    native.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\p{L}+|\p{N}|[^\p{L}\p{N}]+"), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    native.decoder = decoders.ByteLevel()
    native.add_special_tokens(
        [
            AddedToken(token, special=True, normalized=False)
            for token in ("<|bos|>", "<|eos|>", "<|pad|>")
        ]
    )
    native.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|bos|>", "eos_token": "<|eos|>", "pad_token": "<|pad|>"})
    )
    (tmp_path / "tiktoken").mkdir()
    (tmp_path / "tiktoken/tokenizer.model").write_text(
        "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256))
        + f"{base64.b64encode(b'ab').decode()} 256\n"
    )
    return tmp_path, native


def test_tiktoken_parity_and_batch_limits(tiktoken_export):
    path, native = tiktoken_export
    adapter = tokenize.TiktokenAdapter(str(path))
    texts = [
        "",
        "Hello 123! ababab",
        "中文 café e\u0301 👩🏽‍💻",
        "\t \r\n",
        "<|bos|>hi<|eos|><|pad|>",
    ]
    expected = [item.ids for item in native.encode_batch(texts, add_special_tokens=False)]
    assert list(adapter.encode_batch(texts, 200)) == expected
    assert [adapter.decode(ids) for ids in expected] == texts
    assert list(adapter.encode_batch([])) == []
    with pytest.raises(ValueError, match="encode_batch_bytes"):
        list(adapter.encode_batch(["x" * 1000], 200))
    config = tokenize.build_tokenizer_config(
        adapter, str(path), eos_token_id=None, pad_token_id=None
    )
    assert config.eos_token_id == adapter.guess_eos_token_id() == 258
    assert config.pad_token_id == 259
    assert config.vocab_size == 260


def test_tiktoken_rejects_normalization(tiktoken_export):
    import json

    path, _ = tiktoken_export
    metadata_path = path / "tokenizer.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["normalizer"] = {"type": "Lowercase"}
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Rambley-style"):
        tokenize.TiktokenAdapter(str(path))


def test_tiktoken_worker_shards_and_resume(tiktoken_export, monkeypatch):
    import json

    import numpy as np

    path, native = tiktoken_export
    texts = ["Hello 123", "中文 café", "<|bos|>text<|eos|>"]
    opts = tokenize.finalize_opts(
        tokenize.parse_config(
            tokenize.get_parser().parse_args(
                [
                    "--tokenize.dataset=fake",
                    f"--tokenize.dest={path / 'out'}",
                    f"--tokenize.tokenizer={path}",
                    "--tokenize.tokenizer_backend=tiktoken",
                    "--tokenize.prefix=test/data",
                    "--tokenize.shard_tokens=1000",
                    "--tokenize.max_doc_tokens=900",
                    "--tokenize.shuffle_buffer=0",
                ]
            )
        )
    )
    opts.shard_mode = "file"
    from datasets import IterableDataset

    monkeypatch.setattr(
        tokenize,
        "load_streaming_dataset",
        lambda opts: IterableDataset.from_generator(lambda: ({"text": t} for t in texts)),
    )
    tokenize.run_worker(0, 1, opts)
    stem = path / "out/test/data/part-00-00000"
    expected = [
        token
        for text in texts
        for token in [*native.encode(text, add_special_tokens=False).ids, 258]
    ]
    assert np.fromfile(str(stem) + ".npy", dtype="uint16").tolist() == expected
    marker = json.loads(stem.with_suffix(".json").read_text())
    assert marker["tokenizer_backend"] == "tiktoken"
    counters, _ = tokenize.run_worker(0, 1, opts)
    assert counters["shards_written"] == 0
    opts.tokenizer_backend = "tokenizers"
    with pytest.raises(RuntimeError, match="tokenizer_backend"):
        tokenize.run_worker(0, 1, opts)
    opts.tokenizer_backend = "tiktoken"
    metadata = path / "tokenizer.json"
    metadata.write_text(metadata.read_text() + "\n")
    with pytest.raises(RuntimeError, match="tokenizer_fingerprint"):
        tokenize.run_worker(0, 1, opts)
