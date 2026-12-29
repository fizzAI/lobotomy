import io
import json

import numpy as np
import pytest
from PIL import Image

from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.tokenize import image_tokenizer as image_mod
from lobotomy.tokenize import tokenize_hf_stream as stream
from lobotomy.tokenize.parquet_source import Cursor
from lobotomy.tokenize.tokenize_config import TokenizeConfig, parse_config


class FakeSource:
    """Stand-in for :class:`~lobotomy.tokenize.parquet_source.ParquetSource`."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.order = [0]
        self.columns = ["caption", "image"]

    def iter_rows(self, start=None):
        begin = 0 if start is None else start.stream_row
        for index in range(begin, len(self.rows)):
            yield Cursor(0, index + 1, index + 1), self.rows[index]


def test_preprocess_image_resizes_centers_and_normalizes():
    tensor = image_mod.preprocess_image(Image.new("RGB", (300, 200), (255, 128, 0)))
    assert tensor.shape == (3, 256, 256)
    assert tensor.dtype.is_floating_point
    expected = np.asarray([1.0, 128 / 127.5 - 1.0, -1.0], dtype=np.float32)
    actual = tensor.mean(dim=(1, 2)).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    rgba = Image.new("RGBA", (40, 60), (10, 20, 30, 0))
    assert image_mod.preprocess_image(rgba).shape == (3, 256, 256)


def test_read_image_supports_paths_bytes_hf_dicts_and_urls(tmp_path, monkeypatch):
    image = Image.new("RGB", (12, 8), (1, 2, 3))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    payload = buffer.getvalue()
    path = tmp_path / "image.png"
    path.write_bytes(payload)

    for value in (
        image,
        payload,
        {"bytes": payload, "path": None},
        {"bytes": None, "path": str(path)},
        str(path),
    ):
        loaded = image_mod.read_image(value)
        assert loaded.size == (12, 8)
        assert loaded.getpixel((0, 0))[:3] == (1, 2, 3)

    class Response:
        content = payload

        def raise_for_status(self):
            return None

    calls = []

    def fake_get(url, timeout):
        calls.append((url, timeout))
        return Response()

    monkeypatch.setattr("requests.get", fake_get)
    loaded = image_mod.read_image("https://example.test/image.png")
    assert loaded.size == (12, 8)
    assert calls[0][0] == "https://example.test/image.png"

    with pytest.raises(ValueError, match="null"):
        image_mod.read_image(None)
    with pytest.raises(ValueError, match="no bytes or path"):
        image_mod.read_image({})


def test_resolve_image_token_offset_validates_contiguous_range():
    class Adapter:
        def token_to_id(self, text):
            if text.startswith("<|image_") and text.endswith("|>"):
                return 16384 + int(text[8:-2])
            return None

    assert image_mod.resolve_image_token_offset(Adapter()) == 16384

    class Missing:
        def token_to_id(self, text):
            return None

    with pytest.raises(ValueError, match="image_00000"):
        image_mod.resolve_image_token_offset(Missing())


def test_extract_encoder_state_prefers_ema_weights():
    class TinyEncoder:
        def state_dict(self):
            return {"conv_in.weight": None, "down.0.norm1.bias": None}

    raw = {
        "encoder.conv_in.weight": "train-conv",
        "encoder.down.0.norm1.bias": "train-bias",
        "model_ema.encoderconv_inweight": "ema-conv",
        "model_ema.encoderdown0norm1bias": "ema-bias",
    }
    state = image_mod._extract_encoder_state(raw, TinyEncoder())
    assert state == {
        "conv_in.weight": "ema-conv",
        "down.0.norm1.bias": "ema-bias",
    }

    direct = {
        "encoder.conv_in.weight": "direct-conv",
        "encoder.down.0.norm1.bias": "direct-bias",
    }
    state = image_mod._extract_encoder_state(direct, TinyEncoder())
    assert state == {"conv_in.weight": "direct-conv", "down.0.norm1.bias": "direct-bias"}

    with pytest.raises(RuntimeError, match="missing"):
        image_mod._extract_encoder_state({"encoder.conv_in.weight": "x"}, TinyEncoder())


def test_image_config_and_source_columns():
    cfg = parse_config(
        stream.get_parser().parse_args(
            [
                "--tokenize.dataset=test",
                "--tokenize.dest=/tmp/test",
                "--tokenize.text_fields=[caption,title]",
                "--tokenize.image_field=image",
                "--tokenize.image_batch_size=4",
                "--tokenize.image_fetch_workers=2",
            ]
        )
    )
    assert cfg.image_field == "image"
    assert cfg.image_batch_size == 4
    assert stream.source_columns(cfg) == ["caption", "title", "image"]
    assert TokenizeConfig.from_dict(cfg.as_config_dict()) == cfg

    with pytest.raises(ValueError, match="format=text"):
        parse_config(
            stream.get_parser().parse_args(
                [
                    "--tokenize.dataset=test",
                    "--tokenize.dest=/tmp/test",
                    "--tokenize.image_field=image",
                    "--tokenize.templating.format=chat",
                ]
            )
        )
    with pytest.raises(ValueError, match="image_batch_size"):
        parse_config(
            stream.get_parser().parse_args(
                [
                    "--tokenize.dataset=test",
                    "--tokenize.dest=/tmp/test",
                    "--tokenize.image_field=image",
                    "--tokenize.image_batch_size=0",
                ]
            )
        )


def test_image_worker_emits_caption_pad_image_eos_and_skips_bad_images(tmp_path, monkeypatch):
    class Adapter:
        fingerprint = "fixture"
        vocab_size = 32768

        def __init__(self, identifier):
            pass

        def encode_batch(self, texts, max_bytes):
            for text in texts:
                yield {"cat": [11, 12], "bird": [13]}[text]

        def decode(self, ids):
            return str(ids)

    class FakeImageTokenizer:
        tokens_per_image = 2
        fingerprint = "image-fixture"
        device = "cpu"

        def __init__(self, identifier, *, device):
            self.identifier = identifier

        def encode_images(self, images):
            return [[0, 16383] if getattr(image, "kind", "") == "a" else [5, 6] for image in images]

    class ImageValue:
        def __init__(self, kind):
            self.kind = kind

    def fake_read_images(values, workers):
        results = []
        for value in values:
            if value == "bad":
                results.append((None, ValueError("bad image")))
            else:
                results.append((ImageValue(value), None))
        return results

    monkeypatch.setattr(stream, "TokenizerAdapter", Adapter)
    monkeypatch.setattr(
        stream,
        "build_tokenizer_config",
        lambda *args, **kwargs: TokenizerConfig(
            vocab_size=32768, eos_token_id=16001, pad_token_id=16002
        ),
    )
    monkeypatch.setattr(stream, "_read_images", fake_read_images)
    monkeypatch.setattr(image_mod, "OpenMAGVIT2Tokenizer", FakeImageTokenizer)
    monkeypatch.setattr(image_mod, "resolve_image_token_offset", lambda adapter: 16384)

    opts = stream.finalize_opts(
        parse_config(
            stream.get_parser().parse_args(
                [
                    "--tokenize.dataset=fake",
                    f"--tokenize.dest={tmp_path}",
                    "--tokenize.prefix=images/data",
                    "--tokenize.text_fields=[caption]",
                    "--tokenize.image_field=image",
                    "--tokenize.image_batch_size=2",
                    "--tokenize.image_fetch_workers=1",
                    "--tokenize.shard_tokens=1000",
                    "--tokenize.max_doc_tokens=900",
                    "--tokenize.encode_batch_size=2",
                ]
            )
        )
    )
    opts.shard_mode = "file"
    rows = [
        {"caption": "cat", "image": "a"},
        {"caption": "ignored", "image": "bad"},
        {"caption": "bird", "image": "b"},
    ]
    monkeypatch.setattr(stream, "open_source", lambda *args: FakeSource(rows))
    counters, stats = stream.run_worker(0, 1, opts, stream.WorkerInput(files=["fake"]))
    assert counters["docs_written"] == 2
    assert counters["skipped_invalid"] == 1
    assert counters["rows_seen"] == 3

    shard = tmp_path / "images/data/part-00-00000.npy"
    expected = [
        *[11, 12],
        16002,
        16384,
        32767,
        16001,
        *[13],
        16002,
        16384 + 5,
        16384 + 6,
        16001,
    ]
    assert np.fromfile(shard, dtype=np.uint16).tolist() == expected
    marker = json.loads(shard.with_suffix(".json").read_text())
    assert marker["image_field"] == "image"
    assert marker["image_tokenizer_fingerprint"] == "image-fixture"
    assert marker["image_token_offset"] == 16384
    assert stats[0]["sample_ids"] == expected[:6]
