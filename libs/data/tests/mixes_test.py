"""Manifest parsing for named data mixes.

Each test reads a manifest that ships with the package, so nothing here needs network
access or credentials.
"""

import contextlib
from pathlib import Path

import pytest

from lobotomy.data import DataMix, TokenizerName
from lobotomy.data import mixes as mixes_module


def test_three_column_manifest_joins_root_and_path():
    paths, labels = DataMix.rambley_16k_pretrain_v2.build(
        "hf://buckets/glossia/pretokenized-datasets/train", TokenizerName.rambley_v1_16k
    )
    assert len(paths) == len(labels) > 0
    assert set(labels) > {"dclm-edu"}
    assert all(
        path.startswith("hf://buckets/glossia/pretokenized-datasets/train/preprocessed/")
        for path in paths
    )
    assert all(path.endswith(".npy") for path in paths)
    assert all("/Rambley-Tokenizer-v1-16k/" in path for path in paths)


def test_two_column_manifest_uses_the_base_dir():
    paths, labels = DataMix.wildai_ppl_eval.build("s3://ai2-llm", TokenizerName.rambley_v1_16k)
    # The manifest names its root relative to the base dir, so ``base_dir`` is ignored here.
    assert paths == [
        "s3://ai2-llm/preprocessed/wildai-human/v1/Rambley-Tokenizer-v1-16k/part-00-00000.npy"
    ]
    assert labels == ["wildai-human-train-sample"]


def test_base_dir_trailing_slash_is_not_doubled():
    with_slash, _ = DataMix.openwebtext2.build("s3://ai2-llm/", TokenizerName.rambley_v1_16k)
    without_slash, _ = DataMix.openwebtext2.build("s3://ai2-llm", TokenizerName.rambley_v1_16k)
    assert with_slash == without_slash


def test_override_roots_replaces_the_manifest_root():
    paths, labels = DataMix.rambley_16k_pretrain_v2.build(
        "/local", TokenizerName.rambley_v1_16k, override_roots=True
    )
    assert all(path.startswith("/local/preprocessed/") for path in paths)
    assert len(paths) == len(labels)


def test_every_mix_requires_the_rambley_tokenizer():
    for name in DataMix:
        assert DataMix(name).requires_rambley_tokenizer


def test_a_non_rambley_tokenizer_is_rejected():
    with pytest.raises(ValueError, match="requires the Rambley"):
        DataMix.rambley_16k_pretrain_v1.build("s3://ai2-llm", TokenizerName.dolma2)


def test_tokenizer_placeholder_uses_the_directory_name(monkeypatch):
    """A non-Rambley mix substitutes the tokenizer's directory name into ``{TOKENIZER}``."""
    content = "wildai-human-train-sample,preprocessed/wildai/v1/{TOKENIZER}/part.npy"
    with manifest(content) as path:
        use_manifest(monkeypatch, path)
        monkeypatch.setattr(mixes_module, "_RAMBLEY_TOKENIZER_MIXES", frozenset())
        paths, _ = DataMix.wildai_ppl_eval.build("s3://bucket", TokenizerName.dolma2)
    assert paths == ["s3://bucket/preprocessed/wildai/v1/dolma2-tokenizer/part.npy"]


def test_comments_and_blank_lines_are_ignored(monkeypatch):
    content = "# a comment\n\nsource-a,root,part-0.npy\n\nsource-b,part-1.npy\n"
    with manifest(content) as path:
        use_manifest(monkeypatch, path)
        monkeypatch.setattr(
            mixes_module, "_RAMBLEY_TOKENIZER_MIXES", frozenset({"wildai-ppl-eval"})
        )
        paths, labels = DataMix.wildai_ppl_eval.build(
            "s3://base", TokenizerName.rambley_v1_16k, override_roots=True
        )
    assert labels == ["source-a", "source-b"]
    assert paths == ["s3://base/part-0.npy", "s3://base/part-1.npy"]


def test_wrong_column_count_names_the_line(monkeypatch):
    with manifest("label,root,path,extra\n") as path:
        use_manifest(monkeypatch, path)
        with pytest.raises(ValueError, match=r"line 1 .* has 4 columns"):
            DataMix.wildai_ppl_eval.build("s3://base", TokenizerName.rambley_v1_16k)


def use_manifest(monkeypatch, path: Path) -> None:
    """Point :func:`DataMix.build` at a manifest file instead of the packaged ones."""
    monkeypatch.setattr(
        mixes_module, "_get_data_mix_path", lambda name: contextlib.nullcontext(path)
    )


@contextlib.contextmanager
def manifest(content: str):
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
        handle.write(content)
        path = Path(handle.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def test_training_mix_registry_covers_the_enum_apart_from_the_named_exclusions():
    from lobotomy.data.train_mixes import _NOT_TRAINING_MIXES, DATA_MIXES

    assert set(DATA_MIXES) == {mix.name for mix in DataMix} - {
        mix.name for mix in _NOT_TRAINING_MIXES
    }
    assert set(DATA_MIXES.values()) == set(DataMix) - _NOT_TRAINING_MIXES


def test_training_mix_keys_match_their_members():
    from lobotomy.data.train_mixes import DATA_MIXES

    for key, mix in DATA_MIXES.items():
        assert key == mix.name
