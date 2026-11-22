from pathlib import Path

import numpy as np

from lobotomy.data.composable import ConcatenatedDocumentSource
from lobotomy.data.composable.numpy_document_source import NumpyDocumentSource
from lobotomy.modeling.tokenizer import TokenizerConfig


def test_numpy_document_source(tmp_path: Path, write_mmap):
    dtype = np.uint16

    path1, data1 = tmp_path / "mmap1.npy", [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0]
    write_mmap(path1, data1, dtype)
    mask_path1, mask1 = tmp_path / "mmap_mask1.npy", [True] * len(data1)
    mask1[1] = False
    mask1[-1] = False
    write_mmap(mask_path1, mask1, np.bool_)

    path2, data2 = tmp_path / "mmap2.npy", [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 0, 21, 22, 0]
    write_mmap(path2, data2, dtype)
    mask_path2, mask2 = tmp_path / "mmap_mask2.npy", [True] * len(data2)
    mask2[-1] = False
    mask2[-4] = False
    write_mmap(mask_path2, mask2, np.bool_)

    source = NumpyDocumentSource(
        source_paths=[path1, path2],
        label_mask_paths=[mask_path1, mask_path2],
        dtype=dtype,
        work_dir=tmp_path / "work_dir",
        tokenizer=TokenizerConfig(vocab_size=32_000, eos_token_id=0, pad_token_id=-1),
    )
    assert isinstance(source.fingerprint, str)
    assert source.num_tokens == len(data1) + len(data2)

    assert list(source.get_token_range(0, 4)["input_ids"]) == [1, 0, 2, 3]
    assert list(source.get_token_range(0, 4).get("label_mask", [])) == [True, False, True, True]
    # Same thing but with slicing.
    assert list(source[0:4]["input_ids"]) == [1, 0, 2, 3]
    assert list(source[0:4].get("label_mask", [])) == [True, False, True, True]
    assert list(source[0:4:2]["input_ids"]) == [1, 2]
    assert list(source[0]["input_ids"]) == [1]

    assert list(source.get_token_range(10, 14)["input_ids"]) == [10, 0, 11, 12]
    assert list(source.get_token_range(10, 14).get("label_mask", [])) == [True, False, True, True]

    assert list(source.get_token_range(12, 16)["input_ids"]) == [11, 12, 13, 14]
    assert list(source.get_token_range(12, 16).get("label_mask", [])) == [True, True, True, True]

    assert list(source[-3:]["input_ids"]) == [21, 22, 0]

    assert list(source.get_document_offsets()) == [(0, 2), (2, 12), (12, 23), (23, 26)]


def test_numpy_document_source_concatenated(tmp_path: Path, four_shard_sources):
    source = ConcatenatedDocumentSource(*four_shard_sources.sources, work_dir=tmp_path)

    data1, data2, data3, data4 = four_shard_sources.tokens
    assert source.num_tokens == len(data1) + len(data2) + len(data3) + len(data4)
    assert list(source.get_document_offsets()) == (
        list(source.sources[0].get_document_offsets())
        + [
            (start_idx + len(data1), end_idx + len(data1))
            for (start_idx, end_idx) in source.sources[1].get_document_offsets()
        ]
        + [
            (start_idx + len(data1) + len(data2), end_idx + len(data1) + len(data2))
            for (start_idx, end_idx) in source.sources[2].get_document_offsets()
        ]
        + [
            (
                start_idx + len(data1) + len(data2) + len(data3),
                end_idx + len(data1) + len(data2) + len(data3),
            )
            for (start_idx, end_idx) in source.sources[3].get_document_offsets()
        ]
    )
