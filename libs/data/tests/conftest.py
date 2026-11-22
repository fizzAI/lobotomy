"""Fixtures shared by the data tests.

The composable-source tests all start from the same thing: token streams written to
memmap files on disk. Writing them was copied per test module, and so was the four-shard
stream the concatenation and packing tests both need.
"""

from pathlib import Path
from typing import List, NamedTuple

import numpy as np
import pytest

from lobotomy.data import TokenizerConfig
from lobotomy.data.composable import NumpyDocumentSource

#: Token streams of the four shards in :func:`four_shard_sources`, as raw arrays.
FOUR_SHARD_TOKENS: List[List[int]] = [
    [1, 2, 3, 0, 11, 12, 13, 14, 15, 0, 21, 22, 23, 24, 25, 0, 31, 32, 33, 0, 41, 42, 0],
    [51, 52, 0, 61, 62, 63, 64, 65, 66, 67, 0],
    [71, 72, 73, 74, 75, 76, 77, 78, 79, 0, 81, 82, 0],
    [91, 92, 93, 94, 0],
]


class FourShard(NamedTuple):
    """Four single-shard sources, with the token streams and tokenizer behind them."""

    sources: tuple[NumpyDocumentSource, ...]
    tokens: List[List[int]]
    tokenizer: TokenizerConfig


@pytest.fixture
def write_mmap():
    """Return a writer that puts ``data`` into a memory-mapped file at ``path``."""

    def write(path: Path, data, dtype=np.uint16):
        mmap = np.memmap(path, mode="w+", dtype=dtype, shape=(len(data),))
        mmap[:] = data
        mmap.flush()

    return write


@pytest.fixture
def four_shard_sources(tmp_path: Path, write_mmap) -> FourShard:
    """Four one-file document sources, one per stream in :data:`FOUR_SHARD_TOKENS`."""
    dtype = np.uint16
    tokenizer = TokenizerConfig(vocab_size=32_000, eos_token_id=0, pad_token_id=-1)
    sources = []
    for index, tokens in enumerate(FOUR_SHARD_TOKENS):
        path = tmp_path / f"mmap{index + 1}.npy"
        write_mmap(path, tokens, dtype)
        sources.append(
            NumpyDocumentSource(
                source_paths=[path], dtype=dtype, tokenizer=tokenizer, work_dir=tmp_path
            )
        )
    return FourShard(tuple(sources), FOUR_SHARD_TOKENS, tokenizer)