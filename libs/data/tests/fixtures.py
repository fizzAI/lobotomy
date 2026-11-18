from os import PathLike
from pathlib import Path
from typing import Any, List, Tuple, Type, Union

import numpy as np

from lobotomy.data import NumpyDatasetBase, NumpyFSLDatasetConfig, TokenizerConfig
from lobotomy.data.source_mixture import (
    SourceMixtureConfig,
    SourceMixtureDatasetConfig,
    SourceMixtureList,
)
from lobotomy.data.types import NumpyDatasetDType

Mmaps = List[Tuple[Union[Path, PathLike[Any], str], Any]]


def mk_mmaps(
    tmp_path: Path,
    prefix: str,
    num_files: int,
    size: int,
    dtype: Union[Type[np.uint8], Type[np.uint16], Type[np.uint32], Type[np.uint64]] = np.uint32,
    eos: int = 0,
    seq_length: int = 4,
    seed: int = 42,
) -> Mmaps:
    mmaps: Mmaps = []
    for i in range(num_files):
        filepath = f"{tmp_path}/{prefix}_{i}.npy"
        np.random.seed(seed)
        data = np.random.randint(1, np.iinfo(dtype).max, size=size, dtype=dtype)
        data = np.append(
            np.insert(data, np.arange(seq_length + 1, len(data), seq_length), eos), eos
        )
        mm = np.memmap(filepath, mode="w+", dtype=dtype, shape=(len(data),))
        mm[:] = data
        mm.flush()
        mmaps.append((Path(filepath), data))

    return mmaps


def get_fsl_mixture(
    tmp_path: Path,
    dtype: Union[Type[np.uint8], Type[np.uint16], Type[np.uint32], Type[np.uint64]] = np.uint32,
    seed: int = 42,
    sequence_length: int = 4,
    num_tokens: int = 20 * 1000,
    eos: int = 0,
) -> NumpyDatasetBase:
    seed = 42
    mmap1 = mk_mmaps(
        tmp_path, "mmap1", 1, num_tokens * 2, dtype, eos=eos, seed=seed, seq_length=sequence_length
    )
    mmap2 = mk_mmaps(
        tmp_path, "mmap2", 1, num_tokens * 2, dtype, eos=eos, seed=seed, seq_length=sequence_length
    )

    tokenizer = TokenizerConfig(
        vocab_size=32_000,
        eos_token_id=eos,
        pad_token_id=-1,
    )

    mixture_config = SourceMixtureDatasetConfig(
        requested_tokens=num_tokens,
        source_list=SourceMixtureList(
            [
                SourceMixtureConfig(
                    source_name="mmap1",
                    paths=[str(i[0]) for i in mmap1],
                    target_ratio=0.8,
                ),
                SourceMixtureConfig(
                    source_name="mmap2",
                    paths=[str(i[0]) for i in mmap2],
                    target_ratio=0.2,
                ),
            ]
        ),
        seed=seed,
        global_batch_size=sequence_length * 32,
    )

    ds = NumpyFSLDatasetConfig.from_src_mix(
        src_mix=mixture_config,
        sequence_length=sequence_length,
        tokenizer=tokenizer,
        dtype=NumpyDatasetDType.uint16,
        include_instance_metadata=False,
    ).build()
    ds.prepare()
    return ds
