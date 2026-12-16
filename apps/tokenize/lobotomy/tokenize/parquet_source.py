"""Deterministic, memory-bounded iteration over parquet sources.

A parquet reader decodes whole row groups: asking for the first row of a group allocates
that group's column chunks. Batch size cannot reduce that, so a source whose row groups
hold gigabytes of text costs gigabytes per reader no matter how small the batches are.
This module turns the resolved file list into rows, resumes from a source cursor instead
of replaying a document order, and reports the row-group cost before tokenization starts.

The file list comes from :mod:`datasets` (which resolves a Hub dataset, a local directory,
or a Hub-side parquet conversion to concrete paths) and the bytes come from
:func:`pyarrow.parquet.ParquetFile.iter_batches`, which does not buffer extra readahead or
interleave several sources the way ``datasets``' streaming pipeline does.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import pyarrow as pa
    import pyarrow.parquet as pq

    from lobotomy.tokenize.tokenize_config import TokenizeConfig

log = logging.getLogger(__name__)

#: Identifies the resume fields. Markers written by the previous document-order reader
#: are rejected instead of being resumed with a different meaning.
SOURCE_FORMAT = "parquet-v1"

#: A reader holds a row group's compressed column chunks plus the decoded batch. Measured
#: peaks are 1.4-1.6x the uncompressed row-group size, so budget 2x.
ROW_GROUP_MEMORY_FACTOR = 2.0

#: Interpreter, pyarrow, the tokenizer, and the reader with no batch in memory.
PROCESS_BASELINE_BYTES = 512 * 1024 * 1024

#: Number of files whose footers are read to estimate the row-group cost.
MEMORY_SAMPLE_FILES = 8


@dataclass(frozen=True)
class Cursor:
    """
    How far the source has been consumed.

    :param file_index: Index into the source file list.
    :param row_offset: Rows consumed in that file.
    :param stream_row: Source rows consumed in iteration order across all files. Row
        sharding filters on it, and recording it lets a resumed run start without
        re-deriving it from file metadata.
    """

    file_index: int
    row_offset: int
    stream_row: int

    def as_dict(self) -> dict[str, int]:
        """Return the JSON form stored in a shard marker."""
        return {
            "file_index": self.file_index,
            "row_offset": self.row_offset,
            "stream_row": self.stream_row,
        }

    @classmethod
    def from_dict(cls, value: Any) -> Cursor:
        """
        Rebuild a cursor from a shard marker.

        :param value: The decoded ``source_cursor`` field.

        :returns: The cursor.

        :raises ValueError: If the field does not contain exactly the expected keys.
        """
        expected = {"file_index", "row_offset", "stream_row"}
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError(f"invalid source cursor: {value!r}")
        return cls(
            file_index=int(value["file_index"]),
            row_offset=int(value["row_offset"]),
            stream_row=int(value["stream_row"]),
        )


@dataclass(frozen=True)
class RowGroupStats:
    """The largest row group of one file, in uncompressed bytes, plus the file's row count."""

    path: str
    row_group_bytes: int
    row_group_rows: int
    num_rows: int


def discover_files(opts: TokenizeConfig) -> list[str]:
    """
    Resolve ``--tokenize.dataset`` to an ordered list of parquet files without reading data.

    A local file or directory is used directly, so its ``--tokenize.split`` is ignored; anything
    else is resolved by :mod:`datasets`, which also maps a Hub dataset to its parquet files (or
    the Hub's parquet conversion of it).

    :param opts: Parsed command line options.

    :returns: Sorted file paths or URLs.

    :raises RuntimeError: If the dataset is not parquet, or the split has no files.
    """
    local = Path(opts.dataset)
    if local.is_file():
        if local.suffix != ".parquet":
            raise RuntimeError(f"'{opts.dataset}' is not a parquet file")
        return [str(local)]
    if local.is_dir():
        files = sorted(str(candidate) for candidate in local.rglob("*.parquet"))
        if not files:
            raise RuntimeError(f"'{opts.dataset}' contains no parquet files")
        log.info(
            "reading %d parquet file(s) from local directory '%s'; --tokenize.split is ignored",
            len(files),
            opts.dataset,
        )
        return files

    from datasets import load_dataset_builder
    from datasets.packaged_modules.parquet.parquet import ParquetConfig

    kwargs: dict[str, Any] = {}
    if opts.dataset_config is not None:
        kwargs["name"] = opts.dataset_config
    if opts.trust_remote_code:
        kwargs["trust_remote_code"] = True
    builder = load_dataset_builder(opts.dataset, **kwargs)
    if not isinstance(builder.config, ParquetConfig):
        raise RuntimeError(  # noqa: TRY004 - a source-kind configuration error, not a type
            f"'{opts.dataset}' resolves to a {type(builder.config).__name__} reader; "
            "this tokenizer only reads parquet sources"
        )
    data_files = builder.config.data_files
    if data_files is None or opts.split not in data_files:
        available = ", ".join(sorted(data_files)) if data_files else "none"
        raise RuntimeError(
            f"split '{opts.split}' is not in '{opts.dataset}' (available: {available}). "
            "Split slicing such as 'train[:1%]' is not supported; use --tokenize.max_examples"
        )
    files = sorted(str(path) for path in data_files[opts.split])
    if not files:
        raise RuntimeError(f"split '{opts.split}' of '{opts.dataset}' has no files")
    return files


@contextmanager
def open_parquet(path: str) -> Iterator[pq.ParquetFile]:
    """
    Open a local or remote parquet file for the life of one batch iterator.

    :param path: Local path or URL that :func:`datasets.utils.file_utils.xopen` understands.

    :returns: A context manager yielding the open parquet file.
    """
    import pyarrow.parquet as pq
    from datasets.utils.file_utils import xopen

    with xopen(path, "rb") as source:
        yield pq.ParquetFile(source)


def file_stats(path: str) -> RowGroupStats:
    """
    Read one file's footer and report its largest row group.

    :param path: Local path or URL.

    :returns: The row-group statistics.

    :raises OSError: If the footer cannot be read.
    """
    with open_parquet(path) as parquet:
        metadata = parquet.metadata
        sizes = [
            (metadata.row_group(i).total_byte_size, metadata.row_group(i).num_rows)
            for i in range(metadata.num_row_groups)
        ]
    row_group_bytes, row_group_rows = max(sizes, default=(0, 0))
    return RowGroupStats(path, row_group_bytes, row_group_rows, metadata.num_rows)


def sampled_stats(files: Sequence[str], limit: int = MEMORY_SAMPLE_FILES) -> list[RowGroupStats]:
    """
    Sample file footers across the source, skipping files whose metadata cannot be read.

    :param files: The source file list.
    :param limit: Maximum number of files to inspect.

    :returns: Statistics for the files that could be read; possibly empty.
    """
    if len(files) <= limit:
        positions = list(range(len(files)))
    else:
        positions = sorted({int(position) for position in np.linspace(0, len(files) - 1, limit)})
    stats = []
    for position in positions:
        try:
            stats.append(file_stats(files[position]))
        except Exception as e:  # noqa: BLE001 - a footer read is optional diagnostics
            log.warning(
                "could not read parquet metadata from '%s' (%s: %s)",
                files[position],
                type(e).__name__,
                e,
            )
    return stats


def estimate_worker_bytes(
    opts: TokenizeConfig, largest_row_group: int, dtype_bytes: int = 2
) -> int:
    """
    Estimate one worker's peak memory.

    :param opts: Parsed command line options.
    :param largest_row_group: The largest sampled row group, in uncompressed bytes.
    :param dtype_bytes: Bytes per output token; uint16 unless ``--tokenize.dtype`` is wider.

    :returns: Estimated peak bytes for one worker.

    The row-group term dominates: the shard buffer is ``shard_tokens`` tokens and the
    baseline is the interpreter plus loaded libraries.
    """
    shard_buffer = opts.shard_tokens * dtype_bytes
    return (
        int(largest_row_group * ROW_GROUP_MEMORY_FACTOR)
        + shard_buffer
        + opts.encode_batch_bytes
        + PROCESS_BASELINE_BYTES
    )


def available_memory_bytes() -> int | None:
    """
    Return ``MemAvailable`` from ``/proc/meminfo``.

    :returns: Bytes available, or ``None`` when the file is unavailable (non-Linux hosts).
    """
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


class ParquetSource:
    """
    Iterate the rows of a parquet file list, optionally split across workers.

    :param files: Ordered source files.
    :param columns: Columns to read; other columns are never decoded.
    :param batch_size: Rows per yielded batch.
    :param rank: This worker's index.
    :param num_workers: Total number of workers.
    :param mode: ``"file"`` gives each worker whole files; ``"row"`` gives every worker the
        same files and keeps every ``num_workers``th row. Row mode is the fallback when the
        source has fewer files than workers.
    :param seed: Seed for the file order, which is a function of the file list, the seed,
        and the worker count, so a rerun resumes at the same place.
    """

    def __init__(
        self,
        files: Sequence[str],
        columns: Sequence[str],
        batch_size: int,
        *,
        rank: int,
        num_workers: int,
        mode: str,
        seed: int,
    ):
        self.files = list(files)
        self.columns = list(columns)
        self.batch_size = batch_size
        self.rank = rank
        self.num_workers = num_workers
        self.mode = mode
        order = [int(index) for index in np.random.default_rng(seed).permutation(len(self.files))]
        if mode == "file":
            start = rank * len(order) // num_workers
            end = (rank + 1) * len(order) // num_workers
            order = order[start:end]
        self.order = order
        self._position = {file_index: position for position, file_index in enumerate(order)}

    def iter_rows(self, start: Cursor | None = None) -> Iterator[tuple[Cursor, dict[str, Any]]]:
        """
        Yield ``(cursor, row)`` pairs in source order.

        :param start: Cursor to resume from, or ``None`` to start at the beginning.

        :returns: One ``(cursor, row)`` pair per consumed row. The cursor describes the
            position *after* the yielded row.

        :raises RuntimeError: If the cursor does not belong to this worker's file list, or
            points past the end of its file.
        """
        if start is None:
            begin, skip, stream_row = 0, 0, 0
        else:
            if start.file_index not in self._position:
                raise RuntimeError(
                    f"source cursor names file #{start.file_index}, which this worker does not "
                    "read; the source file list, seed, or worker count changed"
                )
            begin = self._position[start.file_index]
            skip, stream_row = start.row_offset, start.stream_row
        for position in range(begin, len(self.order)):
            file_index = self.order[position]
            rows_to_skip = skip if position == begin else 0
            for batch_start, batch in self._iter_batches(file_index, rows_to_skip):
                for offset, row in enumerate(batch.to_pylist()):
                    stream_row += 1
                    if self.mode == "row" and (stream_row - 1) % self.num_workers != self.rank:
                        continue
                    yield Cursor(file_index, batch_start + offset + 1, stream_row), row

    def _iter_batches(self, file_index: int, skip: int) -> Iterator[tuple[int, pa.RecordBatch]]:
        """
        Yield ``(rows_before_batch_in_file, batch)`` pairs after dropping ``skip`` rows.

        :param file_index: Index into :attr:`files`.
        :param skip: Rows of this file to drop before yielding.
        """
        path = self.files[file_index]
        consumed = 0
        with open_parquet(path) as parquet:
            for batch in parquet.iter_batches(batch_size=self.batch_size, columns=self.columns):
                if consumed + batch.num_rows <= skip:
                    consumed += batch.num_rows
                    continue
                if consumed < skip:
                    dropped = skip - consumed
                    batch = batch.slice(dropped)  # noqa: PLW2901 - drop the skipped prefix
                    consumed += dropped
                yield consumed, batch
                consumed += batch.num_rows
        if consumed < skip:
            raise RuntimeError(
                f"source cursor points past the end of '{path}' ({skip} > {consumed} rows); "
                "the source changed since the marker was written"
            )
