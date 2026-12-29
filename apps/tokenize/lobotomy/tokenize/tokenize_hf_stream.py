"""
Tokenize a parquet dataset and write OLMo-core numpy shards to a destination root.

The output format is the one described in ``docs/source/guides/data_loading.rst`` and consumed by
:class:`lobotomy.data.numpy_dataset.NumpyFSLataset` and :mod:`lobotomy.data.composable`:

- each shard is a 1D array of token IDs written **raw, with no ``.npy`` header**;
- text mode appends EOS; chat mode ends messages with im_end and uses CSV conversation offsets;
- image mode emits caption tokens, a padding token, Open-MAGVIT2 image tokens, then EOS;
- a sibling ``.csv.gz`` holds ``start,end`` token offsets for every document (required for
  document-aware sources when the data lives on a remote filesystem);
- a sibling ``.json`` marker (counts plus a run fingerprint) is uploaded last, so a shard never
  appears complete before its token array and index are fully in place.

Example usage::

    export HF_TOKEN=hf_...   # needs write access to the destination bucket

    uv run lobotomy-fizz-tokenize \\
        --tokenize.dataset=mlfoundations/dclm-baseline-1.0-parquet \\
        --tokenize.split=train '--tokenize.text_fields=[text]' \\
        --tokenize.tokenizer=allenai/dolma2-tokenizer \\
        --tokenize.dest=hf://buckets/allura-forge/tokenized_pretraining_datasets/train \\
        --tokenize.label=dclm-baseline-1.0 --tokenize.version=v0.3 \\
        --tokenize.num_workers=24 --tokenize.min_doc_tokens=128 --tokenize.shard_tokens=50000000

``--tokenize.dest`` may also be a local directory or any other scheme :mod:`lobotomy.io`
supports. Shards are named ``part-<rank>-<index>.npy`` under
``preprocessed/<label>/<version>/<tokenizer-dir>/``, which is the layout the ``DataMix``
manifests use.

Sources are read as parquet row groups, one file and one batch at a time, by
:mod:`lobotomy.tokenize.parquet_source`. That matters because a reader allocates a whole row
group to produce its first row, so a source with gigabyte row groups costs gigabytes per
worker regardless of ``--tokenize.parquet_batch_size``. The start of a run logs the largest
sampled row group and an estimate of per-worker memory, and warns when the worker count does
not fit in available memory.

Resuming: every marker records the source cursor (file index, row offset, and rows consumed)
plus the run fingerprint. A rerun checks the fingerprint, restarts from that cursor, and
continues numbering shards where the last run stopped. The file order and the worker split are
seeded by ``--tokenize.seed``, so they are part of the fingerprint. For HF buckets, workers
stage shards locally and one parent uploader batches their files, retries rate limits with
visible progress, and publishes each marker after its data.

For Rambley, select ``--tokenize.tokenizer_backend=tiktoken`` together with
``--tokenize.tokenizer=glossia/Rambley-Tokenizer-v1-16k``. Local exports must contain
``tokenizer.json``, ``tokenizer_config.json``, and ``tiktoken/tokenizer.model``.
The backend recognizes special tokens already present in text and appends the usual
EOS document separator. Use a new output prefix when switching backends. Tiktoken
uses one encoding thread per worker; scale with ``--tokenize.num_workers``.

Install with ``uv sync --package tokenize`` from the workspace root.
"""

from __future__ import annotations

import concurrent.futures as cf
import faulthandler
import gzip
import hashlib
import json
import logging
import multiprocessing as mp
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
from array import array
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lobotomy.config.command_line import DottedParser, config_help
from lobotomy.io import _hf_bucket, is_url, join_path, upload
from lobotomy.modeling.byte_tokenizer import ByteTokenizer
from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.tokenize import parquet_source
from lobotomy.tokenize.parquet_source import Cursor
from lobotomy.tokenize.templating import ChatTemplate, MissingTemplateTokenError
from lobotomy.tokenize.tokenize_config import TokenizeConfig, parse_config

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

log = logging.getLogger(__name__)


MARKER_NAME_RE = re.compile(r"^part-(\d+)-(\d+)\.json$")
PART_ANY_RE = re.compile(r"^part-(\d+)-(\d+)\.(?:npy|csv\.gz|json)$")


###########################
## tokenizer adaptation  ##
###########################


class TokenizerAdapter:
    """
    Wraps a ``tokenizers`` tokenizer with the pieces this script needs.

    :param identifier: A HuggingFace tokenizer identifier, or a local directory containing a
        ``tokenizer.json``.
    """

    def __init__(self, identifier: str):
        from tokenizers import Tokenizer

        try:
            self._tok = Tokenizer.from_pretrained(identifier)
        except Exception:
            local_json = Path(identifier) / "tokenizer.json"
            if not local_json.is_file():
                raise
            self._tok = Tokenizer.from_file(str(local_json))

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self._tok.to_str().encode()).hexdigest()

    @property
    def vocab_size(self) -> int:
        """The vocabulary size, including added special tokens."""
        return int(self._tok.get_vocab_size())

    def encode_batch(
        self, texts: list[str], max_bytes: int = TokenizeConfig.encode_batch_bytes
    ) -> Iterator[list[int]]:
        """Yield token IDs in order using size-limited native tokenizer batches.

        :param texts: Documents to encode without special tokens.
        :param max_bytes: Maximum combined Python string storage per native call. A single
            document exceeding this budget raises an error rather than silently dropping data.

        :returns: One token ID list per document.
        """
        start = 0
        while start < len(texts):
            end, size = start, 0
            while end < len(texts):
                doc_size = sys.getsizeof(texts[end])
                if doc_size > max_bytes:
                    raise ValueError(
                        f"document requires {doc_size:,} bytes of text storage, exceeding "
                        f"--tokenize.encode_batch_bytes={max_bytes:,}; "
                        "increase that limit deliberately to process this document "
                        "(no document has been silently skipped)"
                    )
                if size + doc_size > max_bytes:
                    break
                size += doc_size
                end += 1
            yield from self._encode_batch(texts[start:end])
            start = end

    def _encode_batch(self, texts: list[str]) -> Iterator[list[int]]:
        for encoding in self._tok.encode_batch(texts, add_special_tokens=False):
            yield encoding.ids

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs back to text, keeping special tokens."""
        return self._tok.decode([int(t) for t in token_ids], skip_special_tokens=False)

    def token_to_id(self, text: str) -> int | None:
        """
        Look up a single token by its exact string form, such as an added special token.

        :param text: The token string to look up.

        :returns: The token ID, or ``None`` if the tokenizer has no such token.
        """
        token_id = self._tok.token_to_id(text)
        return None if token_id is None else int(token_id)

    def guess_eos_token_id(self) -> int | None:
        """
        Pick the document-separator token ID from the tokenizer's special tokens.

        :returns: The ID of the most EOS-like special token, or ``None`` if there are none.
        """
        candidates: list[tuple[int, int]] = []
        for raw_text, token_id in self._special_token_items():
            text = raw_text.lower()
            score = 0
            for pattern, points in (
                ("endoftext", 3),
                ("eos", 3),
                ("eot", 2),
                ("separator", 1),
            ):
                if pattern in text:
                    score = max(score, points)
            if score:
                candidates.append((score, int(token_id)))
        if not candidates:
            return None
        candidates.sort(key=lambda c: (-c[0], c[1]))
        return candidates[0][1]

    def _special_token_items(self) -> Iterator[tuple[str, int]]:
        for token_id, added in self._tok.get_added_tokens_decoder().items():
            if added.special:
                yield str(added.content), int(token_id)


class TiktokenAdapter(TokenizerAdapter):
    """Load Rambley-style tiktoken exports with metadata from tokenizer.json."""

    def __init__(self, identifier: str):
        import hashlib

        import tiktoken
        from cached_path import cached_path
        from tiktoken.load import load_tiktoken_bpe

        def resolve(filename: str) -> Path:
            if Path(identifier).is_dir():
                return Path(identifier) / filename
            return Path(cached_path(f"hf://{identifier}/{filename}"))

        metadata_path = resolve("tokenizer.json")
        ranks_path = resolve("tiktoken/tokenizer.model")
        metadata_bytes = metadata_path.read_bytes()
        metadata = json.loads(metadata_bytes)
        pre = metadata.get("pre_tokenizer") or {}
        stages = pre.get("pretokenizers", [])
        added = metadata.get("added_tokens", [])
        model = metadata.get("model", {})
        if (
            metadata.get("normalizer") is not None
            or pre.get("type") != "Sequence"
            or len(stages) != 2
            or stages[0].get("type") != "Split"
            or stages[0].get("behavior") != "Isolated"
            or stages[0].get("invert", False)
            or not isinstance(stages[0].get("pattern", {}).get("Regex"), str)
            or stages[1].get("type") != "ByteLevel"
            or stages[1].get("add_prefix_space", True)
            or stages[1].get("use_regex", True)
            or model.get("type") != "BPE"
            or model.get("dropout")
            or model.get("unk_token")
            or model.get("continuing_subword_prefix")
            or model.get("end_of_word_suffix")
            or any(
                not token.get("special")
                or any(
                    token.get(flag, False)
                    for flag in ("single_word", "lstrip", "rstrip", "normalized")
                )
                for token in added
            )
        ):
            raise ValueError("tiktoken backend requires a Rambley-style tokenizer export")
        self._special_tokens = {token["content"]: token["id"] for token in added}
        ranks = load_tiktoken_bpe(str(ranks_path))
        self._tok = tiktoken.Encoding(
            name=identifier,
            pat_str=stages[0]["pattern"]["Regex"],
            mergeable_ranks=ranks,
            special_tokens=self._special_tokens,
            explicit_n_vocab=len(ranks) + len(self._special_tokens),
        )
        self._fingerprint = hashlib.sha256(
            metadata_bytes + b"\0" + ranks_path.read_bytes()
        ).hexdigest()

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def vocab_size(self) -> int:
        return self._tok.n_vocab

    def _encode_batch(self, texts: list[str]) -> Iterator[list[int]]:
        yield from self._tok.encode_batch(texts, allowed_special="all", num_threads=1)

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._tok.decode([int(t) for t in token_ids])

    def token_to_id(self, text: str) -> int | None:
        try:
            return self._tok.encode_single_token(text)
        except KeyError:
            return None

    def _special_token_items(self) -> Iterator[tuple[str, int]]:
        yield from self._special_tokens.items()


class ByteTokenizerAdapter(ByteTokenizer):
    def encode_batch(self, texts, max_bytes=TokenizeConfig.encode_batch_bytes):
        return TokenizerAdapter.encode_batch(self, texts, max_bytes)

    def _encode_batch(self, texts):
        return ByteTokenizer.encode_batch(self, texts)


def build_tokenizer_config(
    adapter: TokenizerAdapter,
    identifier: str,
    *,
    eos_token_id: int | None,
    pad_token_id: int | None,
) -> TokenizerConfig:
    """
    Resolve the :class:`~lobotomy.modeling.tokenizer.TokenizerConfig` used for the write and the
    read.

    The EOS ID comes from, in order: an explicit ``--tokenize.eos_token_id``, the
    ``eos_token`` string or ``eos_token_id`` in the tokenizer's
    ``tokenizer_config.json``/``config.json``, or a guess from the tokenizer's own special
    tokens.

    :param adapter: The loaded tokenizer.
    :param identifier: The tokenizer identifier to record in the config.
    :param eos_token_id: Explicit EOS ID from ``--tokenize.eos_token_id``, which wins.
    :param pad_token_id: Explicit pad ID from ``--tokenize.pad_token_id``, which wins.

    :returns: The tokenizer config.

    :raises RuntimeError: If no EOS token ID can be determined.
    """

    if isinstance(adapter, ByteTokenizer):
        if eos_token_id not in (None, 256) or pad_token_id not in (None, 257):
            raise ValueError("Byte EOS and padding IDs are fixed at 256 and 257")
        return TokenizerConfig.bytes(adapter.special_tokens)

    def _read_hf_config() -> dict | None:
        local_dir = Path(identifier)
        for fname in ("tokenizer_config.json", "config.json"):
            if local_dir.is_dir():
                local_file = local_dir / fname
                if local_file.is_file():
                    try:
                        data = json.loads(local_file.read_text())
                    except Exception as e:  # noqa: BLE001
                        log.warning("could not read '%s' (%s)", local_file, e)
                        continue
                    if isinstance(data, dict):
                        return data
            else:
                try:
                    from cached_path import cached_path

                    with cached_path(f"hf://{identifier}/{fname}").open() as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        return data
                except FileNotFoundError:
                    continue
                except Exception as e:  # noqa: BLE001
                    log.warning(
                        "could not fetch '%s' for tokenizer '%s' (%s)",
                        fname,
                        identifier,
                        e,
                    )
        return None

    hf_config = _read_hf_config()

    resolved_eos = eos_token_id
    if resolved_eos is None and hf_config is not None:
        eos_token = hf_config.get("eos_token")
        if isinstance(eos_token, str) and eos_token:
            resolved_eos = adapter.token_to_id(eos_token)
    if resolved_eos is None and hf_config is not None:
        candidate = hf_config.get("eos_token_id")
        if isinstance(candidate, int):
            resolved_eos = candidate
    if resolved_eos is None:
        resolved_eos = adapter.guess_eos_token_id()
        if resolved_eos is not None:
            log.warning(
                "guessed EOS token ID %d for '%s' from its special tokens; pass "
                "--tokenize.eos_token_id if that is not the document separator you want",
                resolved_eos,
                identifier,
            )
    if resolved_eos is None:
        raise RuntimeError(
            f"Could not determine the EOS token ID for '{identifier}'. "
            "Pass it explicitly with --tokenize.eos_token_id."
        )

    resolved_pad = pad_token_id
    if resolved_pad is None and hf_config is not None:
        candidate = hf_config.get("pad_token_id")
        if isinstance(candidate, int):
            resolved_pad = candidate
    if resolved_pad is None and hf_config is not None:
        pad_token = hf_config.get("pad_token")
        if isinstance(pad_token, str) and pad_token:
            resolved_pad = adapter.token_to_id(pad_token)
    if resolved_pad is None:
        resolved_pad = int(resolved_eos)

    bos_token_id = None
    if hf_config is not None and isinstance(hf_config.get("bos_token_id"), int):
        bos_token_id = int(hf_config["bos_token_id"])
    if bos_token_id is None and hf_config is not None:
        bos_token = hf_config.get("bos_token")
        if isinstance(bos_token, str) and bos_token:
            bos_token_id = adapter.token_to_id(bos_token)

    return TokenizerConfig(
        vocab_size=adapter.vocab_size,
        eos_token_id=int(resolved_eos),
        pad_token_id=int(resolved_pad),
        bos_token_id=bos_token_id,
        identifier=identifier,
    )


def resolve_dtype(tokenizer: TokenizerConfig, override: str | None) -> Any:
    """
    Pick the token array dtype: the narrowest unsigned int that holds the tokenizer's vocab.

    :param tokenizer: The resolved tokenizer config.
    :param override: An explicit dtype name from ``--tokenize.dtype``, which must be wide enough.

    :returns: The numpy dtype to write with.

    :raises RuntimeError: If the vocab does not fit the chosen dtype.
    """
    from lobotomy.data.types import NumpyDatasetDType

    if override is not None:
        dtype = NumpyDatasetDType(override).as_np_dtype()
    else:
        dtype = None
        for candidate in (
            NumpyDatasetDType.uint16,
            NumpyDatasetDType.uint32,
            NumpyDatasetDType.uint64,
        ):
            if (tokenizer.vocab_size - 1) <= np.iinfo(candidate.as_np_dtype()).max:
                dtype = candidate.as_np_dtype()
                break
        if dtype is None:
            raise RuntimeError(f"vocab size {tokenizer.vocab_size:,} is too big for any dtype")

    max_id = int(np.iinfo(dtype).max)
    if tokenizer.vocab_size - 1 > max_id:
        raise RuntimeError(
            f"dtype {np.dtype(dtype)} cannot hold vocab_size={tokenizer.vocab_size:,} "
            f"(max ID {max_id:,}). Use a wider --tokenize.dtype."
        )
    if int(tokenizer.eos_token_id) > max_id:
        raise RuntimeError(
            f"EOS token ID {int(tokenizer.eos_token_id):,} does not fit dtype {np.dtype(dtype)} "
            f"(max {max_id:,}). Pass a smaller --tokenize.eos_token_id or a wider --tokenize.dtype."
        )
    return dtype


###########################
## source streaming     ##
###########################


def source_columns(opts: TokenizeConfig) -> list[str]:
    """
    Return the columns a worker needs from the source.

    :param opts: Parsed command line options.

    :returns: The messages column for chat data, otherwise the text fields (and image field)
        without repeats.
    """
    if opts.templating.format == "chat":
        return [opts.templating.messages_field]
    columns = list(dict.fromkeys(opts.text_fields))
    if opts.image_field is not None and opts.image_field not in columns:
        columns.append(opts.image_field)
    return columns


def open_source(
    opts: TokenizeConfig, files: Sequence[str], rank: int, num_workers: int
) -> parquet_source.ParquetSource:
    """
    Build the parquet row source for one worker.

    :param opts: Parsed command line options.
    :param files: Parent-resolved source files.
    :param rank: This worker's index.
    :param num_workers: Total number of workers.

    :returns: A reader that yields ``(cursor, row)`` pairs.
    """
    return parquet_source.ParquetSource(
        files,
        source_columns(opts),
        opts.parquet_batch_size,
        rank=rank,
        num_workers=num_workers,
        mode=opts.shard_mode or "file",
        seed=opts.seed,
    )


def _ordinal(value: int) -> str:
    """Return ``1st``, ``2nd``, ``3rd``, and so on."""
    if 10 <= value % 100 <= 20:
        return f"{value}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
    return f"{value}{suffix}"


def choose_shard_mode(opts: TokenizeConfig, num_files: int, num_workers: int) -> str:
    """
    Decide once, for the whole run, how the file list is split across workers.

    :param opts: Parsed command line options.
    :param num_files: Number of source files.
    :param num_workers: Number of worker processes.

    :returns: ``"file"`` to give each worker whole files, or ``"row"`` to give every worker
        the same files and keep every Nth row.
    """
    if num_workers <= 1:
        return "file"
    if opts.row_sharding:
        return "row"
    if num_files >= num_workers:
        return "file"
    log.warning(
        "%d source file(s) for %d workers, so every worker reads every file and keeps every "
        "%s row; whole-file sharding needs at least one file per worker",
        num_files,
        num_workers,
        _ordinal(num_workers),
    )
    return "row"


def report_source_memory(
    opts: TokenizeConfig, files: Sequence[str], num_workers: int
) -> int | None:
    """
    Log the cost of one parquet row group and warn when the workers do not fit in memory.

    :param opts: Parsed command line options.
    :param files: Source files.
    :param num_workers: Number of workers that will run concurrently.

    :returns: The estimated peak bytes per worker, or ``None`` when no footer could be read.
    """
    stats = parquet_source.sampled_stats(files)
    if not stats:
        log.warning("could not read parquet metadata; skipping the memory estimate")
        return None
    largest = max(stats, key=lambda item: item.row_group_bytes)
    dtype_bytes = np.dtype(opts.dtype or "uint16").itemsize
    per_worker = parquet_source.estimate_worker_bytes(opts, largest.row_group_bytes, dtype_bytes)
    log.info(
        "largest sampled parquet row group: %s bytes over %s rows in %s (%.1f GiB uncompressed)",
        f"{largest.row_group_bytes:,}",
        f"{largest.row_group_rows:,}",
        largest.path,
        largest.row_group_bytes / 2**30,
    )
    log.info(
        "estimated peak memory per worker: %.1f GiB (row group x%.1f + shard buffer + baseline); "
        "%d worker(s) need about %.1f GiB",
        per_worker / 2**30,
        parquet_source.ROW_GROUP_MEMORY_FACTOR,
        num_workers,
        per_worker * num_workers / 2**30,
    )
    available = parquet_source.available_memory_bytes()
    if available is None:
        return per_worker
    log.info("available memory: %.1f GiB", available / 2**30)
    if per_worker * num_workers > 0.9 * available:
        suggested = max(1, int(0.8 * available // per_worker))
        log.warning(
            "%d worker(s) at about %.1f GiB each do not fit in the %.1f GiB available; use "
            "--tokenize.num_workers=%d, or a source whose parquet row groups are smaller",
            num_workers,
            per_worker / 2**30,
            available / 2**30,
            suggested,
        )
    return per_worker


def _read_images(values: Sequence[Any], workers: int) -> list[tuple[Any, Exception | None]]:
    """Read image values, optionally fetching/decoding several concurrently in order."""
    from lobotomy.tokenize.image_tokenizer import read_image

    def read(value: Any) -> tuple[Any, Exception | None]:
        try:
            return read_image(value), None
        except Exception as exc:  # noqa: BLE001 - one bad image should skip that row
            return None, exc

    if workers <= 1 or len(values) <= 1:
        return [read(value) for value in values]
    with cf.ThreadPoolExecutor(max_workers=min(workers, len(values))) as pool:
        return list(pool.map(read, values))


def _row_text(row: dict, fields: Sequence[str], separator: str) -> str | None:
    """
    Pull the joined text out of one row.

    :param row: The dataset row (streamed rows are dicts).
    :param fields: Field names to read.
    :param separator: Text placed between joined fields.

    :returns: The stripped text, or ``None`` if no requested field held anything.
    """
    parts = [row[name] for name in fields if isinstance(row.get(name), str) and row[name].strip()]
    if not parts:
        return None
    return separator.join(parts).strip()


###########################
## shard writing         ##
###########################


class ShardBuilder:
    """
    Accumulates fully encoded documents until ``shard_tokens`` is reached.

    :param shard_tokens: Flush threshold in tokens.
    :param dtype: The numpy dtype of the token array.
    """

    def __init__(self, shard_tokens: int, dtype: Any):
        self.shard_tokens = shard_tokens
        self.dtype = np.dtype(dtype)
        self.chunks: list[np.ndarray] = []
        self.offsets = array("q")
        self._chunk_size = min(shard_tokens, 1_048_576)
        self._used = 0
        self.num_tokens = 0

    @property
    def num_docs(self) -> int:
        """Number of documents currently buffered."""
        return len(self.offsets) // 2

    def add(self, ids: Sequence[int]) -> None:
        """Append one fully encoded document and record its range."""
        self.offsets.extend((self.num_tokens, self.num_tokens + len(ids)))
        position = 0
        while position < len(ids):
            if not self.chunks or self._used == self._chunk_size:
                self.chunks.append(np.empty(self._chunk_size, dtype=self.dtype))
                self._used = 0
            count = min(len(ids) - position, self._chunk_size - self._used)
            self.chunks[-1][self._used : self._used + count] = ids[position : position + count]
            self._used += count
            position += count
        self.num_tokens += len(ids)

    def full(self) -> bool:
        """Whether the flush threshold has been reached."""
        return self.num_tokens >= self.shard_tokens

    def take(self) -> tuple[list[np.ndarray], np.ndarray]:
        """
        Return the buffered chunks and offsets, and reset the builder.

        :returns: A ``(chunks, offsets)`` pair: contiguous token blocks (in order, together
            forming the shard) and an ``(num_docs, 2)`` int64 array of start and exclusive-end
            positions.
        """
        chunks, self.chunks = self.chunks, []
        if chunks:
            chunks[-1] = chunks[-1][: self._used]
        offsets = np.frombuffer(self.offsets, dtype=np.int64).reshape(-1, 2)
        self.offsets = array("q")
        self._used = 0
        self.num_tokens = 0
        return chunks, offsets


def _publish(local: Path, dest: str) -> None:
    """Write one staged file to ``dest``, a local path or remote URL."""
    if is_url(dest):
        upload(local, dest, save_overwrite=True, quiet=True)
        return
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # Stream large shards to disk and expose the destination only after the copy completes.
    fd, tmp = tempfile.mkstemp(dir=dest_path.parent, prefix=f".{dest_path.name}.", suffix=".part")
    os.close(fd)
    try:
        shutil.copyfile(local, tmp)
        Path(tmp).replace(dest_path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _read_json(path_or_url: str) -> dict:
    """Read a small JSON file from a local path or a remote URL."""
    if is_url(path_or_url):
        from lobotomy.io import download

        return json.loads(download(path_or_url).read_text())
    return json.loads(Path(path_or_url).read_text())


def flush_shard(
    chunks: list[np.ndarray],
    offsets: np.ndarray,
    *,
    dest: str,
    prefix: str,
    rank: int,
    part_index: int,
    source_cursor: Cursor,
    run_identity: dict,
    sample: tuple[list[int], str] | None = None,
    staging_dir: str | None = None,
) -> dict[str, Any]:
    """
    Write and publish one shard: raw token array, document index, then the completion marker.

    The marker is what makes a shard count as complete for a later run, so it goes up last.

    The tokens are written chunk by chunk (bounded-size token blocks), so a flush never holds a
    second copy of the whole shard in memory.

    :param chunks: Contiguous token blocks containing fully encoded documents.
    :param offsets: An ``(num_docs, 2)`` int64 array of start and exclusive-end positions.
    :param dest: Destination root, a local directory or remote URL.
    :param prefix: Shard directory, relative to ``dest``.
    :param rank: Worker index, which names this worker's shards.
    :param part_index: This worker's shard number.
    :param source_cursor: Position in the source after the last document in this shard, which
        is where a resumed run continues.
    :param run_identity: The run fingerprint to record in the marker.
    :param sample: Optional ``(ids, text)`` of the first document, recorded in the marker.
    :param staging_dir: Shared staging root for deferred HF bucket uploads. When omitted, files
        are published directly and the temporary files are removed on return.

    :returns: The marker payload as a dict.
    """
    if offsets.shape[0] == 0:
        raise RuntimeError("refusing to write an empty shard")
    num_tokens = int(sum(chunk.size for chunk in chunks))

    stem = f"part-{rank:02d}-{part_index:05d}"
    temp_context: Any
    if staging_dir is None:
        temp_context = tempfile.TemporaryDirectory(prefix=f"tokenize-hf-{rank}-")
    else:
        temp_context = nullcontext(Path(staging_dir) / f"rank-{rank:02d}")

    with temp_context as td:
        td_path = Path(td)
        td_path.mkdir(parents=True, exist_ok=True)

        npy_tmp = td_path / f"{stem}.npy"
        with npy_tmp.open("wb") as f:
            f.writelines(chunk.tobytes() for chunk in chunks)

        meta_tmp = td_path / f"{stem}.csv.gz"
        with gzip.open(meta_tmp, "wt", compresslevel=1) as f:
            for start, end in offsets:
                f.write(f"{start},{end}\n")

        payload = dict(run_identity)
        payload.update(
            {
                "rank": rank,
                "part_index": part_index,
                "num_tokens": num_tokens,
                "num_docs": int(offsets.shape[0]),
                "source_cursor": source_cursor.as_dict(),
            }
        )
        if sample is not None:
            sample_ids, sample_text = sample
            payload["sample_ids"] = sample_ids
            payload["sample_text"] = sample_text
        marker_tmp = td_path / f"{stem}.json"
        marker_tmp.write_text(json.dumps(payload, indent=2) + "\n")

        if staging_dir is None:
            _publish(npy_tmp, str(join_path(dest, f"{prefix}/{stem}.npy")))
            _publish(meta_tmp, str(join_path(dest, f"{prefix}/{stem}.csv.gz")))
            _publish(marker_tmp, str(join_path(dest, f"{prefix}/{stem}.json")))
        else:
            # Keep this private field out of the marker JSON. The parent uploader removes the
            # local files only after both the data and the completion marker are remote.
            payload["_staged_files"] = [
                (str(npy_tmp), f"{prefix}/{stem}.npy", False),
                (str(meta_tmp), f"{prefix}/{stem}.csv.gz", False),
                (str(marker_tmp), f"{prefix}/{stem}.json", True),
            ]

    return payload


def _is_hf_bucket(dest: str) -> bool:
    """Return whether ``dest`` points into a Hugging Face bucket."""
    return dest.startswith("hf://buckets/")


def _put_upload_message(upload_queue: Any, upload_failed: Any, message: dict) -> bool:
    """Put a worker message into the bounded uploader queue unless it has failed."""
    while True:
        if upload_failed is not None and upload_failed.is_set():
            return False
        try:
            upload_queue.put(message, timeout=1)
        except queue.Full:
            continue
        else:
            return True


def _require_shard_message(message: dict) -> None:
    """Reject anything a worker sends that is neither a shard nor a terminal message."""
    if message["kind"] != "shard":
        raise RuntimeError(f"unknown uploader message: {message['kind']!r}")


class HfBucketBatchUploader:
    """
    Upload staged HF bucket shards from one parent thread.

    Workers only write local files and enqueue them. Data files and completion markers are sent in
    separate batches so a marker cannot make a partially uploaded shard look complete.

    :param upload_queue: A multiprocessing manager queue containing staged shard messages.
    :param upload_failed: A multiprocessing manager event shared with the workers.
    :param dest: The HF bucket destination root.
    :param num_workers: Number of workers that will send completion messages.
    :param batch_shards: Number of shards to include in one upload batch.
    """

    def __init__(
        self,
        upload_queue: Any,
        upload_failed: Any,
        dest: str,
        num_workers: int,
        batch_shards: int,
    ):
        self.upload_queue = upload_queue
        self.upload_failed = upload_failed
        _hf_bucket.parse_bucket_url(dest)
        self.dest = dest
        self.num_workers = num_workers
        self.batch_shards = batch_shards
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run,
            name="hf-bucket-uploader",
            daemon=True,
        )

    def start(self) -> None:
        """Start consuming staged shards."""
        self._thread.start()

    def join(self) -> None:
        """Wait for all queued shards to upload and raise an uploader failure."""
        self._thread.join()
        if self._error is not None:
            raise RuntimeError("HF bucket uploader failed") from self._error

    def _run(self) -> None:
        pending: list[dict] = []
        finished_workers = 0
        try:
            while finished_workers < self.num_workers:
                if self.upload_failed.is_set():
                    return
                try:
                    message = self.upload_queue.get(timeout=1)
                except queue.Empty:
                    continue
                if message["kind"] == "done":
                    finished_workers += 1
                    continue
                _require_shard_message(message)
                pending.append(message)
                if len(pending) >= self.batch_shards:
                    self._upload_batch(pending)
                    pending.clear()
            if pending:
                self._upload_batch(pending)
        except BaseException as e:
            self._error = e
            self.upload_failed.set()
            log.exception("HF bucket uploader stopped")

    def _upload_batch(self, messages: list[dict]) -> None:
        data_files: list[tuple[Path, str]] = []
        marker_files: list[tuple[Path, str]] = []
        for message in messages:
            for local_path, relative_path, is_marker in message["files"]:
                (marker_files if is_marker else data_files).append(
                    (Path(local_path), relative_path)
                )

        log.info(
            "uploading batch of %d shard(s): %d data file(s)",
            len(messages),
            len(data_files),
        )
        _hf_bucket.upload_files(self.dest, data_files)
        log.info("uploading completion markers for %d shard(s)", len(messages))
        _hf_bucket.upload_files(self.dest, marker_files)

        for message in messages:
            for local_path, _, _ in message["files"]:
                try:
                    Path(local_path).unlink(missing_ok=True)
                except OSError as e:
                    log.warning("could not remove staged file '%s': %s", local_path, e)
        log.info("uploaded batch of %d shard(s)", len(messages))


def _list_shard_dir(dest: str, prefix: str) -> list[str]:
    """List every file in ``dest/prefix``, tolerating a directory that does not exist yet."""
    base = str(join_path(dest, prefix))
    try:
        if is_url(base):
            from lobotomy.io import list_directory

            return [Path(str(entry)).name for entry in list_directory(base, recurse=False)]
        root = Path(base)
        return [path.name for path in root.iterdir() if path.is_file()] if root.is_dir() else []
    except FileNotFoundError:
        return []


def build_run_identity(
    opts: TokenizeConfig,
    tokenizer: TokenizerConfig,
    dtype: Any,
    num_workers: int,
    *,
    image_tokenizer_fingerprint: str | None = None,
    image_token_offset: int | None = None,
) -> dict:
    """
    Build the fingerprint stored in every shard marker for this run.

    Only the settings that would make already-written shards incompatible are included, so
    cosmetic changes (like the manifest path) do not look like a mismatch.

    :param opts: Parsed command line options.
    :param tokenizer: The resolved tokenizer config.
    :param dtype: The dtype tokens are written with.
    :param num_workers: Number of worker processes.
    :param image_tokenizer_fingerprint: Hash of the image encoder checkpoint, if enabled.
    :param image_token_offset: First image token ID, if image mode is enabled.

    :returns: A JSON-serializable dict.
    """
    identity = {
        "dataset": opts.dataset,
        "dataset_config": opts.dataset_config,
        "split": opts.split,
        "text_fields": list(opts.text_fields),
        "templating": opts.templating.as_config_dict(),
        "join_fields_with": opts.join_fields_with,
        "tokenizer": opts.tokenizer,
        "tokenizer_backend": opts.tokenizer_backend,
        "special_tokens": tokenizer.special_tokens,
        "vocab_size": tokenizer.vocab_size,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "dtype": np.dtype(dtype).name,
        "shard_tokens": opts.shard_tokens,
        "min_doc_tokens": opts.min_doc_tokens,
        "max_doc_tokens": opts.max_doc_tokens,
        "seed": opts.seed,
        "shuffle_files": opts.shuffle_files,
        "source_format": parquet_source.SOURCE_FORMAT,
        "num_workers": num_workers,
        "shard_mode": opts.shard_mode,
    }
    if opts.image_field is not None:
        identity.update(
            {
                "image_field": opts.image_field,
                "image_tokenizer": opts.image_tokenizer,
                "image_tokenizer_fingerprint": image_tokenizer_fingerprint,
                "image_token_offset": image_token_offset,
            }
        )
    return identity


def load_resume_state(
    dest: str,
    prefix: str,
    rank: int,
    run_identity: dict,
    shard_names: Sequence[str] | None = None,
) -> tuple[int, Cursor | None]:
    """
    Recover where worker ``rank`` stopped, so a rerun continues instead of duplicating.

    Reads this rank's highest-numbered marker, checks its fingerprint matches this run, and
    returns the source cursor that shard recorded.

    :param dest: Destination root.
    :param prefix: Shard directory relative to ``dest``.
    :param rank: This worker's index.
    :param run_identity: This run's fingerprint, checked against the stored one.
    :param shard_names: A listing collected by the parent, avoiding one remote listing per worker.

    :returns: The next shard index and the source cursor to resume from, or ``None`` to start at
        the beginning.

    :raises RuntimeError: If the existing shards were written with incompatible settings or by
        the previous document-order reader.
    """
    highest_index, highest_marker = -1, None
    names = shard_names if shard_names is not None else _list_shard_dir(dest, prefix)
    for name in names:
        match = MARKER_NAME_RE.match(name)
        if match and int(match.group(1)) == rank and int(match.group(2)) > highest_index:
            highest_index = int(match.group(2))
            highest_marker = str(join_path(join_path(dest, prefix), name))
    if highest_marker is None:
        return 0, None

    marker = _read_json(highest_marker)
    marker.setdefault("tokenizer_backend", "tokenizers")
    marker.setdefault("special_tokens", {})
    # Every key must appear and agree; an older marker missing a key is not a match.
    differences = {
        key: (marker.get(key, "<absent>"), value)
        for key, value in run_identity.items()
        if marker.get(key, "<absent>") != value
    }
    if differences:
        detail = ", ".join(
            f"{key}: existing {old!r} vs this run {new!r}"
            for key, (old, new) in sorted(differences.items())
        )
        raise RuntimeError(
            f"'{highest_marker}' was written with different settings, so continuing would mix "
            f"incompatible data ({detail}). Write to a different --tokenize.version=or "
            "--tokenize.prefix."
        )
    try:
        cursor = Cursor.from_dict(marker.get("source_cursor"))
    except ValueError as e:
        raise RuntimeError(
            f"'{highest_marker}' was written by the previous document-order reader, so it "
            "cannot be resumed by the parquet reader. Write to a different "
            "--tokenize.version or --tokenize.prefix."
        ) from e
    log.info(
        "[rank %d] resuming after part %d at file #%d row %d (%s rows consumed)",
        rank,
        highest_index,
        cursor.file_index,
        cursor.row_offset,
        f"{cursor.stream_row:,}",
    )
    return highest_index + 1, cursor


###########################
## worker                ##
###########################


def configure_logging() -> None:
    """Set up log output. Called in the parent and again in every (spawned) worker process."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s [%(levelname)s]: %(message)s",
        force=True,
    )
    for noisy in (
        "httpx",
        "httpcore",
        "huggingface_hub",
        "filelock",
        "urllib3",
        "datasets",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@dataclass(frozen=True)
class WorkerInput:
    """Values the parent resolved once and every worker needs.

    :param files: Source files, already discovered and ordered by the parent.
    :param shard_names: Existing shard names at the destination, for the resume check. ``None``
        lists them inside each worker, which is only reasonable for single-worker tests.
    :param upload_queue: Optional queue for deferred HF bucket uploads.
    :param upload_failed: Optional event set when the parent uploader fails.
    :param staging_dir: Optional shared directory for deferred shard files.
    """

    files: Sequence[str]
    shard_names: Sequence[str] | None = None
    upload_queue: Any = None
    upload_failed: Any = None
    staging_dir: str | None = None


def _peak_rss_mb() -> float:
    """Return this process's peak resident memory in MiB."""
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 1024


def run_worker(
    rank: int,
    num_workers: int,
    opts: TokenizeConfig,
    work: WorkerInput,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """
    Consume one slice of the source and write its shards. Intended to run in a worker process.

    :param rank: This worker's index, which selects its source slice and names its shards.
    :param num_workers: Total number of workers.
    :param opts: Parsed command line options.
    :param work: Parent-resolved files, existing shard names, and upload plumbing.

    :returns: The worker's counters and the marker payload of each shard it wrote.
    """
    faulthandler.enable()  # Print Python stacks for native crashes such as SIGSEGV/SIGBUS.
    configure_logging()  # spawned workers do not inherit the parent's logging config
    # Keep default fatal-signal handlers: exceptions raised by a signal handler can be
    # swallowed during generator cleanup, leaving a supposedly terminated worker alive.
    log.info("[rank %d] worker up (pid %d)", rank, os.getpid())
    if opts.tokenizer_backend == "bytes":
        adapter = ByteTokenizerAdapter(opts.special_tokens)
    else:
        adapter_class = (
            TiktokenAdapter if opts.tokenizer_backend == "tiktoken" else TokenizerAdapter
        )
        adapter = adapter_class(opts.tokenizer)
    tokenizer = build_tokenizer_config(
        adapter,
        opts.tokenizer,
        eos_token_id=opts.eos_token_id,
        pad_token_id=opts.pad_token_id,
    )
    dtype = resolve_dtype(tokenizer, opts.dtype)
    eos_id = int(tokenizer.eos_token_id)
    image_tokenizer = None
    image_token_offset: int | None = None
    if opts.image_field is not None:
        from lobotomy.tokenize.image_tokenizer import (
            OpenMAGVIT2Tokenizer,
            resolve_image_token_offset,
        )

        image_token_offset = resolve_image_token_offset(adapter)
        log.info("[rank %d] loading image tokenizer '%s'", rank, opts.image_tokenizer)
        image_tokenizer = OpenMAGVIT2Tokenizer(opts.image_tokenizer, device=opts.image_device)
    run_identity = build_run_identity(
        opts,
        tokenizer,
        dtype,
        num_workers,
        image_tokenizer_fingerprint=(
            image_tokenizer.fingerprint if image_tokenizer is not None else None
        ),
        image_token_offset=image_token_offset,
    )
    run_identity["tokenizer_fingerprint"] = adapter.fingerprint
    template = ChatTemplate(adapter, opts.templating) if opts.templating.format == "chat" else None
    if template is not None:
        run_identity["template_version"] = 3
        run_identity["template_token_ids"] = template.token_ids
        run_identity["document_boundaries"] = "metadata"

    upload_queue = work.upload_queue
    upload_failed = work.upload_failed
    counters = {
        "docs_written": 0,
        "tokens_written": 0,
        "shards_written": 0,
        "skipped_short": 0,
        "skipped_long": 0,
        "skipped_empty": 0,
        "skipped_invalid": 0,
        "rows_seen": 0,
    }
    stats: list[dict[str, Any]] = []

    part_index, start_cursor = load_resume_state(
        opts.dest, opts.prefix, rank, run_identity, shard_names=work.shard_names
    )
    log.info(
        "[rank %d] starting at part %d, vocab_size=%d, eos=%d, dtype=%s",
        rank,
        part_index,
        tokenizer.vocab_size,
        eos_id,
        np.dtype(dtype).name,
    )

    source = open_source(opts, work.files, rank, num_workers)
    log.info(
        "[rank %d] source ready: %d file(s), %s columns, %s sharding, resuming %s",
        rank,
        len(source.order),
        source.columns,
        opts.shard_mode,
        "at start"
        if start_cursor is None
        else f"at file #{start_cursor.file_index} row {start_cursor.row_offset}",
    )

    if image_tokenizer is not None and template is not None:
        raise ValueError("Image tokenization cannot be combined with chat templating")
    builder = ShardBuilder(opts.shard_tokens, dtype)
    pending: list[str] = []
    pending_images: list[Any] = []
    pending_cursors: list[Cursor] = []
    rows_processed: Cursor | None = start_cursor
    last_cursor: Cursor | None = start_cursor
    if image_tokenizer is not None:
        log.info(
            "[rank %d] image mode: field=%s, device=%s, tokens_per_image=%d",
            rank,
            opts.image_field,
            image_tokenizer.device,
            image_tokenizer.tokens_per_image,
        )
    log.info(
        "[rank %d] starting iteration (encode_batch_size=%d, shard_tokens=%d, min_doc=%d, "
        "max_doc=%d, peak_rss=%.0f MiB)",
        rank,
        opts.encode_batch_size,
        opts.shard_tokens,
        opts.min_doc_tokens,
        opts.max_doc_tokens,
        _peak_rss_mb(),
    )

    def check_uploader() -> None:
        """Stop tokenization promptly if the parent uploader has failed."""
        if upload_failed is not None and upload_failed.is_set():
            raise RuntimeError("parent HF bucket uploader stopped")

    def flush() -> None:
        nonlocal part_index
        check_uploader()
        if builder.num_docs == 0:
            return
        if rows_processed is None:
            raise RuntimeError("a written shard has no source cursor")
        chunks, offsets = builder.take()
        sample = None
        if opts.store_sample:
            remaining = int(offsets[0, 1])
            sample_ids = []
            for chunk in chunks:
                count = min(remaining, chunk.size)
                sample_ids.extend(chunk[:count].tolist())
                remaining -= count
                if remaining == 0:
                    break
            sample = (sample_ids, adapter.decode(sample_ids)[:400])
        payload = flush_shard(
            chunks,
            offsets,
            dest=str(opts.dest),
            prefix=opts.prefix,
            rank=rank,
            part_index=part_index,
            source_cursor=rows_processed,
            run_identity=run_identity,
            sample=sample,
            staging_dir=work.staging_dir,
        )
        staged_files = payload.pop("_staged_files", None)
        if staged_files is not None:
            if upload_queue is None or upload_failed is None:
                raise RuntimeError("staged shard has no parent uploader")
            if not _put_upload_message(
                upload_queue,
                upload_failed,
                {
                    "kind": "shard",
                    "rank": rank,
                    "part_index": part_index,
                    "files": staged_files,
                },
            ):
                raise RuntimeError("parent HF bucket uploader stopped")
        stats.append(payload)
        counters["shards_written"] += 1
        num_tokens = int(payload["num_tokens"])
        counters["tokens_written"] += num_tokens
        log.info(
            "[rank %d] %s part %d: %s tokens, %s documents, peak_rss=%.0f MiB",
            rank,
            "staged" if staged_files is not None else "wrote",
            part_index,
            f"{num_tokens:,}",
            f"{offsets.shape[0]:,}",
            _peak_rss_mb(),
        )
        part_index += 1

    def record_invalid(cursor: Cursor, exc: Exception, kind: str) -> None:
        counters["skipped_invalid"] += 1
        if counters["skipped_invalid"] <= 10 or counters["skipped_invalid"] % 1000 == 0:
            log.warning(
                "[rank %d] skipping invalid %s at source row %d (%d invalid so far): %s",
                rank,
                kind,
                cursor.stream_row,
                counters["skipped_invalid"],
                exc,
            )

    def encode_pending() -> None:
        """Encode the buffered rows, stopping as soon as ``--tokenize.max_examples`` is reached."""
        nonlocal rows_processed
        if image_tokenizer is None:
            batches = (
                template.encode_batch(pending, opts.encode_batch_bytes)
                if template is not None
                else adapter.encode_batch(pending, opts.encode_batch_bytes)
            )
            for source_cursor, ids in zip(pending_cursors, batches, strict=True):
                rows_processed = source_cursor
                if len(ids) < opts.min_doc_tokens:
                    counters["skipped_short"] += 1
                elif len(ids) > opts.max_doc_tokens:
                    counters["skipped_long"] += 1
                else:
                    builder.add(ids if template is not None else [*ids, eos_id])
                    counters["docs_written"] += 1
                    if builder.full():
                        flush()
                    if done():
                        break
            pending.clear()
            pending_images.clear()
            pending_cursors.clear()
            return

        if image_token_offset is None:
            raise RuntimeError("image tokenizer is loaded without a token offset")
        results = _read_images(pending_images, opts.image_fetch_workers)
        valid_indices: list[int] = []
        valid_images = []
        for index, (image, error) in enumerate(results):
            if error is not None:
                record_invalid(pending_cursors[index], error, "image")
                continue
            valid_indices.append(index)
            valid_images.append(image)
        if valid_indices:
            captions = [pending[index] for index in valid_indices]
            caption_batches = adapter.encode_batch(captions, opts.encode_batch_bytes)
            code_batches = image_tokenizer.encode_images(valid_images)
            pad_id = int(tokenizer.pad_token_id)
            for index, caption_ids, codes in zip(
                valid_indices, caption_batches, code_batches, strict=True
            ):
                if len(codes) != image_tokenizer.tokens_per_image:
                    raise RuntimeError(
                        f"image encoder returned {len(codes)} tokens, expected "
                        f"{image_tokenizer.tokens_per_image}"
                    )
                rows_processed = pending_cursors[index]
                ids = [
                    *caption_ids,
                    pad_id,
                    *(image_token_offset + int(code) for code in codes),
                    eos_id,
                ]
                if len(ids) < opts.min_doc_tokens:
                    counters["skipped_short"] += 1
                elif len(ids) > opts.max_doc_tokens:
                    counters["skipped_long"] += 1
                else:
                    builder.add(ids)
                    counters["docs_written"] += 1
                    if builder.full():
                        flush()
                    if done():
                        break
        pending.clear()
        pending_images.clear()
        pending_cursors.clear()

    def done() -> bool:
        return opts.max_examples is not None and counters["docs_written"] >= opts.max_examples

    first_row = True
    for cursor, row in source.iter_rows(start_cursor):
        if upload_failed is not None and counters["rows_seen"] % 1000 == 0:
            check_uploader()
        if first_row:
            log.info("[rank %d] first row received, entering main loop", rank)
            first_row = False
        last_cursor = cursor
        counters["rows_seen"] += 1
        try:
            text = (
                template.prepare(row)
                if template is not None
                else _row_text(row, opts.text_fields, opts.join_fields_with)
            )
        except MissingTemplateTokenError:
            raise
        except (TypeError, ValueError) as exc:
            record_invalid(cursor, exc, "conversation" if template is not None else "document")
            continue
        if text is None:
            counters["skipped_empty"] += 1
            continue
        pending.append(text)
        pending_images.append(row.get(opts.image_field) if opts.image_field is not None else None)
        pending_cursors.append(cursor)
        batch_limit = (
            opts.image_batch_size if image_tokenizer is not None else opts.encode_batch_size
        )
        if len(pending) >= batch_limit:
            encode_pending()
            if done():
                break
        if counters["rows_seen"] % 5000 == 0:
            log.info(
                "[rank %d] progress: %d rows, %d docs written, %d shards, peak_rss=%.0f MiB",
                rank,
                counters["rows_seen"],
                counters["docs_written"],
                counters["shards_written"],
                _peak_rss_mb(),
            )
    if pending and not done():
        encode_pending()

    if not done():
        rows_processed = last_cursor
    flush()
    if (
        upload_queue is not None
        and upload_failed is not None
        and not _put_upload_message(
            upload_queue,
            upload_failed,
            {"kind": "done", "rank": rank},
        )
    ):
        raise RuntimeError("parent HF bucket uploader stopped")
    log.info("[rank %d] finished, peak_rss=%.0f MiB", rank, _peak_rss_mb())
    return counters, stats


###########################
## cli                   ##
###########################


def get_parser() -> DottedParser:
    """Describe the tokenizer's dotted configuration fields."""
    return DottedParser(
        __doc__ or "Tokenize a streaming dataset",
        epilog=config_help(TokenizeConfig(), "tokenize"),
    )


def finalize_opts(opts: TokenizeConfig) -> TokenizeConfig:
    """
    Fill in derived options and validate the ones the user gave.

    :param opts: The typed configuration, modified in place.

    :returns: ``opts``.
    """
    if opts.label is None:
        opts.label = (
            re.sub(r"[^A-Za-z0-9._-]+", "-", Path(opts.dataset.rstrip("/")).name).strip("-")
            or "dataset"
        )

    if opts.tokenizer_backend == "bytes":
        opts.tokenizer = "utf8-bytes-v1"
    if opts.prefix is None:
        tokenizer_dir = opts.tokenizer.rstrip("/").rsplit("/", 1)[-1]
        opts.prefix = f"preprocessed/{opts.label}/{opts.version}/{tokenizer_dir}"
    opts.prefix = opts.prefix.strip("/")
    if opts.prefix.count("/") < 1:
        raise SystemExit("--tokenize.prefix should be at least two path segments deep, for safety")

    if opts.num_workers < 1:
        raise SystemExit("--tokenize.num_workers=must be at least 1")
    if opts.upload_batch_shards < 1:
        raise SystemExit("--tokenize.upload_batch_shards must be at least 1")
    if opts.shard_tokens < 1000:
        raise SystemExit("--tokenize.shard_tokens=is implausibly small")
    if opts.max_doc_tokens >= opts.shard_tokens:
        raise SystemExit("--tokenize.max_doc_tokens must be smaller than --tokenize.shard_tokens")
    if opts.min_doc_tokens < 1:
        raise SystemExit("--tokenize.min_doc_tokens=must be at least 1")
    if opts.parquet_batch_size < 1:
        raise SystemExit("--tokenize.parquet_batch_size must be at least 1")
    if opts.encode_batch_bytes < 1:
        raise SystemExit("--tokenize.encode_batch_bytes must be at least 1")
    if opts.encode_batch_size < 1:
        raise SystemExit("--tokenize.encode_batch_size must be at least 1")
    if opts.image_batch_size < 1:
        raise SystemExit("--tokenize.image_batch_size must be at least 1")
    if opts.image_fetch_workers < 1:
        raise SystemExit("--tokenize.image_fetch_workers must be at least 1")
    if opts.image_field is not None and opts.templating.format != "text":
        raise SystemExit(
            "--tokenize.image_field can only be used with tokenize.templating.format=text"
        )
    if opts.max_examples is not None and opts.max_examples < 1:
        raise SystemExit("--tokenize.max_examples must be at least 1")

    opts.dest = str(opts.dest).rstrip("/")
    if opts.manifest is None:
        opts.manifest = f"{opts.label}-mix-manifest.txt"
    return opts


def complete_shards(dest: str, prefix: str) -> list[tuple[int, int]]:
    """
    Enumerate the shards at ``dest/prefix`` that are backed by a completion marker.

    :param dest: Destination root.
    :param prefix: Shard directory relative to ``dest``.

    :returns: Sorted ``(rank, part_index)`` pairs for shards whose marker and token array are both
        present.
    """
    names = set(_list_shard_dir(dest, prefix))
    marked = set()
    for name in names:
        match = MARKER_NAME_RE.match(name)
        if match:
            marked.add((int(match.group(1)), int(match.group(2))))
    return sorted(pair for pair in marked if f"part-{pair[0]:02d}-{pair[1]:05d}.npy" in names)


def _container_diagnostics(root: Path = Path("/sys/fs/cgroup")) -> dict[str, str]:
    """Read best-effort container resource counters without requiring host privileges."""
    result = {}
    # Standard namespaced cgroup mounts, including the older v1 controller layout.
    for name in (
        "memory.current",
        "memory.max",
        "memory.peak",
        "memory.events",
        "pids.current",
        "pids.max",
        "pids.events",
        "memory/memory.usage_in_bytes",
        "memory/memory.limit_in_bytes",
        "memory/memory.max_usage_in_bytes",
        "memory/memory.failcnt",
        "memory/memory.oom_control",
        "pids/pids.current",
        "pids/pids.max",
    ):
        try:
            result[name] = (root / name).read_text().strip().replace("\n", "; ")
        except OSError:
            continue
    try:
        # Read-only check of shared-memory capacity; nothing is written to this path.
        usage = shutil.disk_usage("/dev/shm")  # noqa: S108
        result["/dev/shm bytes"] = (  # noqa: S108
            f"total={usage.total} used={usage.used} free={usage.free}"
        )
    except OSError:
        pass
    return result


def _worker_failure_message(error: BaseException, before: dict[str, str]) -> str:
    """Report accessible resource evidence, preserving the pre-run counter baseline."""
    after = _container_diagnostics()
    lines = [
        f"a worker process died without reporting an error ({error}).",
        "",
        "Container diagnostics (memory values are bytes):",
    ]
    lines.extend(
        (
            f"  {name}: before={before.get(name, 'unavailable')} | "
            f"after={after.get(name, 'unavailable')}"
        )
        for name in sorted(before.keys() | after.keys())
    )
    if not before and not after:
        lines.append("  Resource counters are unavailable in this container.")
    lines.extend(
        [
            "",
            "An increase in memory.events oom_kill records an OOM kill in the visible cgroup;",
            "it does not identify the killed process. An unchanged counter does not rule out",
            (
                "other causes or OOM events outside the visible cgroup. Look above for "
                "native crash stacks."
            ),
            "SIGTERM may also be pool cleanup after another worker died, not the original failure.",
            "",
            "The run logs the largest sampled parquet row group and an estimate of per-worker",
            "memory; --tokenize.parquet_batch_size cannot reduce it.",
            "",
            (
                "To isolate resource pressure, try --tokenize.num_workers=1 "
                "with a NEW --tokenize.prefix."
            ),
            "--tokenize.num_workers is part of the resume identity; do not change it when",
            "resuming existing shards. Rerun unchanged options to resume.",
        ]
    )
    available = parquet_source.available_memory_bytes()
    if available is not None:
        lines.append(f"Available system memory now: {available / 2**30:.1f} GiB.")
    return "\n".join(lines)


@contextmanager
def _worker_pool(num_workers: int) -> Iterator[cf.ProcessPoolExecutor]:
    """Stop remaining workers on failure instead of waiting for their streams to finish."""
    pool = cf.ProcessPoolExecutor(max_workers=num_workers, mp_context=mp.get_context("spawn"))
    try:
        yield pool
    except BaseException:
        # Python 3.14 exposes kill_workers(); older versions require access to the processes.
        # Kill before shutdown: cancelling futures alone cannot stop running stream readers.
        if hasattr(pool, "kill_workers"):
            pool.kill_workers()
        else:
            processes = list((pool._processes or {}).values())  # noqa: SLF001
            for process in processes:
                # The executor may already have reaped a failed worker.
                with suppress(ProcessLookupError):
                    process.kill()
            pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)


def run_workers(
    opts: TokenizeConfig,
    *,
    files: Sequence[str],
    shard_names: Sequence[str],
    upload_queue: Any = None,
    upload_failed: Any = None,
    staging_dir: str | None = None,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Run all tokenizer workers and aggregate their counters."""
    resources_before = _container_diagnostics()
    log.info("container resources before workers: %s", resources_before)
    work = WorkerInput(files, shard_names, upload_queue, upload_failed, staging_dir)
    with _worker_pool(opts.num_workers) as pool:
        futures = [
            pool.submit(run_worker, rank, opts.num_workers, opts, work)
            for rank in range(opts.num_workers)
        ]
        totals: dict[str, int] = {}
        all_stats: list[dict[str, Any]] = []
        for future in cf.as_completed(futures):
            try:
                counters, stats = future.result()
            except cf.process.BrokenProcessPool as e:
                if upload_failed is not None:
                    upload_failed.set()
                raise SystemExit(_worker_failure_message(e, resources_before)) from e
            except BaseException:
                if upload_failed is not None:
                    upload_failed.set()
                raise
            all_stats.extend(stats)
            for name, value in counters.items():
                totals[name] = totals.get(name, 0) + value
    return totals, all_stats


def main() -> None:
    """Tokenize a parquet dataset into OLMo-core shards at ``--tokenize.dest``."""
    args = get_parser().parse_args()
    opts = finalize_opts(parse_config(args))
    if args.dry_run:
        import rich

        rich.print(opts)
        return
    configure_logging()

    # Discovery is one cheap metadata request set, and doing it once keeps the worker pool from
    # repeating it and lets the memory estimate run before anything large is allocated.
    files = parquet_source.discover_files(opts)
    opts.shard_mode = choose_shard_mode(opts, len(files), opts.num_workers)
    log.info(
        "tokenizer=%s -> %s/%s: %d worker(s) over %d parquet file(s) (%s sharding), "
        "%d tokens per shard",
        opts.tokenizer,
        opts.dest,
        opts.prefix,
        opts.num_workers,
        len(files),
        opts.shard_mode,
        opts.shard_tokens,
    )
    report_source_memory(opts, files, opts.num_workers)

    # One listing is enough for all workers' resume checks. It also prevents a large worker pool
    # from issuing the same HF metadata request concurrently before tokenization even starts.
    shard_names = _list_shard_dir(str(opts.dest), opts.prefix)

    # Spawn (not the fork default): the workers load the tokenizer and stream data themselves, and
    # forking a parent that has already touched ``datasets``/HF hub state risks hung or dying
    # children. A worker that dies without reporting leaves every future broken at once.
    if _is_hf_bucket(str(opts.dest)):
        with (
            tempfile.TemporaryDirectory(prefix="tokenize-hf-stage-") as staging_dir,
            mp.Manager() as manager,
        ):
            upload_queue = manager.Queue(maxsize=max(1, opts.upload_batch_shards * 2))
            upload_failed = manager.Event()
            uploader = HfBucketBatchUploader(
                upload_queue,
                upload_failed,
                str(opts.dest),
                opts.num_workers,
                opts.upload_batch_shards,
            )
            uploader.start()
            try:
                _, all_stats = run_workers(
                    opts,
                    files=files,
                    shard_names=shard_names,
                    upload_queue=upload_queue,
                    upload_failed=upload_failed,
                    staging_dir=staging_dir,
                )
                uploader.join()
            except BaseException as worker_error:
                upload_failed.set()
                try:
                    uploader.join()
                except BaseException as uploader_error:
                    raise uploader_error from worker_error
                raise
    else:
        _totals, all_stats = run_workers(opts, files=files, shard_names=shard_names)

    # The manifest is built from the destination rather than from this run's writes, so a resumed
    # run still describes every shard in the prefix instead of only its own additions.
    manifest_path = Path(opts.manifest)
    shards = complete_shards(str(opts.dest), opts.prefix)
    lines = [
        f"{opts.label},{opts.prefix}/part-{rank:02d}-{index:05d}.npy" for rank, index in shards
    ]
    if lines:
        manifest_path.write_text("\n".join(lines) + "\n")
        _publish(manifest_path, str(join_path(opts.dest, f"{opts.label}-mix-manifest.txt")))
    else:
        log.warning("no completed shards found at '%s'", join_path(opts.dest, opts.prefix))

    if not all_stats:
        if shards:
            log.info("nothing new to tokenize; %d shard(s) already complete", len(shards))
        else:
            raise SystemExit("nothing was written; check the filters and the dataset fields")


if __name__ == "__main__":
    main()
