"""Patch and token batches sharing a single checkpointable raw-block ordering."""

import math
from collections.abc import Iterable
from typing import Any

import torch

from .data_loader import DataLoaderBase, NumpyFSLDataLoader, TextDataLoaderBase


class PatchDataLoader(TextDataLoaderBase):
    """Read long blocks normally, then split unconsumed blocks into token windows.

    The wrapped loader must produce ``patch_size`` times the baseline raw batch.
    Checkpoints retain the pre-fetch loader state and window offset, so a partially
    consumed block is reconstructed independently on every data parallel rank.
    """

    def __init__(self, source: NumpyFSLDataLoader, *, patch_size: int, patch_steps: int):
        if patch_size < 2 or patch_steps < 0:
            raise ValueError("Expected patch_size >= 2 and patch_steps >= 0")
        if source.dataset.sequence_length % patch_size or source.global_batch_size % patch_size:
            raise ValueError("Raw sequence length and batch must be divisible by patch_size")
        super().__init__(
            collator=source.collator,
            work_dir=source.work_dir,
            global_batch_size=source.global_batch_size // patch_size,
            dp_world_size=source.dp_world_size,
            dp_rank=source.dp_rank,
            fs_local_rank=source.fs_local_rank,
        )
        self.source = source
        self.patch_size = patch_size
        self.patch_steps = patch_steps
        self.steps = 0
        self.window = 0
        self._pending_state: dict[str, Any] | None = None
        self._source_template = source.state_dict()

    @property
    def global_batch_size(self) -> int:
        """Return the constant model-position budget per optimizer step."""
        return self._global_batch_size

    @global_batch_size.setter
    def global_batch_size(self, value: int):
        del value
        raise ValueError("Batch-size scheduling is not supported with patch training")

    def __iter__(self):
        """Yield objective batches without imposing a constant raw batch size."""
        for batch in DataLoaderBase.__iter__(self):
            self.tokens_processed += self.global_num_tokens_in_batch(batch)
            yield batch

    def get_steps_for_tokens(self, tokens: int, *, start_step: int = 0) -> int:
        """Resolve a raw-token duration across the objective boundary."""
        patches = max(self.patch_steps - start_step, 0)
        patch_tokens = patches * self.patch_size * self.global_batch_size
        if tokens <= patch_tokens:
            return math.ceil(tokens / (self.patch_size * self.global_batch_size))
        return patches + math.ceil((tokens - patch_tokens) / self.global_batch_size)

    def get_token_count_for_steps(self, steps: int, *, start_step: int = 0) -> int:
        """Count raw tokens across a range of optimizer steps."""
        patches = min(steps, max(self.patch_steps - start_step, 0))
        return (patches * self.patch_size + steps - patches) * self.global_batch_size

    @property
    def total_batches(self) -> int:
        """Return this epoch's batches, accounting for the remaining patch phase."""
        remaining_blocks = self.source.total_batches - self.source.batches_processed
        if self._pending_state is not None:
            remaining_blocks += 1
        patches = min(max(self.patch_steps - self.steps, 0), remaining_blocks)
        remaining = patches + (remaining_blocks - patches) * self.patch_size - self.window
        return self.batches_processed + remaining

    def _source_cursor(self) -> dict[str, Any]:
        return dict(
            self._source_template,
            batches_processed=self.source.batches_processed,
            tokens_processed=self.source.tokens_processed,
            epoch=self.source.epoch,
            seed=self.source.seed,
        )

    def state_dict(self) -> dict[str, Any]:
        """Save the raw-block cursor and any partially consumed token window."""
        return {
            "source": self._pending_state or self._source_cursor(),
            "patch_size": self.patch_size,
            "patch_steps": self.patch_steps,
            "steps": self.steps,
            "window": self.window,
            "batches_processed": self.batches_processed,
            "tokens_processed": self.tokens_processed,
        }

    def load_state_dict(self, state_dict: dict[str, Any]):
        """Restore a cursor only when the patch schedule agrees with the checkpoint."""
        for key in ("patch_size", "patch_steps"):
            if state_dict[key] != getattr(self, key):
                raise ValueError(f"Checkpoint {key} differs from the configured patch schedule")
        self.source.load_state_dict(state_dict["source"])
        self._epoch = self.source.epoch
        self.steps = state_dict["steps"]
        self.window = state_dict["window"]
        self.batches_processed = state_dict["batches_processed"]
        self.tokens_processed = state_dict["tokens_processed"]
        self._pending_state = None

    def reshuffle(self, epoch: int | None = None, **kwargs):
        """Delegate shuffling to the underlying raw-block loader."""
        self.source.reshuffle(epoch, **kwargs)
        self._epoch = self.source.epoch

    def reset(self):
        """Start a new epoch while retaining global objective progress."""
        super().reset()
        self.source.reset()
        self.window = 0
        self._pending_state = None

    def _iter_batches(self) -> Iterable[dict[str, Any]]:
        iterator = iter(self.source)
        while True:
            before = self._source_cursor()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            if "attention_mask" not in batch and self.source.dataset.pads_instances:
                batch["attention_mask"] = batch["input_ids"] != self.source.dataset.pad_token_id
            if self.steps < self.patch_steps:
                self.steps += 1
                yield batch
            else:
                self._pending_state = before
                for window in range(self.window, self.patch_size):
                    result = self._token_window(batch, window)
                    self.window = window + 1
                    self.steps += 1
                    if self.window == self.patch_size:
                        self.window = 0
                        self._pending_state = None
                    yield result

    def _token_window(self, batch: dict[str, Any], window: int) -> dict[str, Any]:
        raw_length = batch["input_ids"].shape[1]
        length = raw_length // self.patch_size
        result = {}
        for key, value in batch.items():
            if key in ("doc_lens", "max_doc_lens"):
                continue
            if isinstance(value, torch.Tensor) and value.ndim >= 2 and value.shape[1] == raw_length:
                result[key] = value[:, window * length : (window + 1) * length].contiguous()
            else:
                result[key] = value
        if "doc_lens" in batch:
            rows = []
            start, end = window * length, (window + 1) * length
            for lengths in batch["doc_lens"].tolist():
                offset, clipped = 0, []
                for doc_length in lengths:
                    overlap = max(0, min(offset + doc_length, end) - max(offset, start))
                    if overlap:
                        clipped.append(overlap)
                    offset += doc_length
                rows.append(clipped)
            max_docs = max(map(len, rows))
            result["doc_lens"] = torch.tensor(
                [row + [0] * (max_docs - len(row)) for row in rows], dtype=batch["doc_lens"].dtype
            )
            result["max_doc_lens"] = [max(row) for row in rows]
        return result

    def get_mock_batch(self) -> dict[str, Any]:
        """Return the current objective's dry-run shape without advancing the cursor."""
        batch = self.source.get_mock_batch()
        if "doc_lens" in batch:
            batch["doc_lens"] = torch.full(
                (batch["input_ids"].shape[0], 1), batch["input_ids"].shape[1], dtype=torch.int32
            )
            batch["max_doc_lens"] = [batch["input_ids"].shape[1]] * batch["input_ids"].shape[0]
        return batch if self.steps < self.patch_steps else self._token_window(batch, 0)

    def global_num_tokens_in_batch(self, batch: dict[str, Any]) -> int:
        """Count consumed raw tokens, including normal dataset padding."""
        return batch["input_ids"].numel() * self.dp_world_size
