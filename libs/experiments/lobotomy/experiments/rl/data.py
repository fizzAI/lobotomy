"""A small resumable, instance-sized prompt loader for local RL experiments."""

import hashlib
import json
import random
from collections.abc import Iterable, Sequence
from typing import Any

from lobotomy.data import DataLoaderBase
from lobotomy.io import PathOrStr


class RLPromptDataLoader(DataLoaderBase):
    """Load pretokenized prompt records, preserving arbitrary reward metadata.

    :param records: Dictionaries containing nonempty ``input_ids`` and optional
        ``metadata`` dictionaries. Apply chat templates before constructing records.
    :param global_batch_size: Number of candidate prompts per loader batch.
    :param shuffle: Shuffle deterministically by seed and epoch.

    Unlike token loaders, the final batch can be smaller. Records must be JSON
    serializable so their fingerprint can be checked on resume.
    """

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        *,
        work_dir: PathOrStr,
        global_batch_size: int,
        seed: int = 0,
        shuffle: bool = True,
    ):
        if global_batch_size < 1 or not records:
            raise ValueError("a positive batch size and nonempty prompt records are required")
        self.records = []
        for record in records:
            ids = list(record["input_ids"])
            if not ids or any(not isinstance(i, int) or i < 0 for i in ids):
                raise ValueError("prompt input_ids must be a nonempty list of nonnegative integers")
            metadata = record.get("metadata", {})
            if not isinstance(metadata, dict):
                raise TypeError("prompt metadata must be a dictionary")
            self.records.append({"input_ids": ids, "metadata": metadata})
        encoded = json.dumps(self.records, sort_keys=True).encode()
        self._fingerprint = hashlib.sha256(encoded).hexdigest()
        self.seed = seed
        self.shuffle = shuffle
        self._cursor = 0
        self._order = list(range(len(self.records)))
        super().__init__(work_dir=work_dir, global_batch_size=global_batch_size)

    @property
    def total_batches(self) -> int:
        """Number of candidate batches, including the partial final batch."""
        return (len(self.records) + self.global_batch_size - 1) // self.global_batch_size

    def reshuffle(self, epoch: int | None = None, **kwargs):
        """Reconstruct the epoch's deterministic order without resetting the cursor."""
        del kwargs
        self._epoch = epoch if epoch is not None else (self._epoch or 0) + 1
        self._order = list(range(len(self.records)))
        if self.shuffle:
            # Seeded epoch order, not secrets: the same seed must reproduce the same batches.
            random.Random(self.seed + self._epoch).shuffle(self._order)  # noqa: S311

    def _iter_batches(self) -> Iterable[dict[str, Any]]:
        while self._cursor < len(self.records):
            end = min(self._cursor + self.global_batch_size, len(self.records))
            prompts = [self.records[i] for i in self._order[self._cursor : end]]
            self._cursor = end
            yield {"prompts": prompts}

    def reset(self):
        """Reset the cursor at an epoch boundary."""
        super().reset()
        self._cursor = 0

    def state_dict(self) -> dict[str, Any]:
        """Save the cursor and configuration used to reconstruct the prompt order."""
        return {
            "cursor": self._cursor,
            "epoch": self._epoch,
            "batches_processed": self.batches_processed,
            "fingerprint": self._fingerprint,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "batch_size": self.global_batch_size,
        }

    def load_state_dict(self, state_dict: dict[str, Any]):
        """Restore progress, rejecting changed data or sampling configuration."""
        expected = self.state_dict()
        for key in ("fingerprint", "seed", "shuffle", "batch_size"):
            if state_dict[key] != expected[key]:
                raise ValueError(f"prompt loader {key} changed since checkpoint")
        self._cursor = state_dict["cursor"]
        if not 0 <= self._cursor <= len(self.records):
            raise ValueError("invalid prompt cursor")
        self.batches_processed = state_dict["batches_processed"]
        self.reshuffle(state_dict["epoch"])

    def get_mock_batch(self) -> dict[str, Any]:
        """Return a prompt without moving the cursor or sampling RNG."""
        return {"prompts": self.records[:1]}
