"""Resumable random-prefix prompts from existing pretraining data loaders."""

import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.data import (
    DataLoaderBase,
    NumpyDataLoaderConfig,
    NumpyFSLDatasetConfig,
    TokenizerConfig,
)
from lobotomy.data.data_loader import DataLoaderConfig
from lobotomy.data.mixes import DataMixBase
from lobotomy.io.aliases import PathOrStr
from lobotomy.runtime.distributed import get_world_size


def _validate_lengths(sequence_length: int, min_prompt_length: int, max_prompt_length: int):
    if not 1 <= min_prompt_length <= max_prompt_length < sequence_length:
        raise OLMoConfigurationError(
            "require 1 <= min_prompt_length <= max_prompt_length < sequence_length"
        )


@DataLoaderConfig.register("rl_random_prefix")
@dataclass
class RandomPrefixDataLoaderConfig(DataLoaderConfig["RandomPrefixDataLoader"]):
    """Build random-prefix prompts from a fixed-length numpy pretraining dataset.

    ``global_batch_size`` counts candidate prompts, not tokens. Set
    ``max_prompt_length`` no higher than the model context budget minus its
    generation budget. Data reading, mixture resolution, and shuffling use the
    existing numpy loader. For other fixed-length loaders, construct the wrapper
    :class:`RandomPrefixDataLoader` directly.
    """

    dataset: NumpyFSLDatasetConfig
    global_batch_size: int
    max_prompt_length: int
    min_prompt_length: int = 1
    seed: int = 0
    num_workers: int = 0
    num_threads: int | None = None
    prefetch_factor: int | None = None
    respect_eos: bool = True
    """Sample within one EOS-delimited document fragment per source row."""

    def __post_init__(self, *args):
        del args  # Registrable supplies its 'type' InitVar.
        _validate_lengths(
            self.dataset.sequence_length, self.min_prompt_length, self.max_prompt_length
        )
        if self.global_batch_size < 1:
            raise OLMoConfigurationError("global_batch_size must be a positive prompt count")

    @classmethod
    def from_data_mix(
        cls,
        mix: str | DataMixBase,
        *,
        tokenizer: TokenizerConfig,
        mix_base_dir: str,
        sequence_length: int,
        global_batch_size: int,
        max_prompt_length: int,
        min_prompt_length: int = 1,
        seed: int = 0,
        num_workers: int = 0,
        respect_eos: bool = True,
        **dataset_kwargs: Any,
    ) -> "RandomPrefixDataLoaderConfig":
        """Resolve a pre-existing datamix through the usual numpy dataset config.

        :param dataset_kwargs: Additional dataset options, such as ``dtype``,
            ``source_permutation_seed``, or ``mix_override_roots``.
        """
        dataset = NumpyFSLDatasetConfig.from_data_mix(
            mix,
            tokenizer=tokenizer,
            mix_base_dir=mix_base_dir,
            sequence_length=sequence_length,
            **dataset_kwargs,
        )
        return cls(
            dataset=dataset,
            global_batch_size=global_batch_size,
            max_prompt_length=max_prompt_length,
            min_prompt_length=min_prompt_length,
            seed=seed,
            num_workers=num_workers,
            respect_eos=respect_eos,
        )

    def build(self, *, work_dir: PathOrStr) -> "RandomPrefixDataLoader":
        """Build a lazy token reader and adapt its batches into RL prompt records."""
        self.__post_init__()
        if get_world_size() != 1:
            raise OLMoConfigurationError("random-prefix RL data loading requires world size 1")
        source = NumpyDataLoaderConfig(
            global_batch_size=self.global_batch_size * self.dataset.sequence_length,
            seed=self.seed,
            work_dir=str(work_dir),
            num_workers=self.num_workers,
            num_threads=self.num_threads,
            prefetch_factor=self.prefetch_factor,
            target_device_type="cpu",
        ).build(self.dataset.build())
        return RandomPrefixDataLoader(
            source,
            sequence_length=self.dataset.sequence_length,
            min_prompt_length=self.min_prompt_length,
            max_prompt_length=self.max_prompt_length,
            seed=self.seed,
            eos_token_id=self.dataset.tokenizer.eos_token_id,
            respect_eos=self.respect_eos,
        )


class RandomPrefixDataLoader(DataLoaderBase):
    """Adapt existing fixed-length text batches into random unformatted prefixes.

    By default, each row supplies one randomly selected EOS-delimited document
    fragment long enough for a prompt. A random cutoff leaves at least one source
    token unused, which can be the document's EOS. Prompts never contain EOS or
    cross document boundaries. Rows without an eligible fragment are skipped.
    Fragments may begin midway through a document at a source window boundary.
    No BOS or chat template is added. Existing row metadata survives.

    :param source: A single-rank, unfiltered text loader whose batch size counts tokens.
    :param sequence_length: Source window width, used to convert tokens to prompt count.
    :param seed: Independent cutoff RNG seed. Its state is checkpointed separately
        from the source's shuffling/cursor state, unaffected by worker prefetch.
    :param eos_token_id: Document delimiter. Inferred from a numpy dataset or a
        composable loader's tokenizer when omitted.
    :param respect_eos: Set false to retain legacy packed-window prefix sampling.
    """

    def __init__(
        self,
        source: DataLoaderBase,
        *,
        sequence_length: int,
        max_prompt_length: int,
        min_prompt_length: int = 1,
        seed: int = 0,
        eos_token_id: int | None = None,
        respect_eos: bool = True,
    ):
        _validate_lengths(sequence_length, min_prompt_length, max_prompt_length)
        if get_world_size() != 1 or source.dp_world_size != 1:
            raise OLMoConfigurationError("random-prefix RL data loading requires world size 1")
        if source.global_batch_size < sequence_length or source.global_batch_size % sequence_length:
            raise OLMoConfigurationError(
                "source token batch size must be divisible by sequence_length"
            )
        self.source = source
        self.sequence_length = sequence_length
        self.min_prompt_length = min_prompt_length
        self.max_prompt_length = max_prompt_length
        self.seed = seed
        if respect_eos and eos_token_id is None:
            eos_token_id = getattr(getattr(source, "tokenizer", None), "eos_token_id", None)
            if eos_token_id is None:
                eos_token_id = getattr(getattr(source, "dataset", None), "eos_token_id", None)
        if respect_eos and eos_token_id is None:
            raise OLMoConfigurationError("EOS-aware prefix sampling requires eos_token_id")
        self.respect_eos = respect_eos
        self.eos_token_id = eos_token_id if respect_eos else None
        # Seeded prefix sampling, not secrets: resumes replay the same cutoffs.
        self._prefix_rng = random.Random(seed)  # noqa: S311
        super().__init__(
            work_dir=source.work_dir,
            global_batch_size=source.global_batch_size // sequence_length,
            fs_local_rank=source.fs_local_rank,
        )

    @property
    def global_batch_size(self) -> int:
        """Maximum candidate prompts per source batch, before skipping short documents."""
        return self._global_batch_size

    @global_batch_size.setter
    def global_batch_size(self, value: int):
        if value != self._global_batch_size:
            raise OLMoConfigurationError(
                "rebuild the source and prefix loader to change batch size"
            )

    @property
    def total_batches(self) -> int | None:
        """Upper bound on batches; source batches with no eligible documents are skipped."""
        return self.source.total_batches

    def batches_in_epoch(self, epoch: int) -> int | None:
        """Delegate epoch sizing to the source, including composable curricula."""
        return self.source.batches_in_epoch(epoch)

    def reshuffle(self, epoch: int | None = None, **kwargs):
        """Shuffle the source, reseeding cutoffs only when entering a new epoch."""
        self.source.reshuffle(epoch, **kwargs)
        source_epoch = self.source.epoch
        if self._epoch != source_epoch:
            self._prefix_rng.seed(self.seed + source_epoch)
        self._epoch = source_epoch

    def reset(self):
        """Reset both loaders after an epoch has been exhausted."""
        self.source.reset()
        super().reset()
        self._epoch = None

    def _prompts(self, batch: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        input_ids = batch["input_ids"].detach().cpu()
        if input_ids.ndim != 2 or input_ids.shape[1] != self.sequence_length:
            raise ValueError("random-prefix source must yield fixed-width 2D input_ids")
        if not 0 < len(input_ids) <= self.global_batch_size:
            raise ValueError("source batch does not match the configured prompt count")
        if (instance_mask := batch.get("instance_mask")) is not None and not instance_mask.all():
            raise ValueError("wrap an unfiltered source when generating random-prefix prompts")
        metadata = batch.get("metadata", [{} for _ in input_ids])
        if len(metadata) != len(input_ids):
            raise ValueError("source metadata must align with the token rows")
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.detach().cpu().bool()
            if attention_mask.shape != input_ids.shape:
                raise ValueError("source attention_mask must align with input_ids")
        prompts = []
        for i, source_row in enumerate(input_ids):
            row = source_row
            if attention_mask is not None:
                positions = attention_mask[i].nonzero().flatten()
                if len(positions) and positions[-1] - positions[0] + 1 != len(positions):
                    raise ValueError(
                        "source attention_mask must describe contiguous unpadded tokens"
                    )
                row = row[positions]
            if not len(row):
                raise ValueError("source row is too short for the minimum prefix and a cutoff")
            candidates = []
            boundaries = (
                ((row == self.eos_token_id).nonzero().flatten() + 1).tolist()
                if self.respect_eos
                else []
            )
            start = 0
            for end in [*boundaries, len(row)]:
                upper = min(self.max_prompt_length, end - start - 1)
                if upper >= self.min_prompt_length:
                    candidates.append((start, upper))
                start = end
            if not candidates:
                if not self.respect_eos:
                    raise ValueError("source row is too short for the minimum prefix and a cutoff")
                continue
            start, upper = rng.choice(candidates) if len(candidates) > 1 else candidates[0]
            cutoff = rng.randint(self.min_prompt_length, upper)
            prompts.append(
                {"input_ids": row[start : start + cutoff].tolist(), "metadata": dict(metadata[i])}
            )
        return {"prompts": prompts}

    def _iter_batches(self) -> Iterable[dict[str, Any]]:
        if self.source.global_batch_size != self.global_batch_size * self.sequence_length:
            raise OLMoConfigurationError("source batch size changed; rebuild the prefix loader")
        # PyTorch loader startup draws worker seeds from the global CPU RNG. Keep
        # those draws out of the policy's sampling stream, including on resume.
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            source_iterator = iter(self.source)
        read_any = False
        while True:
            with torch.device("cpu"), torch.random.fork_rng(devices=[]):
                batch = next(source_iterator, None)
            if batch is None:
                break
            read_any = True
            prompts = self._prompts(batch, self._prefix_rng)
            if prompts["prompts"]:
                yield prompts
        if read_any and self.batches_processed == 0:
            raise ValueError(
                "source has no EOS-delimited fragments long enough for min_prompt_length; "
                "lower the minimum prompt length"
            )

    def get_mock_batch(self) -> dict[str, Any]:
        """Convert a source mock batch without advancing either loader or cutoff RNG."""
        rng = random.Random()  # noqa: S311 - replays the seeded prefix RNG, no secrets
        rng.setstate(self._prefix_rng.getstate())
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            return self._prompts(self.source.get_mock_batch(), rng)

    def state_dict(self) -> dict[str, Any]:
        """Save source progress and cutoff randomness without materializing the corpus."""
        return {
            "source": self.source.state_dict(),
            "prefix_rng": self._prefix_rng.getstate(),
            "epoch": self._epoch,
            "batches_processed": self.batches_processed,
            "prefix_config": (
                self.sequence_length,
                self.min_prompt_length,
                self.max_prompt_length,
                self.seed,
                self.global_batch_size,
                self.eos_token_id,
                self.respect_eos,
            ),
        }

    def load_state_dict(self, state_dict: dict[str, Any]):
        """Resume exactly, rejecting changed prefix bounds, seeds, and source batching."""
        saved_config = tuple(state_dict["prefix_config"])
        if len(saved_config) == 5:
            saved_config += (None, False)  # Older loaders sampled packed windows.
        if saved_config != self.state_dict()["prefix_config"]:
            raise OLMoConfigurationError("random-prefix configuration changed since checkpoint")
        self.source.load_state_dict(state_dict["source"])
        self._prefix_rng.setstate(state_dict["prefix_rng"])
        self._epoch = state_dict["epoch"]
        self.batches_processed = state_dict["batches_processed"]
