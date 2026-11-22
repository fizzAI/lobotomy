"""Plain next-token CE and BPB evaluation on Paloma sources."""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING

import datasets

from .c4 import C4English, C4Metric

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .tokenizer import Tokenizer

PALOMA_SOURCES = (
    "4chan_meta_sep",
    "c4_100_domains",
    "c4_en",
    "dolma-v1_5",
    "dolma_100_programing_languages",
    "dolma_100_subreddits",
    "falcon-refinedweb",
    "gab",
    "m2d2_s2orc_unsplit",
    "m2d2_wikipedia_unsplit",
    "manosphere_meta_sep",
    "mc4",
    "ptb",
    "redpajama",
    "twitterAAE_HELM_fixed",
    "wikitext_103",
)


class Paloma(C4English):
    """Score a deterministic prefix of each selected Paloma source.

    ``num_samples`` limits documents per source, before skipping empty text.
    Uses C4's chunking and corpus totals, not Paloma's full benchmark protocol.
    Authentication uses the saved Hugging Face token or HF_TOKEN by default.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        model_ctx_len: int = 2048,
        fixed_ctx_len: bool = False,
        num_samples: int = 1000,
        dataset_name: str | Sequence[str] | None = None,
        split: str = "val",
        token: str | bool | None = None,
    ):
        sources = PALOMA_SOURCES if dataset_name is None else dataset_name
        if isinstance(sources, str):
            sources = (sources,)
        self.sources = tuple(sources)
        if not self.sources or len(set(self.sources)) != len(self.sources):
            raise ValueError("Select at least one Paloma source, without duplicates")
        unknown = set(self.sources) - set(PALOMA_SOURCES)
        if unknown:
            raise ValueError(f"Unknown Paloma sources: {sorted(unknown)}")
        if split not in ("val", "test"):
            raise ValueError("Paloma split must be 'val' or 'test'")
        self.split = split
        self.token = token
        super().__init__(tokenizer, model_ctx_len, fixed_ctx_len, num_samples)

    def load_documents(self, num_samples: int):
        for source in self.sources:
            data = datasets.load_dataset(
                "allenai/paloma", source, split=self.split, streaming=True, token=self.token
            )
            yield from islice(data, num_samples)


PalomaMetric = C4Metric
