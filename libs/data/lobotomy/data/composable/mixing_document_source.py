import dataclasses
import logging
from dataclasses import dataclass
from typing import ClassVar, Iterable, List, Optional, Type

from lobotomy.io.aliases import PathOrStr
from lobotomy.config import Config

from .mixing_source import MixingSourceBase, MixingSpecValidation
from .sampling_document_source import SamplingDocumentSource
from .token_source import (
    ConcatenatedDocumentSource,
    DocumentSource,
    DocumentSourceConfig,
    TokenRange,
)
from .utils import SEED_NOT_SET, resolve_seed

log = logging.getLogger(__name__)


@dataclass
class MixingDocumentSourceSpecConfig(MixingSpecValidation, Config):
    """Config for :class:`MixingDocumentSourceSpec`."""

    source: DocumentSourceConfig
    ratio: float
    max_repetition_factor: float = 1.0
    label: Optional[str] = None

    def build(self, work_dir: PathOrStr) -> "MixingDocumentSourceSpec":
        sources = self.source.build(work_dir)
        source = (
            sources[0]
            if len(sources) == 1
            else ConcatenatedDocumentSource(*sources, work_dir=work_dir)
        )
        return MixingDocumentSourceSpec(
            source=source,
            ratio=self.ratio,
            max_repetition_factor=self.max_repetition_factor,
            label=self.label,
        )


@dataclass
class MixingDocumentSourceConfig(DocumentSourceConfig):
    """A config for :class:`MixingDocumentSource`."""

    source_specs: List[MixingDocumentSourceSpecConfig]
    """Mixing source specs."""
    seed: Optional[int] = dataclasses.field(default_factory=lambda: resolve_seed(SEED_NOT_SET))
    """A random seed for sampling."""
    label: Optional[str] = None
    """An optional label for this source."""
    num_tokens: Optional[int] = None
    """An optional target number of tokens for the mixed source."""

    def build(self, work_dir: PathOrStr) -> List["MixingDocumentSource"]:  # type: ignore[override]
        source_specs = [spec.build(work_dir) for spec in self.source_specs]
        return [
            MixingDocumentSource(
                *source_specs,
                work_dir=work_dir,
                seed=self.seed,
                label=self.label,
                num_tokens=self.num_tokens,
            )
        ]


@dataclass
class MixingDocumentSourceSpec(MixingSpecValidation):
    """Defines a source and its associated mixing ratio for :class:`MixingDocumentSource`."""

    Config: ClassVar[Type["MixingDocumentSourceSpecConfig"]] = MixingDocumentSourceSpecConfig
    """The config class for this spec."""

    source: DocumentSource
    """The source."""
    ratio: float
    """
    The relative target ratio for this source. If the ratios across all source specs don't sum
    to 1.0 then they'll be normalized.
    """
    max_repetition_factor: float = 1.0
    """
    The maximum amount of repetition allowed, expressed as a factor greater than or equal to 1.0.
    A factor of 1.0 means no repetition is allowed. A factor of 2.0 means each document could be
    repeated at most once (i.e., seen twice).
    """
    label: Optional[str] = None
    """An optional label for this source."""


class MixingDocumentSource(MixingSourceBase, DocumentSource):
    """
    A document source for mixing other document sources together with arbitrary ratios.
    Sampling within each source is done using :class:`SamplingDocumentSource`, which samples
    whole documents.

    .. seealso::
        - :class:`MixingTokenSource` for mixing token sources in a way that's agnostic of document
          boundaries.
        - :class:`MixingInstanceSource` for mixing instance sources.

    .. important::
        Sampling is done in a way that minimizes the number of dropped and repeated tokens while
        matching the target ratios and respecting the :data:`MixingDocumentSourceSpec.max_repetition_factor`
        values.

        If ``num_tokens`` is not specified, then the number of tokens this source produces will always
        be less than or equal to the sum of tokens across all of its immediate children defined in
        the ``source_specs``.

        If ``num_tokens`` is specified, this class will try to match that size
        but may raise an :class:`~lobotomy.config.exceptions.OLMoConfigurationError` if it's not possible
        with the given ``max_repetition_factor`` values.

    :param source_specs: The sources and how to sample from them.
    :param num_tokens: An optional target number of tokens for the mixed source.
    """

    Config = MixingDocumentSourceConfig
    """The config class for this source."""

    Spec = MixingDocumentSourceSpec
    """The mixing spec class for this source."""

    DISPLAY_ICON = "\uf074"

    sampling_source_class = SamplingDocumentSource
    concatenated_source_class = ConcatenatedDocumentSource
    mixture_noun = "document"

    def __init__(
        self,
        *source_specs: MixingDocumentSourceSpec,
        work_dir: PathOrStr,
        seed: Optional[int] = SEED_NOT_SET,
        label: Optional[str] = None,
        num_tokens: Optional[int] = None,
    ):
        super().__init__(work_dir=work_dir, label=label)
        self._build_mixed_source(
            source_specs, work_dir=work_dir, seed=seed, num_tokens=num_tokens
        )

    @property
    def num_tokens(self) -> int:
        return self._source.num_tokens

    def get_token_range(self, start_idx: int, end_idx: int) -> TokenRange:
        return self._source.get_token_range(start_idx, end_idx)

    def get_document_offsets(self) -> Iterable[tuple[int, int]]:
        return self._source.get_document_offsets()