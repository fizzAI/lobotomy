import dataclasses
import logging
from dataclasses import dataclass
from typing import ClassVar, List, Optional, Type

from lobotomy.io.aliases import PathOrStr
from lobotomy.config import Config

from .mixing_source import MixingSourceBase, MixingSpecValidation
from .sampling_token_source import SamplingTokenSource
from .token_source import (
    ConcatenatedTokenSource,
    TokenRange,
    TokenSource,
    TokenSourceConfig,
)
from .utils import SEED_NOT_SET, resolve_seed

log = logging.getLogger(__name__)


@dataclass
class MixingTokenSourceSpecConfig(MixingSpecValidation, Config):
    """Config for :class:`MixingTokenSourceSpec`."""

    source: TokenSourceConfig
    ratio: float
    max_repetition_factor: float = 1.0
    label: Optional[str] = None

    def build(self, work_dir: PathOrStr) -> "MixingTokenSourceSpec":
        sources = self.source.build(work_dir)
        source = (
            sources[0]
            if len(sources) == 1
            else ConcatenatedTokenSource(*sources, work_dir=work_dir)
        )
        return MixingTokenSourceSpec(
            source=source,
            ratio=self.ratio,
            max_repetition_factor=self.max_repetition_factor,
            label=self.label,
        )


@dataclass
class MixingTokenSourceConfig(TokenSourceConfig):
    """A config for :class:`MixingTokenSource`."""

    source_specs: List[MixingTokenSourceSpecConfig]
    """Mixing source specs."""
    seed: Optional[int] = dataclasses.field(default_factory=lambda: resolve_seed(SEED_NOT_SET))
    """A random seed for sampling."""
    label: Optional[str] = None
    """An optional label for this source."""
    num_tokens: Optional[int] = None
    """An optional target number of tokens for the mixed source."""

    def build(self, work_dir: PathOrStr) -> List["MixingTokenSource"]:  # type: ignore[override]
        source_specs = [spec.build(work_dir) for spec in self.source_specs]
        return [
            MixingTokenSource(
                *source_specs,
                work_dir=work_dir,
                seed=self.seed,
                label=self.label,
                num_tokens=self.num_tokens,
            )
        ]


@dataclass
class MixingTokenSourceSpec(MixingSpecValidation):
    """Defines a source and its associated mixing ratio for :class:`MixingTokenSource`."""

    Config: ClassVar[Type["MixingTokenSourceSpecConfig"]] = MixingTokenSourceSpecConfig
    """The config class for this spec."""

    source: TokenSource
    """The source."""
    ratio: float
    """
    The relative target ratio for this source. If the ratios across all source specs don't sum
    to 1.0 then they'll be normalized.
    """
    max_repetition_factor: float = 1.0
    """
    The maximum amount of repetition allowed, expressed as a factor greater than or equal to 1.0.
    A factor of 1.0 means no repetition is allowed. A factor of 2.0 means each token could be
    repeated at most once (i.e., seen twice).
    """
    label: Optional[str] = None
    """An optional label for this source."""


class MixingTokenSource(MixingSourceBase, TokenSource):
    """
    A token source for mixing other token sources together with arbitrary ratios.
    Sampling within each source is done using :class:`SamplingTokenSource`, which samples a consecutive
    chunk of tokens.

    .. seealso::
        - :class:`MixingDocumentSource` for mixing document sources by sampling whole documents.
        - :class:`MixingInstanceSource` for mixing instance sources.

    .. important::
        Sampling is done in a way that minimizes the number of dropped and repeated tokens while
        matching the target ratios and respecting the :data:`MixingTokenSourceSpec.max_repetition_factor`
        values.

        If ``num_tokens`` is not specified, then the number of tokens this source produces will always
        be less than or equal to the sum of tokens across all of its immediate children defined in
        the ``source_specs``.

        If ``num_tokens`` is specified, this class will try to match that size
        but may raise an :class:`~lobotomy.config.exceptions.OLMoConfigurationError` if it's not possible
        with the given ``max_repetition_factor`` values.

    :param source_specs: The sources and how to sample from them.
    :param num_tokens: An optional target number of tokens for the mixed source.

    .. warning::
        Generally you should prefer to use :class:`MixingDocumentSource` with random sampling
        (a seed provided) to preserve the distribution of child sources.
        This is a quick and dirty alternatively.
    """

    Config = MixingTokenSourceConfig
    """The config class for this source."""

    Spec = MixingTokenSourceSpec
    """The mixing spec class for this source."""

    DISPLAY_ICON = "\uf074"

    sampling_source_class = SamplingTokenSource
    concatenated_source_class = ConcatenatedTokenSource
    mixture_noun = "token"

    def __init__(
        self,
        *source_specs: MixingTokenSourceSpec,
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