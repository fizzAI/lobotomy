import dataclasses
import logging
from dataclasses import dataclass
from typing import ClassVar, List, Optional, Type

from lobotomy.io.aliases import PathOrStr
from lobotomy.config import Config
from lobotomy.config.exceptions import OLMoConfigurationError

from .instance_source import (
    ConcatenatedInstanceSource,
    Instance,
    InstanceSource,
    InstanceSourceConfig,
)
from .mixing_source import MixingSourceBase, MixingSpecValidation
from .sampling_instance_source import SamplingInstanceSource
from .utils import SEED_NOT_SET, format_token_count, resolve_seed

log = logging.getLogger(__name__)


@dataclass
class MixingInstanceSourceSpecConfig(MixingSpecValidation, Config):
    """Config for :class:`MixingInstanceSourceSpec`."""

    source: InstanceSourceConfig
    ratio: float
    max_repetition_factor: float = 1.0
    label: Optional[str] = None

    def build(self, work_dir: PathOrStr) -> "MixingInstanceSourceSpec":
        return MixingInstanceSourceSpec(
            source=self.source.build(work_dir),
            ratio=self.ratio,
            max_repetition_factor=self.max_repetition_factor,
            label=self.label,
        )


@dataclass
class MixingInstanceSourceConfig(InstanceSourceConfig):
    """A config for :class:`MixingInstanceSource`."""

    source_specs: List[MixingInstanceSourceSpecConfig]
    """Mixing source specs."""
    seed: Optional[int] = dataclasses.field(default_factory=lambda: resolve_seed(SEED_NOT_SET))
    """A random seed for sampling."""
    label: Optional[str] = None
    """An optional label for this source."""
    num_tokens: Optional[int] = None
    """An optional target number of tokens for the mixed source."""
    num_instances: Optional[int] = None
    """An optional target number of instances for the mixed source."""

    def build(self, work_dir: PathOrStr) -> "MixingInstanceSource":  # type: ignore[override]
        source_specs = [spec.build(work_dir) for spec in self.source_specs]
        return MixingInstanceSource(
            *source_specs,
            work_dir=work_dir,
            seed=self.seed,
            label=self.label,
            num_tokens=self.num_tokens,
            num_instances=self.num_instances,
        )


@dataclass
class MixingInstanceSourceSpec(MixingSpecValidation):
    """Defines a source and its associated mixing ratio for :class:`MixingInstanceSource`."""

    Config: ClassVar[Type["MixingInstanceSourceSpecConfig"]] = MixingInstanceSourceSpecConfig
    """The config class for this spec."""

    source: InstanceSource
    """The source."""
    ratio: float
    """
    The relative target ratio for this source. If the ratios across all source specs don't sum
    to 1.0 then they'll be normalized.
    """
    max_repetition_factor: float = 1.0
    """
    The maximum amount of repetition allowed, expressed as a factor greater than or equal to 1.0.
    A factor of 1.0 means no repetition is allowed. A factor of 2.0 means each instance could be
    repeated at most once (i.e., seen twice).
    """
    label: Optional[str] = None
    """An optional label for this source."""


class MixingInstanceSource(MixingSourceBase, InstanceSource):
    """
    An instance source for mixing other instance sources together with arbitrary ratios.
    Sampling within each source is done using :class:`SamplingInstanceSource`, which samples
    whole instances.

    .. seealso::
        - :class:`MixingTokenSource` for mixing token sources in a way that's agnostic of document
          boundaries.
        - :class:`MixingDocumentSource` for mixing document sources by sampling whole documents.

    .. important::
        Sampling is done in a way that minimizes the number of dropped instances while
        matching the target ratios and respecting the :data:`MixingInstanceSourceSpec.max_repetition_factor`
        values.

        If neither ``num_tokens`` nor ``num_instances`` is specified, then the number of instances
        this source produces will always be less than or equal to the sum of instances across
        all of its immediate children defined in the ``source_specs``.

        If ``num_tokens`` or ``num_instances`` is specified, this class will try to match that size
        but may raise an :class:`~lobotomy.config.exceptions.OLMoConfigurationError` if it's not possible
        with the given ``max_repetition_factor`` values.

    :param source_specs: The sources and how to sample from them.
    :param num_tokens: An optional target number of tokens for the mixed source.
        Mutually exclusive with ``num_instances``.
    :param num_instances: An optional target number of instances for the mixed source.
        Mutually exclusive with ``num_tokens``.
    """

    Config: ClassVar[Type[MixingInstanceSourceConfig]] = MixingInstanceSourceConfig
    """The config class for this source."""

    Spec = MixingInstanceSourceSpec
    """The mixing spec class for this source."""

    DISPLAY_ICON = "\uf074"

    sampling_source_class = SamplingInstanceSource
    concatenated_source_class = ConcatenatedInstanceSource
    mixture_noun = "instance"

    def __init__(
        self,
        *source_specs: MixingInstanceSourceSpec,
        work_dir: PathOrStr,
        seed: Optional[int] = SEED_NOT_SET,
        label: Optional[str] = None,
        num_tokens: Optional[int] = None,
        num_instances: Optional[int] = None,
    ):
        if not source_specs:
            raise OLMoConfigurationError("At least one source spec must be provided.")

        first = source_specs[0].source
        super().__init__(
            work_dir=work_dir,
            sequence_length=first.sequence_length,
            max_sequence_length=first.max_sequence_length,
            label=label,
        )

        if (
            num_tokens is not None
            and num_instances is not None
            and num_tokens != num_instances * self.sequence_length
        ):
            raise OLMoConfigurationError("`num_tokens` and `num_instances` are mutually exclusive")
        elif num_instances is not None:
            num_tokens = num_instances * self.sequence_length

        self._build_mixed_source(
            source_specs, work_dir=work_dir, seed=seed, num_tokens=num_tokens
        )

    def _validate_sources(self, sources) -> None:
        sequence_length = sources[0].sequence_length
        max_sequence_length = sources[0].max_sequence_length
        for source in sources:
            if source.sequence_length != sequence_length:
                raise OLMoConfigurationError("All sources must have the same sequence length.")
            if source.max_sequence_length != max_sequence_length:
                raise OLMoConfigurationError("All sources must have the same max sequence length.")

    def _unit_count(self, source) -> int:
        return source.num_tokens

    def _summary_line(self, index, source, sampled_source, spec) -> str:
        share = 100 * len(sampled_source) / len(self)
        return (
            f" ❯ {share:0.3f}% {spec.label or ('source ' + str(index))}, "
            f"{len(sampled_source):,d} sampled instances "
            f"({format_token_count(sampled_source.num_tokens)} tokens) from "
            f"{len(source):,d} source instances ({format_token_count(source.num_tokens)} tokens)"
        )

    def _summary_total(self) -> str:
        return f"Total: {len(self):,d} instances ({format_token_count(self.num_tokens)} tokens)"

    def __len__(self) -> int:
        return len(self._source)

    def __getitem__(self, idx: int) -> Instance:
        return self._source[idx]