"""Sampling and summary logic shared by the mixing token, document, and instance sources."""

import functools as ft
import hashlib
import logging

from lobotomy.config.exceptions import OLMoConfigurationError

from .utils import SEED_NOT_SET, calculate_sample_sizes, format_token_count, resolve_seed

log = logging.getLogger(__name__)


def validate_mixing_spec(ratio: float, max_repetition_factor: float) -> None:
    if ratio <= 0:
        raise OLMoConfigurationError("Ratio must be greater than 0.")
    if max_repetition_factor < 1.0:
        raise OLMoConfigurationError("Max repetition must be at least 1.0.")


class MixingSpecValidation:
    """Ratio validation shared by a mixing spec and its config."""

    def __post_init__(self):
        validate_mixing_spec(self.ratio, self.max_repetition_factor)


class MixingSourceBase:
    """Construction and reporting shared by the three mixing source types.

    Subclasses set :attr:`sampling_source_class`, :attr:`concatenated_source_class`,
    and :attr:`mixture_noun`, then call :meth:`_build_mixed_source` from their own
    ``__init__`` after initializing the source base class.
    """

    sampling_source_class = None
    concatenated_source_class = None
    mixture_noun = "source"

    def _build_mixed_source(
        self,
        source_specs,
        *,
        work_dir,
        seed=SEED_NOT_SET,
        num_tokens=None,
    ) -> None:
        if not source_specs:
            raise OLMoConfigurationError("At least one source spec must be provided.")

        sources = [spec.source for spec in source_specs]
        self._validate_sources(sources)
        sample_sizes = calculate_sample_sizes(
            [self._unit_count(spec.source) for spec in source_specs],
            [spec.ratio for spec in source_specs],
            [spec.max_repetition_factor for spec in source_specs],
            target_size=num_tokens,
            labels=[
                spec.label or spec.source.label or str(i) for i, spec in enumerate(source_specs)
            ],
        )

        seed = resolve_seed(seed)
        sampled_sources = [
            self.sampling_source_class(
                spec.source,
                max_tokens=int(sample_size),
                work_dir=work_dir,
                seed=None if seed is None else seed + i,
                label=spec.label or spec.source.label,
            )
            for i, (spec, sample_size) in enumerate(zip(source_specs, sample_sizes, strict=False))
        ]
        self._source = self.concatenated_source_class(*sampled_sources, work_dir=work_dir)

        lines = [
            self._summary_line(i, source, sampled_source, spec)
            for i, (source, sampled_source, spec) in enumerate(
                zip(sources, self.sampled_sources, source_specs, strict=False)
            )
        ]
        lines.append(self._summary_total())
        log.info("Created %s mixture consisting of:\n%s", self.mixture_noun, "\n".join(lines))

    def _validate_sources(self, sources) -> None:
        """Check that the sources may be mixed, before sampling is set up."""
        del sources

    def _unit_count(self, source) -> int:
        return len(source)

    def _summary_line(self, index, source, sampled_source, spec) -> str:
        share = 100 * len(sampled_source) / len(self)
        return (
            f" ❯ {share:0.3f}% {spec.label or ('source ' + str(index))}, "
            f"{format_token_count(len(sampled_source))} sampled tokens from "
            f"{format_token_count(len(source))} source tokens"
        )

    def _summary_total(self) -> str:
        return f"Total: {format_token_count(self.num_tokens)} tokens"

    @property
    def sampled_sources(self):
        return self._source.sources

    def children(self):
        return self.sampled_sources

    @ft.cached_property
    def fingerprint(self) -> str:
        sha256_hash = hashlib.sha256()
        sha256_hash.update((f"class={self.__class__.__name__},source={self._source}").encode())
        return sha256_hash.hexdigest()
