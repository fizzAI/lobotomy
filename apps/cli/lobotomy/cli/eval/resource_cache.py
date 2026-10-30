"""Worker-scoped, reusable evaluation inputs with no model or metric state."""

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, TYPE_CHECKING

from lobotomy.data import NumpyDatasetConfig, NumpyPaddedFSLDataset, TokenizerConfig
from lobotomy.config.exceptions import OLMoConfigurationError

if TYPE_CHECKING:
    from lobotomy.eval import HFTokenizer

log = logging.getLogger(__name__)


class EvaluationResourceCache:
    """Reuse prepared LM datasets, tokenizers, and tokenized downstream task datasets.

    Scope this cache to sequential runs in a single worker/rank. Input data must
    remain immutable during its lifetime. Cache keys include tokenizer settings,
    source paths/content metadata, packing settings, and downstream task/context
    settings. Metrics, evaluators, data loaders, and samplers are never cached.
    """

    def __init__(self, work_dir: str | Path):
        self.work_dir = Path(work_dir)
        self._lm_datasets: dict[str, NumpyPaddedFSLDataset] = {}
        self._tokenizers: dict[str, Any] = {}
        self._tasks: dict[tuple, Any] = {}

    @staticmethod
    def _key(settings: dict) -> str:
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    def lm_dataset(self, config: NumpyDatasetConfig) -> NumpyPaddedFSLDataset:
        """Prepare a held-out dataset once, using a work path shared across proxy indices."""
        settings = config.as_config_dict()
        settings.pop("work_dir", None)
        key = self._key(settings)
        if key not in self._lm_datasets:
            shared = replace(config, work_dir=str(self.work_dir / "lm" / key))
            dataset = shared.build()
            if not isinstance(dataset, NumpyPaddedFSLDataset):
                raise OLMoConfigurationError("Evaluation cache requires a padded FSL dataset")
            dataset.prepare()
            self._lm_datasets[key] = dataset
        else:
            log.info("Reusing prepared LM evaluation dataset %s", key[:12])
        return self._lm_datasets[key]

    def tokenizer(self, config: TokenizerConfig) -> "HFTokenizer":
        """Load an HF tokenizer once for each identifier and special-token configuration."""
        from lobotomy.eval import HFTokenizer

        key = self._key(config.as_config_dict())
        if key not in self._tokenizers:
            self._tokenizers[key] = (
                config.build()
                if config.backend == "bytes"
                else HFTokenizer(
                    config.identifier,
                    pad_token_id=config.pad_token_id,
                    eos_token_id=config.eos_token_id,
                    bos_token_id=config.bos_token_id,
                )
            )
        return self._tokenizers[key]

    def downstream_dataset(
        self,
        tokenizer: "HFTokenizer",
        task: str,
        context_length: int | None,
        fixed_context_length: bool,
        build: Callable[[], Any],
    ) -> Any:
        """Build/tokenize task prompts once; callers create new metrics/loaders from the inputs."""
        # Keep the tokenizer alive with its task entry so object IDs cannot be recycled.
        key = (id(tokenizer), task, context_length, fixed_context_length)
        if key not in self._tasks:
            self._tasks[key] = (tokenizer, build())
        else:
            log.info("Reusing tokenized downstream evaluation task '%s'", task)
        return self._tasks[key][1]
