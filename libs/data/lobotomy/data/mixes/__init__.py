from abc import abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from lobotomy.config import StrEnum
from lobotomy.modeling.tokenizer import TokenizerName

__all__ = ["DataMix", "DataMixBase"]

#: Mixes whose manifests expect the Rambley v1 16k tokenized shards.
_RAMBLEY_TOKENIZER_MIXES = frozenset(
    {
        "rambley_16k/pretrain_v1",
        "rambley_16k/pretrain_v11",
        "rambley_16k/pretrain_v12",
        "rambley_16k/hq_pretrain_v1",
        "rambley_16k/pretrain_v2",
        "rambley_16k/pretrain_v3",
        "rambley_16k/pretrain_v4",
        "rambley_16k/pretrain_v41",
        "rambley_16k/decay_v1",
        "rambley_16k/synth_decay_v1",
        "rambley_16k/instruct_v1",
        "rambley_16k/ablation_dclm-edu_1B",
        "rambley_16k/openwebtext2",
        "wildai-ppl-eval",
    }
)


class DataMixBase(StrEnum):
    """
    Base class for enumeration of data mixes.
    """

    @abstractmethod
    def build(self, base_dir: str, tokenizer: str) -> tuple[list[str], list[str]]:
        """
        Construct the data mix.

        :param base_dir: Where the mix is stored, e.g. "s3://ai2-llm" or
            "/weka/oe-training-default/ai2-llm".
        :param tokenizer: The tokenizer identifier.

        :returns: A list of paths/URLs to the tokenized numpy data files in the mix and list
            of corresponding labels.
        """
        raise NotImplementedError


class DataMix(DataMixBase):
    """
    An enumeration of data mix names.

    Each member names a manifest under ``lobotomy/data/mixes/<name>.txt``, one shard per
    line as either ``label,path`` or ``label,data_root,path``. Blank lines and lines
    starting with ``#`` are ignored, and ``{TOKENIZER}`` in a path is replaced with the
    directory name of the tokenized shards.
    """

    rambley_16k_pretrain_v1 = "rambley_16k/pretrain_v1"
    rambley_16k_pretrain_v1_1 = "rambley_16k/pretrain_v11"
    rambley_16k_pretrain_v1_2 = "rambley_16k/pretrain_v12"
    rambley_16k_hq_pretrain_v1 = "rambley_16k/hq_pretrain_v1"
    rambley_16k_pretrain_v2 = "rambley_16k/pretrain_v2"
    rambley_16k_pretrain_v3 = "rambley_16k/pretrain_v3"
    rambley_16k_pretrain_v4 = "rambley_16k/pretrain_v4"
    rambley_16k_pretrain_v4_1 = "rambley_16k/pretrain_v41"

    rambley_16k_decay_v1 = "rambley_16k/decay_v1"
    rambley_16k_synth_decay_v1 = "rambley_16k/synth_decay_v1"

    rambley_16k_instruct_v1 = "rambley_16k/instruct_v1"

    dclm_edu_1b = "rambley_16k/ablation_dclm-edu_1B"
    openwebtext2 = "rambley_16k/openwebtext2"

    # PPL evaluation samples from training data
    wildai_ppl_eval = "wildai-ppl-eval"

    @property
    def requires_rambley_tokenizer(self) -> bool:
        """Whether this mix requires the Rambley v1 16k tokenizer."""
        return self.value in _RAMBLEY_TOKENIZER_MIXES

    def build(
        self, base_dir: str, tokenizer: str, *, override_roots: bool = False
    ) -> tuple[list[str], list[str]]:
        if not base_dir.endswith("/"):
            base_dir = base_dir + "/"

        tokenizer_id: str = tokenizer
        if self.requires_rambley_tokenizer:
            if tokenizer != TokenizerName.rambley_v1_16k:
                raise ValueError(f"{self} requires the Rambley v1 16k tokenizer")
            tokenizer_id = "Rambley-Tokenizer-v1-16k"
        elif tokenizer == TokenizerName.gpt_neox_olmo_dolma_v1_5:
            tokenizer_id = "gpt-neox-olmo-dolma-v1_5"
        else:
            tokenizer_id = "dolma2-tokenizer"

        paths = []
        labels = []
        with _get_data_mix_path(self) as mix_path, mix_path.open() as f:
            for line_num, raw_line in enumerate(f):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",")
                if len(parts) == 2:
                    label, path = parts
                    data_root = base_dir
                elif len(parts) == 3:
                    label, data_root, path = parts
                    if override_roots:
                        data_root = base_dir
                    if not data_root.endswith("/"):
                        data_root = data_root + "/"
                else:
                    raise ValueError(
                        f"line {line_num + 1} in data mix '{self}' has {len(parts)} columns, "
                        "expected 2 (label,path) or 3 (label,data_root,path)"
                    )
                if "{TOKENIZER}" in path:
                    path = path.replace("{TOKENIZER}", tokenizer_id)
                paths.append(f"{data_root}{path}")
                labels.append(label)
        return paths, labels


@contextmanager
def _get_data_mix_path(name: str) -> Generator[Path, None, None]:
    import importlib_resources

    try:
        with importlib_resources.as_file(
            importlib_resources.files("lobotomy.data").joinpath(f"mixes/{name}.txt")
        ) as path:
            yield path
    finally:
        pass
