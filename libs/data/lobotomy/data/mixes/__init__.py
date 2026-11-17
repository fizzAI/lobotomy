import os
from abc import abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, List, Tuple

from lobotomy.config import StrEnum

from lobotomy.modeling.tokenizer import TokenizerName

__all__ = ["DataMixBase", "DataMix"]


class DataMixBase(StrEnum):
    """
    Base class for enumeration of data mixes.
    """

    @abstractmethod
    def build(self, base_dir: str, tokenizer: str) -> Tuple[List[str], List[str]]:
        """
        Construct the data mix.

        :param base_dir: Where the mix is stored, e.g. "s3://ai2-llm" or "/weka/oe-training-default/ai2-llm".
        :param tokenizer: The tokenizer identifier.

        :returns: A list of paths/URLs to the tokenized numpy data files in the mix and list
            of corresponding labels.
        """
        raise NotImplementedError


class DataMix(DataMixBase):
    """
    An enumeration of data mix names.
    """

    rambley_16k_pretrain_v1 = "rambley_16k/pretrain_v1"
    rambley_16k_pretrain_v1_1 = "rambley_16k/pretrain_v11"
    rambley_16k_pretrain_v1_2 = "rambley_16k/pretrain_v12"
    rambley_16k_hq_pretrain_v1 = "rambley_16k/hq_pretrain_v1"
    rambley_16k_pretrain_v2 = "rambley_16k/pretrain_v2"

    rambley_16k_decay_v1 = "rambley_16k/decay_v1"
    rambley_16k_synth_decay_v1 = "rambley_16k/synth_decay_v1"

    rambley_16k_instruct_no_tools_v1 = "rambley_16k/instruct-no-tools-v1"

    dclm_edu_1b = "rambley_16k/ablation_dclm-edu_1B"
    openwebtext2 = "rambley_16k/openwebtext2"

    # PPL evaluation samples from training data
    wildai_ppl_eval = "wildai-ppl-eval"

    @property
    def requires_rambley_tokenizer(self) -> bool:
        """Whether this mix requires the Rambley v1 16k tokenizer."""
        return (
            self is DataMix.rambley_16k_pretrain_v1 or
            self is DataMix.rambley_16k_pretrain_v1_1 or
            self is DataMix.rambley_16k_pretrain_v1_2 or
            self is DataMix.rambley_16k_pretrain_v2 or
            self is DataMix.rambley_16k_decay_v1 or
            self is DataMix.rambley_16k_synth_decay_v1 or
            self is DataMix.rambley_16k_hq_pretrain_v1 or
            self is DataMix.rambley_16k_instruct_no_tools_v1 or
            self is DataMix.dclm_edu_1b or
            self is DataMix.openwebtext2 or
            self is DataMix.wildai_ppl_eval
        )

    @classmethod
    def _missing_(cls, value: object) -> "DataMix | None":
        """Handle alias lookups."""
        # Aliases mapping
        aliases = {
        }

        # Check if the value is an alias
        if isinstance(value, str) and value in aliases:
            # Look up the real value and return the corresponding enum member
            real_value = aliases[value]
            for member in cls:
                if member.value == real_value:
                    return member
        return None

    def build(
        self, base_dir: str, tokenizer: str, *, override_roots: bool = False
    ) -> Tuple[List[str], List[str]]:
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
            tokenized_id = "dolma2-tokenizer"

        paths = []
        labels = []
        with _get_data_mix_path(self) as mix_path:
            with mix_path.open() as f:
                for line_num, line in enumerate(f):
                    line = line.strip()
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
            importlib_resources.files("lobotomy.data").joinpath(
                f"mixes/{name}.txt"
            )
        ) as path:
            yield path
    finally:
        pass
