from dataclasses import dataclass, field
from typing import Protocol

from lobotomy.config import Config, StrEnum

__all__ = [
    "TokenizerConfig",
    "TokenizerLike",
    "TokenizerName",
]


class TokenizerLike(Protocol):
    eos_token_id: int

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


class TokenizerName(StrEnum):
    """
    An enumeration of tokenizer identifiers commonly used OLMo researchers.
    """

    dolma2 = "allenai/dolma2-tokenizer"
    """
    The dolma2 tokenizer.
    """

    dolma2_sigdig = "allenai/dolma2-tokenizer-sigdig"
    """
    The R2L dolma2 tokenizer.
    """

    gpt_neox_olmo_dolma_v1_5 = "allenai/gpt-neox-olmo-dolma-v1_5"
    """
    A modified GPT NeoX tokenizer.
    """

    gpt2 = "gpt2"
    """
    The base GPT2 tokenizer.
    """

    rambley_v1_16k = "glossia/Rambley-Tokenizer-v1-16k"
    """
    The 16k Rambley Tokenizer v1.
    """

    rambley_v1_8k = "glossia/Rambley-Tokenizer-v1-8k"
    """
    The 8k Rambley Tokenizer v1.
    """

    rambley_image_lm_v1_32k = "glossia/Rambley-Image-LM-Tokenizer-v1-32k"
    """
    The 32k Rambley Image LM Tokenizer v1.
    """


@dataclass
class TokenizerConfig(Config):
    """
    A configuration class that represents a tokenizer.
    """

    vocab_size: int
    """
    The vocab size.
    """

    eos_token_id: int
    """
    The end-of-sentence token ID.
    """

    pad_token_id: int
    """
    The padding token ID.
    """

    bos_token_id: int | None = None
    """
    The begin-of-sentence token ID.
    """

    identifier: str | None = None
    """
    The identifier of the tokenizer. Could be a path or HuggingFace identifier.
    """

    backend: str = "hf"
    special_tokens: dict[str, int] = field(default_factory=dict)

    @classmethod
    def bytes(cls, special_tokens: dict[str, int] | None = None) -> "TokenizerConfig":
        from .byte_tokenizer import ByteTokenizer

        tokenizer = ByteTokenizer(special_tokens)
        return cls(
            vocab_size=tokenizer.vocab_size,
            eos_token_id=256,
            pad_token_id=257,
            bos_token_id=None,
            identifier="utf8-bytes-v1",
            backend="bytes",
            special_tokens=tokenizer.special_tokens,
        )

    def build(self):
        if self.backend == "bytes":
            from .byte_tokenizer import ByteTokenizer

            tokenizer = ByteTokenizer(self.special_tokens)
            if (self.vocab_size, self.eos_token_id, self.pad_token_id) != (
                tokenizer.vocab_size,
                256,
                257,
            ):
                raise ValueError("Byte tokenizer metadata does not match its vocabulary")
            return tokenizer
        raise ValueError("Use the consumer's HF adapter for non-byte tokenizers")

    def padded_vocab_size(self, pad_multiple: int = 128) -> int:
        """
        Returns the vocab size padded to be a multiple of ``pad_multiple``.
        This is useful to set model embeddings to this number to increase throughput.
        """
        return pad_multiple * ((self.vocab_size + pad_multiple - 1) // pad_multiple)

    @classmethod
    def dolma2(cls) -> "TokenizerConfig":
        """
        Get a :data:`~TokenizerName.dolma2` tokenizer config.
        """
        return cls(
            vocab_size=100278,
            eos_token_id=100257,
            pad_token_id=100277,
            identifier=TokenizerName.dolma2,
        )

    @classmethod
    def dolma2_sigdig(cls) -> "TokenizerConfig":
        """
        Get a :data:`~TokenizerName.dolma2_sigdig` tokenizer config.
        """
        return cls(
            vocab_size=100278,
            eos_token_id=100257,
            pad_token_id=100277,
            bos_token_id=100257,
            identifier=TokenizerName.dolma2_sigdig,
        )

    @classmethod
    def gpt_neox_olmo_dolma_v1_5(cls) -> "TokenizerConfig":
        """
        Get a :data:`~TokenizerName.gpt_neox_olmo_dolma_v1_5` tokenizer config.
        """
        return cls(
            vocab_size=50280,
            eos_token_id=50279,
            pad_token_id=1,
            identifier=TokenizerName.gpt_neox_olmo_dolma_v1_5,
        )

    @classmethod
    def gpt2(cls) -> "TokenizerConfig":
        """
        Get a :data:`~TokenizerName.gpt2` tokenizer config.
        """
        return cls(
            vocab_size=50257,
            eos_token_id=50256,
            bos_token_id=50256,
            pad_token_id=50256,
            identifier=TokenizerName.gpt2,
        )

    @classmethod
    def rambley_v1_16k(cls) -> "TokenizerConfig":
        """
        Get a :data:`~TokenizerName.rambley_v1_16k` tokenizer config.

        Documents use an EOS separator without a BOS prefix, matching the streaming tokenizer.
        """
        return cls(
            vocab_size=16384,
            eos_token_id=16001,
            pad_token_id=16002,
            bos_token_id=None,
            identifier=TokenizerName.rambley_v1_16k,
        )

    @classmethod
    def rambley_v1_8k(cls) -> "TokenizerConfig":
        """
        Get a :data:`~TokenizerName.rambley_v1_8k` tokenizer config.

        Documents use an EOS separator without a BOS prefix, matching the streaming tokenizer.
        """
        return cls(
            vocab_size=8384,
            eos_token_id=8001,
            pad_token_id=8002,
            bos_token_id=None,
            identifier=TokenizerName.rambley_v1_8k,
        )

    @classmethod
    def rambley_image_lm_v1_32k(cls) -> "TokenizerConfig":
        """
        Get a :data:`~TokenizerName.rambley_image_lm_v1_32k` tokenizer config.

        Documents use an EOS separator without a BOS prefix, matching the streaming tokenizer.
        """
        return cls(
            vocab_size=32768,
            eos_token_id=16001,
            pad_token_id=16002,
            bos_token_id=None,
            identifier=TokenizerName.rambley_image_lm_v1_32k,
        )

    @classmethod
    def from_hf(cls, identifier: str) -> "TokenizerConfig":
        """
        Initialize a tokenizer config from a model or tokenizer on HuggingFace.

        :param identifier: The HF model identifier, e.g. "meta-llama/Llama-3.2-1B".
        """
        if identifier == TokenizerName.rambley_v1_16k:
            return cls.rambley_v1_16k()
        if identifier == TokenizerName.rambley_v1_8k:
            return cls.rambley_v1_8k()
        if identifier == TokenizerName.rambley_image_lm_v1_32k:
            return cls.rambley_image_lm_v1_32k()

        import json

        from cached_path import cached_path

        try:
            config_path = cached_path(f"hf://{identifier}/config.json")
        except FileNotFoundError:
            config_path = cached_path(f"hf://{identifier}/tokenizer_config.json")

        with config_path.open() as f:
            config = json.load(f)

        return cls(
            vocab_size=config["vocab_size"],
            eos_token_id=config["eos_token_id"],
            pad_token_id=config.get("pad_token_id", config["eos_token_id"]),
            bos_token_id=config.get("bos_token_id"),
            identifier=identifier,
        )
