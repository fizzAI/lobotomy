"""Typed configuration for the streaming tokenizer CLI."""

from dataclasses import dataclass, field
from typing import Literal

from lobotomy.config import Config
from lobotomy.config.command_line import CliArgs, assignments, merge
from lobotomy.tokenize.templating import TemplatingConfig


@dataclass
class TokenizeConfig(Config):
    """Streaming, tokenization, shard publication, and resume settings."""

    templating: TemplatingConfig = field(default_factory=TemplatingConfig)
    dataset: str = ""
    dataset_config: str | None = None
    split: str = "train"
    text_fields: list[str] = field(default_factory=lambda: ["text"])
    join_fields_with: str = "\n"
    image_field: str | None = None
    """Column containing an HF image object, image bytes, path, or image URL."""

    image_tokenizer: str = "TencentARC/Open-MAGVIT2-Tokenizer-16384-Pretrain"
    """Open-MAGVIT2 checkpoint repository identifier or local checkpoint path."""

    image_device: str = "auto"
    image_batch_size: int = 16
    image_fetch_workers: int = 8
    trust_remote_code: bool = False
    tokenizer: str = "allenai/dolma2-tokenizer"
    tokenizer_backend: Literal["tokenizers", "tiktoken", "bytes"] = "tokenizers"
    special_tokens: dict[str, int] = field(default_factory=dict)
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    dtype: Literal["uint8", "uint16", "uint32", "uint64"] | None = None
    dest: str = ""
    label: str | None = None
    version: str = "v0.1"
    prefix: str | None = None
    shard_tokens: int = 200_000_000
    max_doc_tokens: int = 32_768
    min_doc_tokens: int = 4
    max_examples: int | None = None
    encode_batch_size: int = 512
    encode_batch_bytes: int = 4 * 1024 * 1024
    parquet_batch_size: int = 256
    shuffle_files: bool = True
    seed: int = 34521
    num_workers: int = 1
    upload_batch_shards: int = 8
    row_sharding: bool = False
    store_sample: bool = True
    manifest: str | None = None
    # Resolved only during execution, never a user override.
    shard_mode: str | None = field(default=None, init=False)


def parse_config(args: CliArgs) -> TokenizeConfig:
    """Decode tokenizer assignments without accessing datasets or destinations."""
    values = assignments(args.overrides)
    for key in values:
        if not key.startswith("tokenize.") or key == "tokenize.shard_mode":
            raise ValueError(f"Unknown configuration field: {key}")
    config = merge(TokenizeConfig(), {k[9:]: v for k, v in values.items()})
    if not config.dataset or not config.dest:
        raise ValueError("Set --tokenize.dataset=NAME and --tokenize.dest=PATH")
    if not config.text_fields or any(not name for name in config.text_fields):
        raise ValueError("tokenize.text_fields must contain at least one field name")
    if config.image_field == "":
        raise ValueError("tokenize.image_field must not be empty")
    if config.image_field is not None:
        if config.templating.format != "text":
            raise ValueError(
                "tokenize.image_field can only be used with tokenize.templating.format=text"
            )
        if config.tokenizer_backend == "bytes":
            raise ValueError("tokenize.image_field requires a tokenizer with image tokens")
        if not config.image_tokenizer:
            raise ValueError("tokenize.image_tokenizer must not be empty")
    if config.image_batch_size < 1:
        raise ValueError("tokenize.image_batch_size must be at least 1")
    if config.image_fetch_workers < 1:
        raise ValueError("tokenize.image_fetch_workers must be at least 1")
    if not config.templating.messages_field:
        raise ValueError("tokenize.templating.messages_field must not be empty")
    if config.templating.reasoning_field == "":
        raise ValueError("tokenize.templating.reasoning_field must not be empty")
    if config.templating.format != "chat" and (
        config.templating.parse_reasoning_tags or config.templating.reasoning_field is not None
    ):
        raise ValueError(
            "tokenize.templating.parse_reasoning_tags and tokenize.templating.reasoning_field "
            "require tokenize.templating.format=chat"
        )
    return config
