import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

from lobotomy.config import Config

if TYPE_CHECKING:
    from lobotomy.tokenize.tokenize_hf_stream import TokenizerAdapter


@dataclass
class TemplatingConfig(Config):
    format: Literal["text", "chat"] = "text"
    messages_field: str = "messages"
    parse_reasoning_tags: bool = False


class ChatTemplate:
    role_tokens: ClassVar[dict[str, str]] = {
        "system": "<|im_system|>",
        "user": "<|im_human|>",
        "assistant": "<|im_model|>",
    }

    def __init__(self, adapter: "TokenizerAdapter", config: TemplatingConfig):
        self.adapter = adapter
        self.config = config
        tokens = [*self.role_tokens.values(), "<|im_end|>"]
        if config.parse_reasoning_tags:
            tokens.extend(["<|think|>", "<|think_end|>"])
        self.token_ids: dict[str, int] = {}
        for token in tokens:
            token_id = adapter.token_to_id(token)
            if token_id is None or list(adapter.encode_batch([token])) != [[token_id]]:
                raise ValueError(f"Chat template requires a single token for {token!r}")
            self.token_ids[token] = token_id
        if len(set(self.token_ids.values())) != len(self.token_ids):
            raise ValueError("Chat control tokens must have distinct IDs")

    def prepare(self, row: dict) -> list[str | int]:
        messages = row.get(self.config.messages_field)
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Expected a nonempty message list in {self.config.messages_field!r}")
        parts: list[str | int] = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise TypeError(f"Message {index} must be an object")
            role, content = message.get("role"), message.get("content")
            if not isinstance(role, str) or role not in self.role_tokens:
                raise ValueError(f"Message {index} has unsupported role {role!r}")
            if not isinstance(content, str):
                raise TypeError(f"Message {index} content must be a string")
            parts.append(self.token_ids[self.role_tokens[role]])
            if role == "assistant" and self.config.parse_reasoning_tags:
                prefix_length = len(content) - len(content.lstrip())
                prefix, body = content[:prefix_length], content[prefix_length:]
                if (
                    not body.startswith("<think>")
                    or body.count("<think>") != 1
                    or body.count("</think>") != 1
                ):
                    raise ValueError(
                        f"Assistant message {index} requires one leading <think>...</think> block"
                    )
                reasoning, answer = body[len("<think>") :].split("</think>")
                parts.extend(
                    [
                        prefix.replace("\r", "").replace("\n", ""),
                        self.token_ids["<|think|>"],
                        reasoning.strip("\r\n"),
                        self.token_ids["<|think_end|>"],
                        answer.lstrip("\r\n"),
                    ]
                )
            else:
                parts.append(content)
            parts.append(self.token_ids["<|im_end|>"])
        return parts

    def encode_batch(self, documents: list[list[str | int]], max_bytes: int) -> Iterator[list[int]]:
        for parts in documents:
            if sum(sys.getsizeof(part) for part in parts) > max_bytes:
                raise ValueError("Conversation exceeds tokenize.encode_batch_bytes")
        spans = [part for parts in documents for part in parts if isinstance(part, str)]
        encoded = iter(self.adapter.encode_batch(spans, max_bytes))
        for parts in documents:
            ids = []
            for part in parts:
                ids.extend(next(encoded) if isinstance(part, str) else [part])
            yield ids
