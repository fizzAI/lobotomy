import codecs
import hashlib
import json
from collections.abc import Iterable, Sequence


class ByteTokenizer:
    eos_token_id = 256
    pad_token_id = 257
    bos_token_id = 258
    structured_special_tokens = True

    def __init__(self, special_tokens: dict[str, int] | None = None):
        self.special_tokens = dict(special_tokens or {})
        if any(
            not isinstance(name, str) or not name or name in ("<|eos|>", "<|pad|>", "<|bos|>")
            for name in self.special_tokens
        ):
            raise ValueError("Additional special tokens need nonempty, non-reserved spellings")
        ids = list(self.special_tokens.values())
        if any(not isinstance(i, int) or i < 259 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Additional byte special tokens require distinct IDs >= 259")
        if sorted(ids) != list(range(259, 259 + len(ids))):
            raise ValueError("Additional byte special token IDs must be contiguous from 259")
        self.vocab_size = 259 + len(ids)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(
                {"version": 1, "special_tokens": self.special_tokens}, sort_keys=True
            ).encode()
        ).hexdigest()

    def encode_bytes(self, value: bytes) -> list[int]:
        return list(value)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = self.encode_bytes(text.encode("utf-8"))
        return [*ids, self.eos_token_id] if add_special_tokens else ids

    def encode_batch(
        self, texts: Iterable[str], add_special_tokens: bool = False, **kwargs
    ) -> list[list[int]]:
        del kwargs  # Accepted so callers can pass tokenizer options uniformly.
        return [self.encode(text, add_special_tokens) for text in texts]

    def decode_bytes(self, ids: Sequence[int], skip_special_tokens: bool = True) -> bytes:
        result = bytearray()
        names = {
            256: "<|eos|>",
            257: "<|pad|>",
            258: "<|bos|>",
            **{i: s for s, i in self.special_tokens.items()},
        }
        for raw_token in ids:
            token = int(raw_token)
            if 0 <= token < 256:
                result.append(token)
            elif token not in names:
                raise ValueError(f"Invalid byte token ID: {token}")
            elif not skip_special_tokens:
                result.extend(names[token].encode())
        return bytes(result)

    def decode(
        self, ids: Sequence[int], skip_special_tokens: bool = True, errors: str = "replace"
    ) -> str:
        return self.decode_bytes(ids, skip_special_tokens).decode("utf-8", errors=errors)

    def decode_batch(self, ids, skip_special_tokens: bool = True) -> list[str]:
        return [self.decode(row, skip_special_tokens) for row in ids]

    def token_to_id(self, text: str) -> int | None:
        return self.special_tokens.get(text)

    def guess_eos_token_id(self) -> int:
        return self.eos_token_id

    def incremental_decoder(self, errors: str = "replace"):
        return codecs.getincrementaldecoder("utf-8")(errors=errors)
