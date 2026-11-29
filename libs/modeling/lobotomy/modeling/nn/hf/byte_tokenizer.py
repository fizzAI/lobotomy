"""Hugging Face adapter for the byte tokenizer.

The exported checkpoint has to run without the ``lobotomy`` packages installed, so
:func:`save_byte_tokenizer` writes a source copy of this module (and of
:mod:`lobotomy.modeling.byte_tokenizer`) next to the weights and points the config's
``auto_map`` at that copy.
"""

import json
from pathlib import Path
from typing import ClassVar

from transformers import PreTrainedTokenizer

import lobotomy.modeling.byte_tokenizer as byte_tokenizer_module
from lobotomy.modeling.byte_tokenizer import ByteTokenizer

__all__ = ["HFByteTokenizer", "save_byte_tokenizer"]

_AUTO_MAP = ["byte_tokenizer_hf.HFByteTokenizer", None]


class HFByteTokenizer(PreTrainedTokenizer):
    """Wrap :class:`ByteTokenizer` in the ``PreTrainedTokenizer`` interface."""

    # transformers declares both of these as instance attributes, but they are class-level
    # configuration here, which is what ClassVar records.
    vocab_files_names: ClassVar[dict[str, str]] = {  # type: ignore[bad-override]
        "vocab_file": "byte_vocab.json"
    }
    model_input_names: ClassVar[list[str]] = [  # type: ignore[bad-override]
        "input_ids",
        "attention_mask",
    ]

    def __init__(self, vocab_file=None, special_tokens=None, **kwargs):
        if vocab_file is not None:
            special_tokens = json.loads(Path(vocab_file).read_text())
        self.byte_tokenizer = ByteTokenizer(special_tokens)
        self._vocab = {chr(0xE000 + i): i for i in range(256)}
        self._vocab.update({"<|eos|>": 256, "<|pad|>": 257, "<|bos|>": 258})
        self._vocab.update(self.byte_tokenizer.special_tokens)
        self._inverse = {v: k for k, v in self._vocab.items()}
        kwargs.setdefault("eos_token", "<|eos|>")
        kwargs.setdefault("pad_token", "<|pad|>")
        kwargs.setdefault("bos_token", "<|bos|>")
        kwargs.setdefault("split_special_tokens", True)
        super().__init__(**kwargs)

    @property
    def vocab_size(self):
        return len(self._vocab)

    def get_vocab(self):
        return {**self._vocab, **self.added_tokens_encoder}

    def _tokenize(self, text, **kwargs):
        del kwargs  # PreTrainedTokenizer passes options this tokenizer does not take.
        return [chr(0xE000 + i) for i in text.encode("utf-8")]

    def _convert_token_to_id(self, token):
        return self._vocab[token]

    def _convert_id_to_token(self, index):
        return self._inverse[index]

    def _decode(self, token_ids, skip_special_tokens=False, **kwargs):
        del kwargs  # As in _tokenize: nothing here consumes the extra options.
        return self.byte_tokenizer.decode(token_ids, skip_special_tokens)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        path = Path(save_directory) / (
            (filename_prefix + "-" if filename_prefix else "") + "byte_vocab.json"
        )
        path.write_text(json.dumps(self.byte_tokenizer.special_tokens, sort_keys=True))
        return (str(path),)

    def encode_bytes(self, value):
        return self.byte_tokenizer.encode_bytes(value)

    def decode_bytes(self, ids, skip_special_tokens=True):
        return self.byte_tokenizer.decode_bytes(ids, skip_special_tokens)


def save_byte_tokenizer(tokenizer_config, output_path, *, max_sequence_length: int = 32768):
    """Write a self-contained byte tokenizer into an export directory."""
    root = Path(output_path)
    root.mkdir(parents=True, exist_ok=True)
    # Re-anchor the module's absolute import onto the copy that ships beside the weights.
    text = (
        (Path(__file__).parent / "byte_tokenizer.py")
        .read_text()
        .replace(
            "from lobotomy.modeling.byte_tokenizer import ByteTokenizer",
            "from .byte_tokenizer import ByteTokenizer",
        )
    )
    (root / "byte_tokenizer_hf.py").write_text(text)
    (root / "byte_tokenizer.py").write_text(Path(byte_tokenizer_module.__file__).read_text())
    tokenizer = HFByteTokenizer(
        special_tokens=tokenizer_config.special_tokens, model_max_length=max_sequence_length
    )
    tokenizer.save_pretrained(root)
    path = root / "tokenizer_config.json"
    data = json.loads(path.read_text())
    data["auto_map"] = {"AutoTokenizer": _AUTO_MAP}
    path.write_text(json.dumps(data, indent=2))
    return tokenizer
