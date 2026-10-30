import json
from pathlib import Path

from transformers import PreTrainedTokenizer

from lobotomy.modeling.byte_tokenizer import ByteTokenizer


class HNetByteTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "byte_vocab.json"}
    model_input_names = ["input_ids", "attention_mask"]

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
        return [chr(0xE000 + i) for i in text.encode("utf-8")]

    def _convert_token_to_id(self, token):
        return self._vocab[token]

    def _convert_id_to_token(self, index):
        return self._inverse[index]

    def _decode(self, token_ids, skip_special_tokens=False, **kwargs):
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
