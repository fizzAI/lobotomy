"""Fixtures shared by the RL app suite."""

import pytest


@pytest.fixture
def rambley_like_tokenizer():
    """Offline tokenizer with Rambley's turn structure: an <|im_end|> marker that is
    special but distinct from EOS, applied by a real Jinja template."""
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<|unk|>": 0, "hello": 1, "world": 2, "x": 3, "y": 4}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<|unk|>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<|unk|>")
    tokenizer.add_special_tokens(
        {
            "pad_token": "<|pad|>",
            "eos_token": "<|eos|>",
            "additional_special_tokens": ["<|im_human|>", "<|im_end|>", "<|im_model|>"],
        }
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "<|{{ 'im_human' if message['role'] == 'user' else 'im_model' }}|>"
        "{{ message['content'] }}<|im_end|>"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_model|>{% endif %}"
    )
    return tokenizer
