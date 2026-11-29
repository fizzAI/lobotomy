"""Fixtures shared by the preference suite."""

import pytest

#: A chat template with a distinct header per role and a terminator after every message,
#: which is the shape the masking code has to get right.
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|> {{ message['content'] }} <|end|> "
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|> {% endif %}"
)

#: Small enough that tests can name every token, large enough to spell out a preference.
VOCABULARY = [
    "<pad>",
    "<unk>",
    "<s>",
    "</s>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "hello",
    "world",
    "it",
    "is",
    "blue",
    "green",
    "the",
    "sky",
    "yes",
    "no",
]


def build_tokenizer():
    """A whitespace-tokenized chat tokenizer, with no downloads and no special casing.

    The chat template is a real one, applied by ``transformers``, so tests exercise the
    same code path a downloaded tokenizer would.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {token: index for index, token in enumerate(VOCABULARY)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


@pytest.fixture
def tokenizer():
    return build_tokenizer()
