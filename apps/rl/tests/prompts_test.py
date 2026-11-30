"""Prompt tokenization: raw encoding, chat templates, and passthrough records."""

import pytest

from lobotomy.modeling.tokenizer import TokenizerConfig
from lobotomy.rl.envs import Environment
from lobotomy.rl.prompts import chat_stop_tokens, tokenize_environment, tokenize_record


class ChatBytesTokenizer:
    """Byte tokenizer with a minimal chat template, for offline chat-path tests."""

    eos_token_id = 256
    pad_token_id = 257

    def __init__(self):
        self._bytes = TokenizerConfig.bytes().build()

    def encode(self, text, add_special_tokens=False):
        return self._bytes.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids, *, skip_special_tokens=True):
        return self._bytes.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        assert tokenize
        assert add_generation_prompt
        assert not return_dict
        text = "\n".join(m["content"] for m in messages)
        if add_generation_prompt:
            text += "\nASSISTANT: "
        return self.encode(text)


def test_raw_encoding():
    tokenizer = TokenizerConfig.bytes().build()
    record = {"text": "1 + 2 =", "metadata": {"answer": "3"}}
    out = tokenize_record(record, tokenizer, chat=False)
    assert out["input_ids"] == tokenizer.encode("1 + 2 =")
    assert out["metadata"] == {"answer": "3"}


def test_chat_wraps_text_as_user_message():
    tokenizer = ChatBytesTokenizer()
    record = {"text": "1 + 2 =", "metadata": {"answer": "3"}}
    out = tokenize_record(record, tokenizer, chat=True)
    assert out["input_ids"] == tokenizer.encode("1 + 2 =\nASSISTANT: ")
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    out = tokenize_record({"messages": messages}, tokenizer, chat=True)
    assert out["input_ids"] == tokenizer.encode("Be brief.\nHi\nASSISTANT: ")


def test_chat_requires_template_support():
    tokenizer = TokenizerConfig.bytes().build()
    with pytest.raises(ValueError, match="chat template"):
        tokenize_record({"text": "hi"}, tokenizer, chat=True)


def test_messages_require_chat():
    tokenizer = ChatBytesTokenizer()
    with pytest.raises(ValueError, match="messages require"):
        tokenize_record({"messages": [{"role": "user", "content": "hi"}]}, tokenizer, chat=False)


def test_pretokenized_passthrough():
    tokenizer = TokenizerConfig.bytes().build()
    record = {"input_ids": [1, 2, 3], "metadata": {"x": 1}}
    assert tokenize_record(record, tokenizer, chat=False) is record
    assert tokenize_record(record, tokenizer, chat=True) is record


def test_chat_stop_tokens_derives_turn_marker(rambley_like_tokenizer):
    tokenizer = rambley_like_tokenizer
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert im_end != tokenizer.eos_token_id
    assert chat_stop_tokens(tokenizer, tokenizer.eos_token_id) == [im_end]
    # The marker is stripped from reward text by skip_special_tokens decoding.
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
    )
    assert "<|im_end|>" not in tokenizer.decode(ids, skip_special_tokens=True)


def test_chat_stop_tokens_eos_terminator_adds_nothing(rambley_like_tokenizer):
    tokenizer = rambley_like_tokenizer
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }}<|eos|>{% endfor %}"
        "{% if add_generation_prompt %}<|im_model|>{% endif %}"
    )
    assert chat_stop_tokens(tokenizer, tokenizer.eos_token_id) == []


def test_chat_stop_tokens_plain_tail_adds_nothing(rambley_like_tokenizer):
    tokenizer = rambley_like_tokenizer
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}<|im_model|>{% endif %}"
    )
    assert chat_stop_tokens(tokenizer, tokenizer.eos_token_id) == []


def test_chat_stop_tokens_unk_tail_adds_nothing(rambley_like_tokenizer):
    tokenizer = rambley_like_tokenizer
    # Concatenated contents tokenize to the unknown word; unk is special but must
    # never become a stop token.
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}<|im_model|>{% endif %}"
    )
    assert chat_stop_tokens(tokenizer, tokenizer.eos_token_id) == []


def test_chat_stop_tokens_without_template():
    assert chat_stop_tokens(TokenizerConfig.bytes().build(), 256) == []


def test_tokenize_environment_covers_both_splits():
    tokenizer = ChatBytesTokenizer()
    env = Environment(
        train_prompts=[{"text": "a"}],
        rewards=[],
        eval_prompts=[{"text": "b"}],
    )
    out = tokenize_environment(env, tokenizer, chat=True)
    assert out.train_prompts[0]["input_ids"] == tokenizer.encode("a\nASSISTANT: ")
    assert out.eval_prompts[0]["input_ids"] == tokenizer.encode("b\nASSISTANT: ")
    assert out.rewards is env.rewards
