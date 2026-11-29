import re

import pytest

from lobotomy.eval.tasks import BABILONG_CONTEXT_LENGTHS, Phonebook, build_task, list_tasks
from lobotomy.eval.tokenizer import HFTokenizer


@pytest.fixture
def tokenizer():
    return HFTokenizer(
        "tokenizers/allenai_eleuther-ai-gpt-neox-20b-pii-special.json",
        pad_token_id=0,
        eos_token_id=0,
    )


@pytest.mark.parametrize("length", BABILONG_CONTEXT_LENGTHS)
def test_registration(length, tokenizer, monkeypatch):
    load = Phonebook.load_dataset
    budgets = []

    def small_book(self, split):
        budgets.append(self.book_token_budget)
        self.book_token_budget = 0
        self.num_samples = 2
        return load(self, split)

    monkeypatch.setattr(Phonebook, "load_dataset", small_book)
    label = f"phonebook_{length}_bpb_2shot"
    assert label in list_tasks()
    task = build_task(label, tokenizer, model_ctx_len=512, fixed_ctx_len=True)
    assert isinstance(task, Phonebook)
    assert budgets == [int(length[:-1]) * (1024 if length.endswith("k") else 1024**2)]
    assert task.collate_fn([task[0], task[1]])["input_ids"].shape == (2, 512)


@pytest.mark.parametrize("length", ["0k", "1k", "4k"])
def test_lookup_and_budget(length, tokenizer):
    task = Phonebook(tokenizer, dataset_name=length, num_samples=3, model_ctx_len=8192)
    again = Phonebook(tokenizer, dataset_name=length, num_samples=3, model_ctx_len=8192)
    assert task.samples == again.samples
    assert task.metric_type == "bpb"
    for doc, sample in zip(task.dataset, task.samples, strict=False):
        book, examples = doc["input"].split("\nQuestion:", 1)
        entries = dict(line.split(": ") for line in book.strip().splitlines())
        assert len(entries) >= 3
        if length != "0k":
            size = len(task.token_encode(book))
            assert task.book_token_budget - 50 <= size <= task.book_token_budget
        names = re.findall(r"What is the phone number of (.*?)\?", "Question:" + examples)
        target_name = doc["question"].removeprefix("What is the phone number of ").removesuffix("?")
        assert len({*names, target_name}) == 3
        assert entries[target_name] == doc["target"]
        for name, number in zip(
            names, re.findall(r"Answer: (\d{3}-\d{3}-\d{4})", examples), strict=False
        ):
            assert entries[name] == number
        assert task.token_decode(sample["continuation"]) == " " + entries[target_name]
        assert sample["cont_byte_len"] == 13
        assert sample["query"] == sample["ctx"] + sample["continuation"][:-1]


def test_seed_and_truncation(tokenizer):
    task = Phonebook(tokenizer, num_samples=2, model_ctx_len=16)
    other = Phonebook(tokenizer, num_samples=2, split="test")
    assert task.dataset[0] != other.dataset[0]
    assert len(task[0]["query"]) == 16
    assert task[0]["query"] == (task[0]["ctx"] + task[0]["continuation"][:-1])[-16:]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dataset_name": "bad"}, "Unknown Phonebook context length"),
        ({"num_samples": 0}, "num_samples must be a positive integer"),
        ({"split": "train"}, "Phonebook supports validation and test splits"),
    ],
)
def test_invalid_configuration(tokenizer, kwargs, match):
    with pytest.raises(ValueError, match=match):
        Phonebook(tokenizer, **kwargs)
