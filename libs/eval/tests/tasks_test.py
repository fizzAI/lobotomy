import pytest

from lobotomy.eval.tasks import build_task, list_tasks
from lobotomy.eval.tokenizer import HFTokenizer


@pytest.mark.parametrize("label", list_tasks())
def test_build_task(label: str, babilong_loader, monkeypatch):
    if label == "c4_en" or label.startswith("paloma_"):
        monkeypatch.setattr(
            "lobotomy.eval.c4.datasets.load_dataset",
            lambda *args, **kwargs: iter(
                [{"text": "First document."}, {"text": "Second document."}]
            ),
        )
    if label.startswith("phonebook_"):
        from lobotomy.eval.tasks import Phonebook

        load = Phonebook.load_dataset

        def small_book(self, split):
            self.book_token_budget = 0
            self.num_samples = 2
            return load(self, split)

        monkeypatch.setattr(Phonebook, "load_dataset", small_book)
    tokenizer = HFTokenizer(
        "tokenizers/allenai_eleuther-ai-gpt-neox-20b-pii-special.json",
        pad_token_id=0,
        eos_token_id=0,
    )
    task = build_task(label, tokenizer)
    assert len(task) >= 2
    assert task.max_sequence_length > 0
    instance1, instance2 = task[0], task[1]
    batch = task.collate_fn([instance1, instance2])
    assert isinstance(batch, dict)
    assert "input_ids" in batch
