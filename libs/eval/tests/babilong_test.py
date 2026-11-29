import math

import pytest
import torch

from lobotomy.eval import ICLMetric
from lobotomy.eval.tasks import BABILONG_CONTEXT_LENGTHS, Babilong, build_task, list_tasks
from lobotomy.eval.tokenizer import HFTokenizer


@pytest.fixture
def tokenizer():
    return HFTokenizer(
        "tokenizers/allenai_eleuther-ai-gpt-neox-20b-pii-special.json",
        pad_token_id=0,
        eos_token_id=0,
    )


@pytest.mark.parametrize("length", BABILONG_CONTEXT_LENGTHS)
def test_babilong_all_qa(length, tokenizer, babilong_loader):
    label = f"babilong_{length}_bpb_0shot"
    assert label in list_tasks()
    task = build_task(label, tokenizer)
    babilong_loader.assert_called_once_with("RMT-team/babilong", length)
    count = 20 if length == "0k" else 5 if length == "10M" else 10
    assert len(task) == count
    assert task.metric_type == "bpb"
    for i, sample in enumerate(task.samples, 1):
        assert sample["doc_id"] == i - 1
        assert sample["cont_id"] == sample["label_id"] == 0
        assert (
            task.token_decode(sample["ctx"])
            == f"Context {length} qa{i}.\nQuestion: Where?\nAnswer:"
        )
        assert task.token_decode(sample["continuation"]) == " café"
        assert sample["cont_byte_len"] == len(" café".encode())


def test_babilong_bpb_v2(tokenizer, babilong_loader):
    task = build_task("babilong_0k_bpb_0shot", tokenizer)
    sample = task[0]
    batch = task.collate_fn([sample])
    logits = torch.zeros((1, batch["input_ids"].shape[1], tokenizer.vocab_size))
    metric = ICLMetric(metric_type=task.metric_type)
    metric.update(batch, logits)
    result = metric.compute()
    expected_bits = sample["cont_len"] * math.log2(tokenizer.vocab_size)
    assert result["bpb_v2"].item() == pytest.approx(expected_bits / len(" café".encode()))
    assert result["bpb_v1"].item() == pytest.approx(expected_bits / len("café".encode()))


def test_babilong_truncation(tokenizer, babilong_loader):
    task = build_task("babilong_1k_bpb_0shot", tokenizer, model_ctx_len=8)
    sample = task[0]
    assert len(sample["query"]) == 8
    assert sample["query"] == (sample["ctx"] + sample["continuation"][:-1])[-8:]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dataset_name": "qa1"}, "Unknown Babilong context length"),
        ({"split": "qa1"}, "all available QA splits"),
    ],
)
def test_babilong_rejects_mixed_lengths_or_partial_qa(tokenizer, kwargs, match):
    with pytest.raises(ValueError, match=match):
        Babilong(tokenizer, **kwargs)
