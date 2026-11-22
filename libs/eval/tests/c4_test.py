import math
from unittest.mock import Mock

import pytest
import torch

from lobotomy.eval import C4English, C4Metric, build_task, list_tasks


@pytest.fixture
def c4_loader(monkeypatch):
    loader = Mock(return_value=iter([{"text": "abcdé"}, {"text": "x"}, {"text": ""}]))
    monkeypatch.setattr("lobotomy.eval.c4.datasets.load_dataset", loader)
    return loader


@pytest.fixture
def tokenizer():
    tokenizer = Mock()
    tokenizer.bos_token_id = 1
    tokenizer.eos_token_id = 0
    tokenizer.pad_token_id = 0
    tokenizer.encode.side_effect = lambda text, **kwargs: [ord(c) for c in text]
    return tokenizer


def test_chunks_score_each_token_once(tokenizer, c4_loader):
    task = C4English(tokenizer, model_ctx_len=2)
    c4_loader.assert_called_once_with("allenai/c4", "en", split="validation", streaming=True)
    assert [s["input_ids"] for s in task.samples] == [[1, 97], [98, 99], [100], [1]]
    assert [s["labels"] for s in task.samples] == [[97, 98], [99, 100], [233], [120]]
    assert [s["byte_count"] for s in task.samples] == [0, 0, 6, 1]
    assert len(task) == 4
    assert task.max_sequence_length == 2


def test_registration_and_padding(tokenizer, c4_loader):
    assert "c4_en" in list_tasks()
    task = build_task("c4_en", tokenizer, model_ctx_len=4, fixed_ctx_len=True)
    assert isinstance(task, C4English)
    assert task.metric_type == "ce_loss_bpb"
    batch = task.collate_fn([task[1], task[2]])
    assert batch["input_ids"].tolist() == [[100, 0, 0, 0], [1, 0, 0, 0]]
    assert batch["labels"].tolist() == [[233, -100, -100, -100], [120, -100, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 0, 0, 0], [1, 0, 0, 0]]
    assert task.max_sequence_length == 4


def test_uniform_logits_corpus_weighting_and_reset(tokenizer, c4_loader):
    task = C4English(tokenizer, model_ctx_len=2)
    metric = C4Metric()
    for sample in task.samples:
        batch = task.collate_fn([sample])
        metric.update(batch, torch.zeros(1, batch["labels"].shape[1], 256))
    result = metric.compute()
    assert result["ce_loss"].item() == pytest.approx(math.log(256))
    assert result["bpb"].item() == pytest.approx(6 * 8 / 7)
    assert metric.total_tokens.item() == 6
    assert metric.total_bytes.item() == 7
    metric.reset()
    assert metric.total_tokens.item() == 0
    assert metric.total_nll.item() == 0
    with (
        pytest.warns(UserWarning, match="before the.*update"),
        pytest.raises(ValueError, match="scored tokens"),
    ):
        metric.compute()


def test_perfect_logits_and_masked_padding(tokenizer, c4_loader):
    task = C4English(tokenizer, model_ctx_len=4, fixed_ctx_len=True)
    batch = task.collate_fn(task.samples)
    logits = torch.full((*batch["labels"].shape, 256), -20.0, requires_grad=True)
    with torch.no_grad():
        logits.scatter_(-1, batch["labels"].clamp_min(0).unsqueeze(-1), 20.0)
    metric = C4Metric()
    metric.update(batch, logits)
    assert metric.compute()["ce_loss"].item() < 1e-6
    assert metric.compute()["bpb"].item() < 1e-6
    assert not metric.total_nll.requires_grad
    assert metric.total_tokens.item() == 6


def test_document_limit_and_eos_fallback(tokenizer, c4_loader):
    tokenizer.bos_token_id = None
    task = C4English(tokenizer, num_samples=1)
    assert len(task) == 1
    assert task[0]["input_ids"][0] == 0
    assert task[0]["byte_count"] == 6
    tokenizer.encode.assert_called_once_with("abcdé", add_special_tokens=False)


@pytest.mark.parametrize("kwargs", [{"num_samples": 0}, {"model_ctx_len": 0}])
def test_invalid_configuration(tokenizer, kwargs):
    with pytest.raises(ValueError, match="positive"):
        C4English(tokenizer, **kwargs)


def test_empty_data(tokenizer, c4_loader):
    c4_loader.return_value = iter([{"text": ""}])
    with pytest.raises(ValueError, match="no tokens"):
        C4English(tokenizer)


def test_invalid_logits_shape(tokenizer, c4_loader):
    task = C4English(tokenizer)
    batch = task.collate_fn(task.samples)
    with pytest.raises(ValueError, match="matching labels"):
        C4Metric().update(batch, torch.zeros(2, 1, 256))
