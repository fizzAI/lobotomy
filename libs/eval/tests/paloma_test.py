import math
from unittest.mock import Mock, call

import pytest
import torch

from lobotomy.eval import PALOMA_SOURCES, Paloma, PalomaMetric, build_task, list_tasks


@pytest.fixture
def tokenizer():
    tokenizer = Mock(bos_token_id=1, eos_token_id=0, pad_token_id=0)
    tokenizer.encode.side_effect = lambda text, **kwargs: [ord(c) for c in text]
    return tokenizer


@pytest.fixture
def loader(monkeypatch):
    loader = Mock(side_effect=lambda *a, **kw: iter([{"text": "éab"}, {"text": "x"}]))
    monkeypatch.setattr("lobotomy.eval.paloma.datasets.load_dataset", loader)
    return loader


def test_all_sources_and_document_limits(tokenizer, loader):
    task = Paloma(tokenizer, num_samples=1, model_ctx_len=2)
    assert loader.call_args_list == [
        call("allenai/paloma", source, split="val", streaming=True, token=None)
        for source in PALOMA_SOURCES
    ]
    assert len(task) == 2 * len(PALOMA_SOURCES)
    assert [s["doc_id"] for s in task.samples] == [
        i for i in range(len(PALOMA_SOURCES)) for _ in range(2)
    ]
    assert sum(s["byte_count"] for s in task.samples) == 4 * len(PALOMA_SOURCES)


def test_source_split_auth_and_bpb(tokenizer, loader):
    task = Paloma(
        tokenizer,
        dataset_name="ptb",
        split="test",
        token=True,
        model_ctx_len=2,
        fixed_ctx_len=True,
    )
    loader.assert_called_once_with(
        "allenai/paloma", "ptb", split="test", streaming=True, token=True
    )
    assert [s["labels"] for s in task.samples] == [[233, 97], [98], [120]]
    assert [s["byte_count"] for s in task.samples] == [0, 4, 1]
    batch = task.collate_fn(task.samples)
    assert batch["labels"].tolist() == [[233, 97], [98, -100], [120, -100]]
    metric = PalomaMetric()
    metric.update(batch, torch.zeros(3, 2, 256))
    assert metric.compute()["bpb"].item() == pytest.approx(4 * 8 / 5)
    assert metric.compute()["ce_loss"].item() == pytest.approx(math.log(256))


@pytest.mark.parametrize("source", [None, *PALOMA_SOURCES])
def test_registration(source, tokenizer, loader):
    label = "paloma_bpb" if source is None else f"paloma_{source}_bpb"
    assert label in list_tasks()
    task = build_task(label, tokenizer, model_ctx_len=2)
    assert isinstance(task, Paloma)
    assert task.metric_type == "ce_loss_bpb"
    assert task.sources == (PALOMA_SOURCES if source is None else (source,))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dataset_name": []}, "Select at least one Paloma source"),
        ({"dataset_name": "unknown"}, "Unknown Paloma sources"),
        ({"dataset_name": ["ptb", "ptb"]}, "Select at least one Paloma source"),
        ({"split": "validation"}, "Paloma split must be 'val' or 'test'"),
        ({"num_samples": 0}, "model_ctx_len and num_samples must be positive"),
        ({"model_ctx_len": 0}, "model_ctx_len and num_samples must be positive"),
    ],
)
def test_invalid_configuration(tokenizer, loader, kwargs, match):
    with pytest.raises(ValueError, match=match):
        Paloma(tokenizer, **kwargs)
    loader.assert_not_called()
