"""Evaluation resources are reused while metric/iterator state remains per run."""

import json
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from lobotomy.cli.callbacks import (
    DownstreamEvaluatorCallbackConfig,
    LMEvaluatorCallbackConfig,
)
from lobotomy.cli.eval.resource_cache import EvaluationResourceCache
from lobotomy.data import (
    DataCollator,
    NumpyFSLDataLoader,
    NumpyPaddedFSLDataset,
    NumpyPaddedFSLDatasetConfig,
    TokenizerConfig,
)
from lobotomy.train.train_module import EvalBatchSpec


@pytest.fixture
def mock_tasks(monkeypatch):
    counts = {"tokenizer": 0, "task": 0}

    class Tokenizer:
        def __init__(self, *args, **kwargs):
            counts["tokenizer"] += 1

    class Task:
        max_sequence_length = 16
        metric_type = "bpb"

        def __len__(self):
            return 4

        def __getitem__(self, index):
            return {"input_ids": torch.full((16,), index, dtype=torch.long)}

        @staticmethod
        def collate_fn(rows):
            return {"input_ids": torch.stack([row["input_ids"] for row in rows])}

    class Metric:
        def __init__(self, **kwargs):
            self.value = 0

        def to(self, device):
            return self

        def update(self, batch, logits):
            self.value += 1

        def compute(self):
            return {"bpb_v2": torch.tensor(float(self.value))}

        def reset(self):
            self.value = 0

    def build_task(*args, **kwargs):
        counts["task"] += 1
        return Task()

    module = ModuleType("lobotomy.eval")
    module.HFTokenizer = Tokenizer
    module.ICLMetric = Metric
    module.ICLMultiChoiceTaskDataset = Task
    module.build_task = build_task
    monkeypatch.setitem(sys.modules, "lobotomy.eval", module)
    monkeypatch.setattr("lobotomy.cli.callbacks.evaluator_callback._all_tasks", lambda: {"task"})
    return counts


def _trainer(context=16, fixed=False):
    return SimpleNamespace(
        train_module=SimpleNamespace(
            eval_batch_spec=EvalBatchSpec(
                rank_batch_size=32,
                max_sequence_length=context,
                fixed_sequence_length=fixed,
            )
        ),
        dp_process_group=None,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize("lazy", [False, True])
def test_downstream_inputs_shared_with_fresh_metrics_and_loaders(tmp_path, mock_tasks, lazy):
    config = DownstreamEvaluatorCallbackConfig(
        tasks=["task"], tokenizer=TokenizerConfig.rambley_v1_16k(), lazy=lazy
    )
    cache = config.resource_cache = EvaluationResourceCache(tmp_path)
    first = config.build(_trainer()).evaluators[0]
    second = config.build(_trainer()).evaluators[0]
    assert mock_tasks["tokenizer"] == 1
    if lazy:
        assert mock_tasks["task"] == 0
        assert first.metric is None
        assert second.metric is None
    batches = list(first)
    first.update_metrics(batches[0], None, torch.zeros(1))
    assert first.compute_metrics()["task (BPB v2)"] == 1
    list(second)
    assert mock_tasks["task"] == 1
    assert first.batches.dataset is second.batches.dataset
    assert first.batches is not second.batches
    assert first.metric is not second.metric
    assert second.compute_metrics()["task (BPB v2)"] == 0
    assert config.resource_cache is cache
    assert "resource_cache" not in config.as_config_dict()
    json.dumps(config.as_config_dict())


def test_downstream_cache_keys_include_tokenizer_and_context(tmp_path, mock_tasks):
    config = DownstreamEvaluatorCallbackConfig(
        tasks=["task"], tokenizer=TokenizerConfig.rambley_v1_16k()
    )
    config.resource_cache = EvaluationResourceCache(tmp_path)
    config.build(_trainer())
    config.build(_trainer())
    assert mock_tasks == {"task": 1, "tokenizer": 1}
    config.build(_trainer(context=32))
    config.build(_trainer(context=32, fixed=True))
    assert mock_tasks["task"] == 3
    config.tokenizer = replace(config.tokenizer, bos_token_id=42)
    config.build(_trainer())
    assert mock_tasks == {"task": 4, "tokenizer": 2}


def test_disabled_evaluation_does_not_populate_cache(tmp_path, mock_tasks):
    config = DownstreamEvaluatorCallbackConfig(
        tasks=["task"], tokenizer=TokenizerConfig.rambley_v1_16k(), enabled=False
    )
    config.resource_cache = EvaluationResourceCache(tmp_path)
    assert config.build(_trainer()) is None
    assert mock_tasks == {"task": 0, "tokenizer": 0}


def test_lm_dataset_prepared_once_and_loader_metric_state_is_fresh(tmp_path, monkeypatch):
    tokens = np.full(64, 10, dtype=np.uint16)
    tokens[15::16] = 63
    path = tmp_path / "tokens.npy"
    tokens.tofile(path)
    tokenizer = TokenizerConfig(vocab_size=64, eos_token_id=63, pad_token_id=62, identifier="test")
    dataset_config = NumpyPaddedFSLDatasetConfig(
        paths=[str(path)],
        metadata=[{"label": "source"}],
        tokenizer=tokenizer,
        dtype="uint16",
        sequence_length=16,
        work_dir=str(tmp_path / "proxy-0"),
    )
    prepared = []
    real_prepare = NumpyPaddedFSLDataset.prepare

    def prepare(dataset):
        prepared.append(dataset)
        real_prepare(dataset)

    monkeypatch.setattr(NumpyPaddedFSLDataset, "prepare", prepare)
    cache = EvaluationResourceCache(tmp_path / "shared-eval")
    dataset = cache.lm_dataset(dataset_config)
    collator = DataCollator(pad_token_id=62)
    trainer = _trainer()
    trainer.data_loader = NumpyFSLDataLoader(
        dataset, collator=collator, global_batch_size=32, work_dir=dataset.work_dir
    )
    config = LMEvaluatorCallbackConfig(eval_dataset=dataset_config)
    config.resource_cache = cache
    first = config.build(trainer).evaluators[0]
    config.eval_dataset = replace(dataset_config, work_dir=str(tmp_path / "proxy-1"))
    second = config.build(trainer).evaluators[0]
    assert len(prepared) == 1
    assert first.batches.dataset is second.batches.dataset is dataset
    assert first.batches is not second.batches
    assert first.metrics["source"] is not second.metrics["source"]
    first.metrics["source"].update(3.0)
    assert second.metrics["source"].weight == 0
    torch.testing.assert_close(next(iter(first))["input_ids"], next(iter(second))["input_ids"])
    assert "shared-eval" in str(dataset.work_dir)
    assert "resource_cache" not in config.as_config_dict()
    # Packing or source-content metadata changes must prepare a different dataset.
    changed = cache.lm_dataset(replace(dataset_config, sequence_length=32))
    assert changed is not dataset
    assert len(prepared) == 2
