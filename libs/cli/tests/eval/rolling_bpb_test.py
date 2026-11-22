"""Long-answer BPB scoring retains all targets within the configured context."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lobotomy.cli.eval.rolling_bpb import RollingBPBDataset, RollingBPBMetric


def sample(doc_id, length):
    context = [1, 2, 3, 4, 5]
    continuation = [6 + i % 16 for i in range(length)]
    return {
        "doc_id": doc_id,
        "cont_id": 0,
        "ctx": context,
        "continuation": continuation,
        "cont_len": length,
        "cont_byte_len": length * 3 + 1,
        "cont_byte_len_no_leading_space": length * 3,
        "cont_str_len": length + 1,
        "cont_str_len_no_leading_space": length,
        "dc_len": 1,
        "dc_query": [1, *continuation[:-1]],
        "label_id": 0,
    }


def raw_dataset(samples):
    return SimpleNamespace(samples=samples, tokenizer=SimpleNamespace(pad_token_id=31))


@pytest.mark.parametrize("context", [1, 8, 512])
@pytest.mark.parametrize("fixed", [False, True])
def test_rolling_windows_preserve_targets_and_context(context, fixed):
    original = sample(0, context + 9)
    dataset = RollingBPBDataset(raw_dataset([original]), context, fixed)
    targets = []
    for window in dataset:
        ids, labels = window["input_ids"], window["labels"]
        assert len(ids) == len(labels) <= context
        target_positions = (labels != -100).nonzero(as_tuple=True)[0]
        chunk = labels[target_positions].tolist()
        start = len(targets)
        prefix = original["ctx"] + original["continuation"][:start]
        assert ids[: target_positions[0] + 1].tolist() == prefix[-(len(ids) - len(chunk) + 1) :]
        targets.extend(chunk)
        batch = dataset.collate_fn([window])
        assert batch["input_ids"].shape == batch["labels"].shape
        assert batch["input_ids"].shape[1] <= context
        assert batch["labels"][0, target_positions].tolist() == chunk
    assert targets == original["continuation"]


def test_rolling_bpb_sums_before_normalizing_and_deduplicates(monkeypatch):
    original = [sample(0, 17), sample(1, 3)]
    dataset = RollingBPBDataset(raw_dataset(original), 8)
    metric = RollingBPBMetric()
    for window in dataset:
        batch = dataset.collate_fn([window])
        loss = (batch["labels"] != -100).float() * 2
        metric.update(batch, loss)
    # Simulate duplicate windows added by DistributedSampler on another rank.
    monkeypatch.setattr(
        "lobotomy.cli.eval.rolling_bpb.all_gather_object", lambda scores, **kwargs: [scores, scores]
    )
    actual = metric.compute()
    for key, normalizer in [
        ("bpb_v1", "cont_byte_len_no_leading_space"),
        ("bpb_v2", "cont_byte_len"),
    ]:
        expected = sum(s["cont_len"] * 2 / math.log(2) / s[normalizer] for s in original) / 2
        torch.testing.assert_close(actual[key], torch.tensor(expected))
    metric.reset()
    assert not metric.scores


def test_rolling_bpb_excludes_incomplete_answers():
    originals = [sample(0, 17), sample(1, 3)]
    dataset = RollingBPBDataset(raw_dataset(originals), 8)
    metric = RollingBPBMetric()
    for window in dataset:
        if window["metadata"]["doc_id"] == 0 and window["metadata"]["window"] > 0:
            continue
        batch = dataset.collate_fn([window])
        metric.update(batch, (batch["labels"] != -100).float())
    expected = 3 / math.log(2) / originals[1]["cont_byte_len"]
    torch.testing.assert_close(metric.compute()["bpb_v2"], torch.tensor(expected))


def test_rolling_short_answers_match_eval_bpb():
    eval_lib = pytest.importorskip("lobotomy.eval")
    from lobotomy.eval.tasks import OEEvalTask

    original = sample(0, 7)
    original["query"] = original["ctx"] + original["continuation"][:-1]
    original["ctx_len"] = len(original["ctx"])
    raw = OEEvalTask.__new__(OEEvalTask)
    raw.samples = [original]
    raw.tokenizer = SimpleNamespace(pad_token_id=31)
    raw.model_ctx_len = 64
    raw.fixed_ctx_len = False
    raw.fast_mc = False
    raw._max_sequence_length = None
    batch = raw.collate_fn([original])
    torch.manual_seed(0)
    logits = torch.randn(1, 64, 32)
    reference = eval_lib.ICLMetric(metric_type="bpb")
    reference.update(batch, logits)
    rolling = RollingBPBDataset(raw, 64)
    rolling_batch = rolling.collate_fn([rolling[0]])
    loss = F.cross_entropy(
        logits.flatten(0, 1), rolling_batch["labels"].flatten(), reduction="none"
    )
    metric = RollingBPBMetric()
    metric.update(rolling_batch, loss.view(1, 64))
    expected = reference.compute()
    for key, value in metric.compute().items():
        torch.testing.assert_close(value, expected[key])


def test_rolling_replaces_the_521_token_failure():
    original = sample(0, 521)
    dataset = RollingBPBDataset(raw_dataset([original]), 512)
    metric = RollingBPBMetric()
    for window in dataset:
        batch = dataset.collate_fn([window])
        logits = torch.zeros((*batch["labels"].shape, 32))
        loss = F.cross_entropy(logits.flatten(0, 1), batch["labels"].flatten(), reduction="none")
        metric.update(batch, loss.view_as(batch["labels"]))
    expected = 521 * math.log2(32) / original["cont_byte_len"]
    torch.testing.assert_close(metric.compute()["bpb_v2"], torch.tensor(expected))


@pytest.mark.parametrize("lazy", [False, True])
def test_downstream_callback_scores_all_answer_tokens(tmp_path, monkeypatch, lazy):
    """Run explicit final-token targets through the real callback and train module."""
    eval_lib = pytest.importorskip("lobotomy.eval")
    from lobotomy.cli.callbacks.evaluator_callback import (
        DownstreamEvaluator,
        EvaluatorCallback,
    )
    from lobotomy.cli.eval.resource_cache import EvaluationResourceCache
    from lobotomy.modeling.nn.attention import AttentionBackendName
    from lobotomy.modeling.nn.transformer import TransformerConfig
    from lobotomy.train.optim import AdamWConfig
    from lobotomy.train.train_module import EvalBatchSpec, TransformerTrainModuleConfig

    originals = [sample(0, 17), sample(1, 3)]
    raw = raw_dataset(originals)
    raw.metric_type = "bpb"
    raw.model_ctx_len = 8
    monkeypatch.setattr(eval_lib, "build_task", lambda *args, **kwargs: raw)
    monkeypatch.setattr("lobotomy.cli.callbacks.evaluator_callback._all_tasks", lambda: {"long"})
    monkeypatch.setattr(
        "lobotomy.cli.callbacks.evaluator_callback.get_default_device",
        lambda: torch.device("cpu"),
    )
    evaluator = DownstreamEvaluator(
        name="downstream",
        task="long",
        batch_spec=EvalBatchSpec(rank_batch_size=16, max_sequence_length=8),
        tokenizer=raw.tokenizer,
        device=torch.device("cpu"),
        lazy=lazy,
        resource_cache=EvaluationResourceCache(tmp_path),
    )
    module = TransformerTrainModuleConfig(
        rank_microbatch_size=16, max_sequence_length=8, optim=AdamWConfig(lr=0.001)
    ).build(
        TransformerConfig.llama_like(
            d_model=16,
            vocab_size=32,
            n_layers=1,
            n_heads=2,
            hidden_size_multiple_of=32,
            attn_backend=AttentionBackendName.torch,
        ).build(init_device="meta"),
        device=torch.device("cpu"),
    )
    records = {}
    callback = EvaluatorCallback(evaluators=[evaluator])
    callback._trainer = SimpleNamespace(
        train_module=module,
        dp_process_group=None,
        record_metric=lambda key, value, **kwargs: records.update({key: value}),
    )
    callback.perform_eval()
    assert isinstance(evaluator.metric, RollingBPBMetric)
    dataset = evaluator.batches.dataset
    losses = {0: 0.0, 1: 0.0}
    with torch.no_grad():
        for window in dataset:
            logits = module.model_forward(window["input_ids"].unsqueeze(0))
            loss = F.cross_entropy(logits[0], window["labels"], reduction="sum")
            losses[window["metadata"]["doc_id"]] += loss.item()
    expected = sum(losses[s["doc_id"]] / math.log(2) / s["cont_byte_len"] for s in originals) / 2
    torch.testing.assert_close(records["eval/downstream/long (BPB v2)"], torch.tensor(expected))
    # A repeated eval recreates batches and resets score state, including cached inputs.
    callback.perform_eval()
    torch.testing.assert_close(records["eval/downstream/long (BPB v2)"], torch.tensor(expected))
