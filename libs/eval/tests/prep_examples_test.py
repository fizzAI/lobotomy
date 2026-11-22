"""Characterization tests for the ICL sample construction in ``prep_examples``.

``ICLMultiChoiceTaskDataset.prep_examples`` and ``OEEvalTask.prep_examples`` each
assemble sample dicts from (context, continuation) pairs: BOS handling, continuation
tokenization, left truncation to ``model_ctx_len``, the dual continuation-length
bookkeeping, and the ``fast_mc`` grouping. The two implementations are near-duplicates
that must keep producing exactly these dicts while the shared core is factored out.

Goldens live in ``prep_examples_goldens.json``, computed from the implementation with
a one-character-per-token toy tokenizer so the expected token lists are readable and
the tests stay independent of the packaged tokenizer files. Regenerate them with the
``build_*_samples`` helpers below only when the sample format intentionally changes.
"""

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import pytest

from lobotomy.eval.tasks import ICLMultiChoiceTaskDataset, OEEvalTask
from lobotomy.eval.tokenizer import Tokenizer


class ToyTokenizer(Tokenizer):
    """One token per character: ``ord(c)`` is the token id."""

    def __init__(self, bos_token_id: Optional[int] = None):
        self._bos_token_id = bos_token_id

    @property
    def vocab_size(self) -> int:
        return 0x110000

    @property
    def pad_token_id(self) -> int:
        return 0

    @property
    def eos_token_id(self) -> int:
        return 1

    @property
    def bos_token_id(self) -> Optional[int]:
        return self._bos_token_id

    def encode_batch(self, inputs: Sequence[str], add_special_tokens: bool = True) -> List[List[int]]:
        del add_special_tokens
        return [[ord(c) for c in text] for text in inputs]

    def decode_batch(
        self, batch_token_ids: Sequence[Sequence[int]], skip_special_tokens: bool = True
    ) -> List[str]:
        del skip_special_tokens
        return ["".join(chr(t) for t in ids) for ids in batch_token_ids]


class ToyTask(ICLMultiChoiceTaskDataset):
    """Minimal concrete task over in-memory docs."""

    metric_type = "acc"

    def __init__(self, docs: List[Dict[str, Any]], **kwargs):
        self._docs = docs
        super().__init__(**kwargs)

    def load_dataset(self, split: str):
        del split
        return list(self._docs)

    def doc_to_text(self, doc) -> str:
        return doc["text"]

    def doc_to_continuations(self, doc) -> List[str]:
        return doc["continuations"]

    def doc_to_label(self, doc) -> int:
        return doc["label"]


BASE_DOCS = [
    {"text": "Context A", "continuations": [" yes", " no"], "label": 0},
    {"text": "Longer context", "continuations": [" maybe"], "label": 0},
]

FAST_MC_DOCS = [
    {"text": "Pick", "continuations": ["x", "y", "z"], "label": 1},
]

# One request per (doc, continuation), shaped like the oe-eval request files.
OE_REQUESTS = [
    {
        "doc": {"any": "thing"},
        "doc_id": 0,
        "request_type": "loglikelihood",
        "request": {"context": "Question?", "continuation": " a"},
        "label": 1,
        "idx": 0,
    },
    {
        "doc": {"any": "thing"},
        "doc_id": 0,
        "request_type": "loglikelihood",
        "request": {"context": "Question?", "continuation": " b"},
        "label": 1,
        "idx": 1,
    },
    {
        "doc": {"any": "thing"},
        "doc_id": 1,
        "request_type": "loglikelihood",
        "request": {"context": "Second?", "continuation": " c"},
        "label": 0,
        "idx": 0,
    },
]

# metric_type "bpb" keeps only the target continuation, and string/list labels are
# always kept regardless of which continuation is the target.
OE_REQUESTS_BPB = [
    {
        "doc": {"any": "thing"},
        "doc_id": 0,
        "request_type": "loglikelihood",
        "request": {"context": "Q", "continuation": " a"},
        "label": 1,
        "idx": 0,
    },
    {
        "doc": {"any": "thing"},
        "doc_id": 0,
        "request_type": "loglikelihood",
        "request": {"context": "Q", "continuation": " b"},
        "label": 1,
        "idx": 1,
    },
    {
        "doc": {"any": "thing"},
        "doc_id": 1,
        "request_type": "loglikelihood",
        "request": {"context": "Q", "continuation": " c"},
        "label": None,
        "idx": 0,
    },
    {
        "doc": {"any": "thing"},
        "doc_id": 1,
        "request_type": "loglikelihood",
        "request": {"context": "Q", "continuation": " d"},
        "label": ["d", "D"],
        "idx": 1,
    },
]

OE_FAST_MC_REQUESTS = [
    {
        "doc": {"any": "thing"},
        "doc_id": 0,
        "request_type": "loglikelihood",
        "request": {"context": "P", "continuation": "x"},
        "label": 1,
        "idx": 0,
    },
    {
        "doc": {"any": "thing"},
        "doc_id": 0,
        "request_type": "loglikelihood",
        "request": {"context": "P", "continuation": "y"},
        "label": 1,
        "idx": 1,
    },
]


def build_base_samples(
    docs: List[Dict[str, Any]],
    *,
    model_ctx_len: int = 2048,
    fast_mc: bool = False,
    bos_token_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    task = ToyTask(
        docs,
        tokenizer=ToyTokenizer(bos_token_id=bos_token_id),
        dataset_path="toy",
        model_ctx_len=model_ctx_len,
        fast_mc=fast_mc,
    )
    return task.samples


@contextmanager
def stub_oe_requests(requests: List[Dict[str, Any]]) -> Iterator[None]:
    """Serve synthetic oe-eval requests to ``OEEvalTask`` instead of packaged data."""
    import lobotomy.eval.tasks as tasks_module

    original = tasks_module.load_oe_eval_requests
    tasks_module.load_oe_eval_requests = lambda *args, **kwargs: (None, requests)
    try:
        yield
    finally:
        tasks_module.load_oe_eval_requests = original


def build_oe_samples(
    requests: List[Dict[str, Any]],
    *,
    metric_type: str = "acc",
    model_ctx_len: int = 2048,
    fast_mc: bool = False,
    bos_token_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    with stub_oe_requests(requests):
        task = OEEvalTask(
            tokenizer=ToyTokenizer(bos_token_id=bos_token_id),
            dataset_path="toy",
            model_ctx_len=model_ctx_len,
            fast_mc=fast_mc,
            metric_type=metric_type,
        )
    return task.samples


GOLDENS: Dict[str, Any] = json.loads(
    (Path(__file__).parent / "prep_examples_goldens.json").read_text()
)


def _golden(name: str) -> Any:
    assert name in GOLDENS, f"missing golden {name!r}"
    return GOLDENS[name]


def test_base_samples():
    assert build_base_samples(BASE_DOCS) == _golden("base_samples")


def test_base_samples_truncated():
    assert build_base_samples(BASE_DOCS, model_ctx_len=4) == _golden("base_samples_truncated")


def test_base_samples_with_bos():
    assert build_base_samples(BASE_DOCS, bos_token_id=2) == _golden("base_samples_with_bos")


def test_base_samples_fast_mc():
    assert build_base_samples(FAST_MC_DOCS, fast_mc=True) == _golden("base_samples_fast_mc")


def test_oe_samples():
    assert build_oe_samples(OE_REQUESTS) == _golden("oe_samples")


def test_oe_samples_truncated():
    assert build_oe_samples(OE_REQUESTS, model_ctx_len=4) == _golden("oe_samples_truncated")


def test_oe_samples_bpb():
    assert build_oe_samples(OE_REQUESTS_BPB, metric_type="bpb") == _golden("oe_samples_bpb")


def test_oe_samples_fast_mc():
    assert build_oe_samples(OE_FAST_MC_REQUESTS, fast_mc=True) == _golden("oe_samples_fast_mc")


def test_oe_eval_task_requires_metric_type():
    # OEEvalTask used to fall back to the oe-eval task config for the metric type, but
    # the fallback crashed (reading self.metric_type before assignment) and every
    # registry entry passes one explicitly, so the parameter is now required.
    with stub_oe_requests(OE_REQUESTS):
        with pytest.raises(ValueError, match="metric_type"):
            OEEvalTask(tokenizer=ToyTokenizer(), dataset_path="toy")


def test_goldens_are_populated():
    # Guards against an empty GOLDENS dict silently passing every comparison above
    # if this file is edited carelessly.
    assert len(GOLDENS) == 8
