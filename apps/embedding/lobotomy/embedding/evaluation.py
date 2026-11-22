"""Held-out evaluation of trained embeddings on Semantic Textual Similarity and retrieval."""

from typing import NamedTuple

import torch
import torch.nn.functional as F

STS_DATASET = "mteb/stsbenchmark-sts"
STS_SPLIT = "test"

NANOBEIR_TASKS = (
    "NanoArguAna",
    "NanoClimateFEVER",
    "NanoDBPedia",
    "NanoFEVER",
    "NanoFiQA2018",
    "NanoHotpotQA",
    "NanoMSMARCO",
    "NanoNFCorpus",
    "NanoNQ",
    "NanoQuoraRetrieval",
    "NanoSCIDOCS",
    "NanoSciFact",
    "NanoTouche2020",
)


class RetrievalTask(NamedTuple):
    """One NanoBEIR task: a small corpus, its queries, and its relevance judgements."""

    corpus_ids: list[str]
    corpus_texts: list[str]
    query_ids: list[str]
    query_texts: list[str]
    qrels: list[tuple[str, str, float]]


def embed_texts(encode, texts, batch_size):
    """One normalized embedding per text, encoded in batches."""
    return torch.cat(
        [
            F.normalize(encode(texts[start : start + batch_size]).float(), dim=-1)
            for start in range(0, len(texts), batch_size)
        ]
    )


def load_sts_pairs(dataset=STS_DATASET, split=STS_SPLIT, cache_dir=None):
    """Sentence pairs and their human similarity scores."""
    from datasets import load_dataset

    rows = load_dataset(dataset, split=split, cache_dir=cache_dir)
    return (
        [row["sentence1"] for row in rows],
        [row["sentence2"] for row in rows],
        [row["score"] for row in rows],
    )


def average_ranks(values):
    """Positions of ``values`` in ascending order, with tied values sharing their mean position."""
    order = torch.argsort(values)
    ordered = values[order]
    starts_group = torch.ones(len(values), dtype=torch.bool)
    starts_group[1:] = ordered[1:] != ordered[:-1]
    group = starts_group.cumsum(0) - 1
    positions = torch.arange(len(values), dtype=torch.float64)
    totals = torch.zeros(int(group[-1]) + 1, dtype=torch.float64).index_add_(0, group, positions)
    counts = torch.zeros_like(totals).index_add_(0, group, torch.ones_like(positions))
    ranks = torch.empty(len(values), dtype=torch.float64)
    ranks[order] = (totals / counts)[group]
    return ranks


def spearman(predicted, target):
    """Rank correlation between two score sequences, with tied values sharing their mean rank."""
    ranks = torch.stack([average_ranks(predicted), average_ranks(target)])
    return float(torch.corrcoef(ranks)[0, 1])


def sts_spearman(encode, sentences_a, sentences_b, scores, batch_size=32):
    """Spearman correlation between pair cosine similarity and human similarity scores.

    ``encode`` maps a list of texts to one embedding per text.
    """
    embeddings = embed_texts(encode, list(sentences_a) + list(sentences_b), batch_size)
    left, right = embeddings.split(len(sentences_a))
    return spearman((left * right).sum(dim=-1), torch.tensor(scores))


def selected_tasks(names):
    """NanoBEIR task names from ``all`` or a comma-separated list."""
    if names.strip().lower() == "all":
        return list(NANOBEIR_TASKS)
    tasks = [name.strip() for name in names.split(",") if name.strip()]
    unknown = [name for name in tasks if name not in NANOBEIR_TASKS]
    if unknown:
        raise ValueError(f"unknown NanoBEIR tasks: {', '.join(unknown)}")
    return tasks


def load_retrieval_task(name, cache_dir=None):
    """Corpus, queries, and relevance judgements for one NanoBEIR task."""
    from datasets import load_dataset

    dataset = f"zeta-alpha-ai/{name}"
    corpus = load_dataset(dataset, "corpus", split="train", cache_dir=cache_dir)
    queries = load_dataset(dataset, "queries", split="train", cache_dir=cache_dir)
    qrels = load_dataset(dataset, "qrels", split="train", cache_dir=cache_dir)
    return RetrievalTask(
        corpus_ids=[row["_id"] for row in corpus],
        corpus_texts=[row["text"] for row in corpus],
        query_ids=[row["_id"] for row in queries],
        query_texts=[row["text"] for row in queries],
        qrels=[(row["query-id"], row["corpus-id"], float(row.get("score", 1.0))) for row in qrels],
    )


def ndcg(retrieved, relevance, k=10):
    """Discounted cumulative gain of a ranked list, normalized by the best possible ordering.

    ``relevance`` maps document id to gain; documents it does not mention are irrelevant.
    """
    discounts = 1 / torch.log2(torch.arange(2, k + 2, dtype=torch.float64))
    gains = torch.tensor(
        [relevance.get(document, 0.0) for document in retrieved[:k]], dtype=torch.float64
    )
    ideal = torch.tensor(sorted(relevance.values(), reverse=True)[:k], dtype=torch.float64)
    if ideal.numel() == 0:
        return 0.0
    return float((gains * discounts[: len(gains)]).sum() / (ideal * discounts[: len(ideal)]).sum())


def retrieval_ndcg(encode, task, batch_size=32, k=10):
    """Mean nDCG@k over the queries of one retrieval task that have judgements."""
    documents = embed_texts(encode, task.corpus_texts, batch_size)
    queries = embed_texts(encode, task.query_texts, batch_size)
    relevance = {}
    for query_id, document_id, gain in task.qrels:
        relevance.setdefault(query_id, {})[document_id] = gain
    ranked = (queries @ documents.T).topk(min(k, len(documents)), dim=-1).indices.tolist()
    scores = [
        ndcg([task.corpus_ids[index] for index in row], relevance[query_id], k)
        for query_id, row in zip(task.query_ids, ranked, strict=False)
        if query_id in relevance
    ]
    return sum(scores) / len(scores)


def nanobeir_ndcg(encode, tasks, batch_size=32):
    """nDCG@10 for each of the given NanoBEIR tasks."""
    return {name: retrieval_ndcg(encode, task, batch_size) for name, task in tasks.items()}
