"""Held-out evaluation of trained embeddings on Semantic Textual Similarity."""

import torch
import torch.nn.functional as F


STS_DATASET = "mteb/stsbenchmark-sts"
STS_SPLIT = "test"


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
    similarities = []
    for start in range(0, len(sentences_a), batch_size):
        left = F.normalize(encode(sentences_a[start:start + batch_size]).float(), dim=-1)
        right = F.normalize(encode(sentences_b[start:start + batch_size]).float(), dim=-1)
        similarities.append((left * right).sum(dim=-1))
    return spearman(torch.cat(similarities), torch.tensor(scores))