"""Plain next-token evaluation on C4 English."""

import math
from itertools import islice
from typing import Any

import datasets
import torch
import torch.nn.functional as F
from torchmetrics import Metric

from .tokenizer import Tokenizer


class C4English(torch.utils.data.Dataset):
    """A bounded, deterministic prefix of streamed C4 English validation documents.

    Score all text tokens, conditioning the first on BOS (or EOS if BOS is absent).
    Chunks share one input token at their boundary; context otherwise resets per chunk.
    Original document bytes are attached to its last chunk, so BPB requires a full pass
    over the selected samples. No EOS targets or cross-document predictions are added.
    """

    metric_type = "ce_loss_bpb"

    def __init__(
        self,
        tokenizer: Tokenizer,
        model_ctx_len: int = 2048,
        fixed_ctx_len: bool = False,
        num_samples: int = 1000,
    ):
        if model_ctx_len < 1 or num_samples < 1:
            raise ValueError("model_ctx_len and num_samples must be positive")
        self.tokenizer = tokenizer
        self.model_ctx_len = model_ctx_len
        self.fixed_ctx_len = fixed_ctx_len
        self.samples: list[dict[str, Any]] = []
        data = self.load_documents(num_samples)
        prefix = tokenizer.bos_token_id
        if prefix is None:
            prefix = tokenizer.eos_token_id
        for doc_id, doc in enumerate(data):
            text = doc["text"]
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if not text or not tokens:
                continue
            sequence = [prefix, *tokens]
            for start in range(0, len(tokens), model_ctx_len):
                end = min(start + model_ctx_len, len(tokens))
                self.samples.append(
                    {
                        "doc_id": doc_id,
                        "input_ids": sequence[start:end],
                        "labels": sequence[start + 1 : end + 1],
                        "byte_count": len(text.encode("utf-8")) if end == len(tokens) else 0,
                    }
                )
        if not self.samples:
            raise ValueError("Selected documents contain no tokens to score")

    def load_documents(self, num_samples: int):
        data = datasets.load_dataset("allenai/c4", "en", split="validation", streaming=True)
        return islice(data, num_samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]

    @property
    def max_sequence_length(self) -> int:
        if self.fixed_ctx_len:
            return self.model_ctx_len
        return max(len(sample["input_ids"]) for sample in self.samples)

    def collate_fn(self, data):
        length = (
            self.model_ctx_len if self.fixed_ctx_len else max(len(x["input_ids"]) for x in data)
        )
        input_ids = torch.full((len(data), length), self.tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full((len(data), length), -100, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for i, sample in enumerate(data):
            size = len(sample["input_ids"])
            input_ids[i, :size] = torch.tensor(sample["input_ids"])
            labels[i, :size] = torch.tensor(sample["labels"])
            attention_mask[i, :size] = 1
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "byte_count": torch.tensor([x["byte_count"] for x in data]),
        }


class C4Metric(Metric):
    """Corpus CE in nats/token and BPB, with distributed sum reduction.

    Logits align directly with the already shifted batch labels. Evaluate every
    chunk exactly once, without distributed sampler padding/duplicate samples.
    """

    full_state_update = False

    def __init__(self):
        super().__init__(sync_on_compute=True)
        self.add_state(
            "total_nll", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum"
        )
        self.add_state(
            "total_tokens", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum"
        )
        self.add_state(
            "total_bytes", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum"
        )

    def update(self, batch: dict[str, Any], lm_logits: torch.Tensor):
        labels = batch["labels"].to(lm_logits.device)
        if lm_logits.ndim != 3 or lm_logits.shape[:2] != labels.shape:
            raise ValueError("Expected logits shaped [batch, sequence, vocabulary] matching labels")
        with torch.no_grad():
            losses = F.cross_entropy(
                lm_logits.float().reshape(-1, lm_logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            )
            self.total_nll += losses.double().sum().to(self.total_nll.device)
            self.total_tokens += labels.ne(-100).sum().to(self.total_tokens.device)
            self.total_bytes += batch["byte_count"].sum().to(self.total_bytes.device)

    def compute(self) -> dict[str, torch.Tensor]:
        if self.total_tokens == 0 or self.total_bytes == 0:
            raise ValueError("CE/BPB requires scored tokens and at least one complete document")
        return {
            "ce_loss": self.total_nll / self.total_tokens,
            "bpb": self.total_nll / (math.log(2) * self.total_bytes),
        }
