# Evaluation

`lobotomy.eval` provides in-loop evaluation tasks and metrics for corpus-level
cross-entropy, bits-per-byte (BPB), and long-context retrieval.

This package was imported from
[fizz/olmo-in-loop-evals](https://cgit.allura.moe/git/fizz/olmo-in-loop-evals)
(commit `fb5b984df83a56d13c4890f9d440e6ad04e4f771`). The upstream Apache-2.0
license and changelog are kept in `libs/eval` for provenance. Imports use
`lobotomy.eval` instead of `olmo_eval`.

Install the `eval` extra to use it:

```bash
uv sync --package cli --extra eval
```

## Corpus CE and BPB

Two tasks score a deterministic prefix of a corpus (the first 1,000 documents
per source by default, without downloading the full dataset):

- **`c4_en`**: English validation split of
  [allenai/c4](https://huggingface.co/datasets/allenai/c4).
- **`paloma_bpb`**: `val` split of all 16 sources of
  [allenai/paloma](https://huggingface.co/datasets/allenai/paloma) (also
  available individually as `paloma_{source}_bpb`). Paloma is a gated dataset:
  accept its terms on Hugging Face and authenticate with `HF_TOKEN` or pass
  `token` to `Paloma`. Note that prefix sampling is not Paloma's full
  standardized benchmark protocol.

Example usage:

```python
from torch.utils.data import DataLoader
from lobotomy.eval import C4Metric, PalomaMetric, build_task

task = build_task("c4_en", tokenizer, model_ctx_len=2048)
loader = DataLoader(task, batch_size=8, collate_fn=task.collate_fn)
metric = C4Metric().to(device)

model.eval()
with torch.no_grad():
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        ).logits
        metric.update(batch, logits)

results = metric.compute()  # {"ce_loss": nats/token, "bpb": bits/UTF-8 byte}
```

Scoring details:

- Labels are pre-shifted and padding is masked with `-100`.
- Every text token is scored once, starting from BOS (or EOS if BOS is unset).
- Long documents are split into chunks of at most `model_ctx_len` predictions
  that share one context token.
- CE and BPB are computed from corpus totals (BPB weights original UTF-8 bytes
  across documents), not per-document averages. Always evaluate complete
  documents; stopping mid-document produces an invalid BPB.
- Distributed metrics sum across ranks. Partition samples without duplicates,
  since standard distributed-sampler padding biases the totals.

## Long-context retrieval tasks

Both long-context suites use `ICLMetric(metric_type=task.metric_type)` and
report `bpb_v2` in `metric.compute()`. Set `model_ctx_len` large enough for the
passage, question, and answer; prompts exceeding it are truncated from the left.
Large context lengths require substantial download space and host memory.

- **Babilong** ([RMT-team/babilong](https://huggingface.co/datasets/RMT-team/babilong)):
  zero-shot BPB tasks named `babilong_{length}_bpb_0shot` for `length` in
  `0k`, `1k`, `2k`, `4k`, `8k`, `16k`, `32k`, `64k`, `128k`, `256k`, `512k`,
  `1M`, `10M` (case-sensitive). Each length includes all QAs available for that
  length (QA1-20 for `0k`, QA1-10 through `1M`, QA1-5 for `10M`); lengths are
  not combined. Prompts use `input + "\nQuestion: " + question + "\nAnswer:"`
  and only the gold `" " + target` continuation is scored. Data downloads on
  first use.
- **Phonebook**: synthetic retrieval based on
  [Jelassi et al., §4.3](https://arxiv.org/abs/2402.01032v1), named
  `phonebook_{length}_bpb_2shot` with the same length labels. Prompts list
  random names and phone numbers, two answered lookups, and a query; only the
  gold number is scored. (This is a BPB adaptation, not the paper's accuracy
  metric.) Books are generated locally and deterministically (seed 42, 100
  examples) with length budgeted in tokenizer tokens. Instantiate
  `Phonebook(tokenizer, dataset_name="4k", num_samples=10, seed=42, ...)`
  directly for other seeds or sizes.

## Evaluation during pretraining

In Fizz, configure evaluation with `recipe.eval.ppl`, `recipe.eval.downstream`,
and the `lm_evaluator` / `downstream_evaluator` callbacks. See
[pretraining](pretraining.md#evaluation). Gold-answer BPB tasks score answers
longer than the model context using overlapping windows.
