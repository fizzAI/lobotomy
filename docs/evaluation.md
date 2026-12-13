# Evaluation

`lobotomy.eval` provides in-loop evaluation tasks and metrics: corpus-level
cross-entropy and bits-per-byte (BPB) scoring, and long-context retrieval tasks.

The package is imported from
[fizz/olmo-in-loop-evals](https://cgit.allura.moe/git/fizz/olmo-in-loop-evals)
at commit `fb5b984df83a56d13c4890f9d440e6ad04e4f771`. The upstream Apache-2.0
license and changelog are retained in `libs/eval` as provenance. Python imports
use `lobotomy.eval` instead of `olmo_eval`.

Install with the `eval` extra:

```bash
uv sync --package cli --extra eval
```

## Corpus CE and BPB

Two tasks score a deterministic prefix of a corpus: `c4_en` (English validation
of [allenai/c4](https://huggingface.co/datasets/allenai/c4)) and `paloma_bpb`
(the `val` split of all 16 sources of
[allenai/paloma](https://huggingface.co/datasets/allenai/paloma), also
available per source as `paloma_{source}_bpb`). Both prepare the first 1,000
documents per source by default without downloading the full corpus.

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
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        metric.update(batch, logits)
results = metric.compute()  # {"ce_loss": nats/token, "bpb": bits/UTF-8 byte}
```

Labels are pre-shifted and padding is masked with `-100`. Every text token is
scored once, starting from BOS (or EOS when BOS is unavailable). Long documents
are split into chunks of at most `model_ctx_len` predictions that share one
context token. CE and BPB are computed from corpus totals (BPB weights original
UTF-8 bytes across documents), not per-document averages, so evaluate complete
documents: stopping partway through a document gives an invalid BPB. Distributed
metrics sum across ranks; partition samples without duplicates, because standard
distributed sampler padding biases the totals. Paloma is gated; accept its
access terms and authenticate with `HF_TOKEN` or an explicit `token` argument to
`Paloma`. Sampling is a deterministic prefix per source and is not Paloma's full
standardized benchmark protocol.

## Long-context tasks

- **Babilong** ([RMT-team/babilong](https://huggingface.co/datasets/RMT-team/babilong)):
  zero-shot BPB tasks `babilong_{length}_bpb_0shot` for `length` in `0k`, `1k`,
  `2k`, `4k`, `8k`, `16k`, `32k`, `64k`, `128k`, `256k`, `512k`, `1M`, `10M`
  (case-sensitive). Each option includes all QAs available at that length
  (QA1-20 for `0k`, QA1-10 through `1M`, QA1-5 for `10M`); context lengths are
  never combined. Prompts use `input + "\nQuestion: " + question + "\nAnswer:"`
  and only the gold `" " + target` continuation is scored. Data downloads on
  first use and is not bundled.
- **Phonebook**: synthetic retrieval after
  [Jelassi et al., §4.3](https://arxiv.org/abs/2402.01032v1), as
  `phonebook_{length}_bpb_2shot` with the same length labels. Prompts contain
  random names and phone numbers, two answered lookups, and a query; only the
  gold number is scored. This is a BPB adaptation, not the paper's accuracy
  metric. Books are generated locally and deterministically (seed 42, 100
  examples), with length budgeted in tokenizer tokens. Direct instantiation
  (`Phonebook(tokenizer, dataset_name="4k", num_samples=10, seed=42, ...)`)
  allows other seeds and sizes.

Use `ICLMetric(metric_type=task.metric_type)` for these tasks and read
`bpb_v2` from `metric.compute()`. Set `model_ctx_len` to accommodate the
passage, question, and answer; queries beyond it are truncated from the left.
Large lengths need substantial download space and host memory.

## Evaluation during pretraining

The pretrainer wires these tasks in through `recipe.eval.ppl` and
`recipe.eval.downstream` and the `lm_evaluator`/`downstream_evaluator`
callbacks; see [pretraining](pretraining.md#evaluation). Gold-answer BPB tasks
score answers longer than the model context with overlapping windows.
