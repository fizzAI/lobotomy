# Embedding training

`lobotomy-train-embeddings` finetunes a native lobotomy transformer checkpoint on
query/document pairs (single-device), using
[Nomic's unsupervised dataset](https://huggingface.co/datasets/nomicai/nomic-embed-unsupervised-data)
by default:

```bash
uv run --package embedding lobotomy-train-embeddings CHECKPOINT_DIR OUTPUT_DIR
```

The input checkpoint must contain `config.json` and `model_and_optim`, including
the original tokenizer configuration.

## Data caching

- The corpus downloads once to `$XDG_CACHE_HOME/lobotomy/embeddings` (or
  `~/.cache/lobotomy/embeddings`), outside `OUTPUT_DIR`, and is reused across
  runs. Pass `--work-dir PATH` to change the cache location.
- The unsupervised corpus is ~243 GiB across 981 Parquet files. Keep it on a
  volume with enough space and do not delete it between runs.
- Training streams the Parquet files directly without converting to Arrow
  (Arrow conversion takes over a day and doubles disk usage). Startup only
  checks that cached files are up to date; set `HF_HUB_OFFLINE=1` to skip that
  check.
- `--dataset supervised` (with `--hard-negatives N`) uses the same caching
  layout.

## Model and objectives

The trainer appends EOS after truncation, pools the final hidden state after the
LM head's normalization, L2-normalizes the embedding, and divides
query-to-document cosine similarity by `--temperature`. The saved checkpoint
keeps the LM head, so inference should use the same EOS pooling and
normalization.

- **FlatNCE (default)** vs. **InfoNCE (`--loss infonce`)**: FlatNCE excludes the
  positive from the normalizing denominator, so small batches continue producing
  gradients where InfoNCE can saturate at `log K`.
- **Singular value regularization (`--svr-weight W`)**: optional regularizer
  ([Li et al., 2026](https://aclanthology.org/2026.emnlp-main.682/)) that hinges
  the batch embedding spectrum above a floor (`--svr-leakage` sets the allowed
  concentrated spectral mass; `--svr-directions` sets the covered width). Off by
  default; the paper uses `a = 0`, `N = 384`, `W = 80`. It only takes effect
  when the microbatch has more rows than the embedding width (otherwise the
  trainer logs a warning and the term is inactive). Logged as
  `train/effective dimensionality` and `train/SVR loss`.

## Batching, schedule, and execution

- Training reads every split once until exhaustion; `--split` restricts to one
  split and `--steps N` caps optimizer updates.
- On each optimizer update, the trainer samples uniformly among splits that
  still have data; all microbatches in that update come from the chosen split.
  `--seed` controls split selection and shuffling, and `--shuffle-buffer` is
  divided across the selected splits.
- `--hard-negatives` sets the maximum hard negatives per query (`0` for in-batch
  only, `all` for every valid negative). Each negative is encoded with
  gradients, so `all` can use a large amount of memory.
- Sequences are padded to a multiple of 64 up to `--max-length` (override with
  `--pad-to-multiple-of`).
- `--gradient-accumulation-steps K` accumulates `K` microbatches per update;
  in-batch negatives stay within each microbatch. `--steps`, metrics, and
  checkpoint intervals count optimizer updates.
- The learning rate is constant by default. `--lr-schedule cosine` warms up over
  `--warmup-steps` and decays over `--steps` (which must be set). Each run
  starts a fresh optimizer, so loading a checkpoint restarts the schedule.
- Model overrides use Fizz syntax (`--model.block.sequence_mixer.backend=torch`,
  `--compile-model`, `--autocast bfloat16`, `--activation-checkpointing full`).
  Weight-incompatible architecture changes fail on load. Distributed trainer
  options are not used.

## Metrics, evaluation, and checkpoints

Console metrics are logged on step 1 and every `--log-interval` steps (default
10): objective loss, `train/ESS`, `train/mean cosine similarity`, and
`optim/total grad norm`.

- **`train/ESS`**: effective sample size of negative weights (`1` when gradients
  are spread evenly, approaching `1 / K` when one negative dominates). If a
  batch saturates, loss can keep falling while `optim/total grad norm` collapses.
- **`train/mean cosine similarity`**: values near `0` indicate unrelated texts
  point in unrelated directions; values climbing toward `1` indicate
  representation collapse (which can preserve pairwise ordering on STS-B while
  degrading retrieval). Read it alongside `eval/nanoBEIR`.

Inline evaluations:

- **STS-B (`--eval-interval N`)**: computes Spearman correlation of cosine
  similarity against human labels (`eval/STS-B spearman`) on the 1,379 test
  pairs (downloaded once per `--work-dir`; batch size controlled by
  `--eval-batch-size`, default 32).
- **NanoBEIR (`--retrieval-interval N`)**: computes per-task and mean nDCG@10 on
  [NanoBEIR](https://huggingface.co/collections/zeta-alpha-ai/nanobeir). Select
  tasks with `--retrieval-tasks` or `all` (13 tasks, ~57,000 texts). Evaluations
  run inline and block training, so choose a suitable interval or task subset.
  Treat scores as relative comparisons across checkpoints rather than full BEIR
  numbers.

Logging and checkpoints:

- **W&B**: enable with `--wandb` (`--wandb-project`, `--wandb-name`,
  `--wandb-entity`, `--wandb-group`; requires `WANDB_API_KEY` and the `wandb`
  extra). Logs every step plus CUDA memory and allocator retry/OOM counters
  (including on CUDA OOM).
- **Checkpoints**: `--checkpoint-interval N` writes synchronous checkpoints to
  `--checkpoint-dir` (local or remote, e.g. `hf://buckets/ORG/BUCKET/embeddings`)
  or `OUTPUT_DIR/checkpoints`; the final model is written to `OUTPUT_DIR`.
  Existing checkpoints are not overwritten. Loading a checkpoint starts a new
  run with a fresh optimizer and data stream.

## Exporting to Sentence Transformers

```bash
uv run --package embedding --extra export lobotomy-export-embeddings \
  CHECKPOINT_DIR OUTPUT_DIR --max-length 512
```

- Uses the checkpoint tokenizer and native Hugging Face converter, then adds
  last-token pooling and L2 normalization.
- Preserves tokenizer EOS handling when it matches training; slow tokenizers
  that cannot match it are rejected.
- Set `--max-length` to match the training sequence length.
- Validates the exported model by default (`--no-validate` skips validation;
  `--overwrite` replaces an existing directory).

Load the exported model with:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("OUTPUT_DIR", trust_remote_code=True)
embeddings = model.encode(["example text"])
```
