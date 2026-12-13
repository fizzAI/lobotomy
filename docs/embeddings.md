# Embedding training

`lobotomy-train-embeddings` trains a native lobotomy transformer checkpoint on
query/document pairs, single-device, using
[Nomic's unsupervised dataset](https://huggingface.co/datasets/nomicai/nomic-embed-unsupervised-data)
by default:

```bash
uv run --package embedding lobotomy-train-embeddings CHECKPOINT_DIR OUTPUT_DIR
```

The corpus downloads once to `$XDG_CACHE_HOME/lobotomy/embeddings` (or
`~/.cache/lobotomy/embeddings`), outside `OUTPUT_DIR`, and is reused by every
later run (`--work-dir PATH` relocates it). The unsupervised corpus is about
243 GiB across 981 parquet files; keep it where there is room and do not delete
it between runs. Training streams those parquet files directly and never
converts them to Arrow, which for this dataset takes over a day and doubles the
disk usage. Startup only checks that the downloaded files are current
(`HF_HUB_OFFLINE=1` skips that too). The supervised dataset
(`--dataset supervised`, with `--hard-negatives N`) uses the same layout.

The checkpoint must contain `config.json` and `model_and_optim`, including the
original tokenizer configuration. The trainer appends EOS after truncation,
pools the final hidden state after the LM head's normalization, normalizes the
embedding, and divides query-to-document cosine similarity by `--temperature`.
Training uses FlatNCE by default (`--loss infonce` for standard cross-entropy);
FlatNCE leaves the positive out of the normalizing sum, so small batches keep
producing gradient where InfoNCE saturates at `log K`. The saved checkpoint
retains the language model head, so use the same EOS pooling and normalization
for inference.

## Data and batching

Training reads every split once and runs until exhaustion; `--split` selects
one and `--steps N` caps the run. At each optimizer update the trainer chooses
uniformly among splits that still have data, and every microbatch in that update
comes from that split. `--seed` controls split selection and each split's
shuffle; `--shuffle-buffer` is divided across the selected splits. Up to
`--hard-negatives` hard negatives are sampled per query (`all` for every valid
negative, `0` for in-batch only); each negative is encoded with gradients, so
`all` can use very large amounts of memory. Microbatch sequences are padded to
a multiple of 64 up to `--max-length` (`--pad-to-multiple-of` changes this).
`--gradient-accumulation-steps K` accumulates K microbatches per update;
negatives stay within each microbatch. `--steps`, metrics, and checkpoint
intervals all count optimizer updates.

`--svr-weight W` adds singular value regularization
([Li et al., 2026](https://aclanthology.org/2026.emnlp-main.682/)) on top of
either objective, hinging the batch embedding spectrum up to a floor
(`--svr-leakage` is the share of spectral mass allowed to stay concentrated,
`--svr-directions` the covered width). It only acts when the microbatch has more
rows than the floor needs: with fewer rows than the embedding width the trainer
warns and the term does nothing. The paper's setting is `a = 0`, `N = 384`,
`W = 80`. `train/effective dimensionality` reports what the term raises;
`train/SVR loss` its weighted contribution. Off by default.

The learning rate is constant by default; `--lr-schedule cosine` warms up over
`--warmup-steps` and decays across the `--steps` budget, which it therefore
requires. Each run starts a fresh optimizer, so resuming from a checkpoint
restarts the schedule. Execution settings use the same `--model.field=value`
syntax as Fizz (`--model.block.sequence_mixer.backend=torch`, `--compile-model`,
`--autocast bfloat16`, `--activation-checkpointing full`); weight-incompatible
architecture changes fail when loading. Distributed trainer options are not
used here.

## Metrics and evaluation

Console metrics report on step 1 and every 10 steps by default
(`--log-interval`): the objective loss, `train/ESS`, `train/mean cosine
similarity`, and `optim/total grad norm`. ESS is the effective sample size of
the negative weights (1 when the gradient is shared evenly, toward `1 / K` when
one negative dominates). A saturated batch keeps reporting a falling loss while
its gradient norm collapses, which is the real reason to stop trusting the
loss. Mean cosine similarity near zero means unrelated texts land in unrelated
directions; a climb toward one means the space is collapsing into a narrow cone,
which preserves pairwise ordering (what STS-B scores) while hurting retrieval, so
read it next to `eval/nanoBEIR`.

- `--eval-interval N` scores the STS-B test split (Spearman correlation of
  cosine similarity against human labels, `eval/STS-B spearman`) every N steps.
  The 1,379 pairs download once per `--work-dir`; `--eval-batch-size` sets the
  encoding batch (default 32).
- `--retrieval-interval N` scores
  [NanoBEIR](https://huggingface.co/collections/zeta-alpha-ai/nanobeir) (nDCG@10
  per task and mean) every N steps. Tasks ship their own corpora; `--retrieval-tasks`
  selects a list or `all` (13 tasks, about 57,000 texts per evaluation). Each
  evaluation runs inline and blocks training, so pick a longer interval or a
  shorter list when that is too slow. Small corpora make these scores easier
  than full BEIR ones; read them as a relative signal across checkpoints.

W&B logging (`--wandb`, `--wandb-project`, `--wandb-name`, `--wandb-entity`,
`--wandb-group`, requires `WANDB_API_KEY` and the `wandb` extra) reports every
step and, on CUDA, current/peak allocated and reserved memory, inactive split
memory, and cumulative allocator retries and OOMs, including on CUDA OOM.

`--checkpoint-interval N` writes synchronous checkpoints to
`--checkpoint-dir` (local or remote, e.g. `hf://buckets/ORG/BUCKET/embeddings`)
or `OUTPUT_DIR/checkpoints`; the final model always goes to `OUTPUT_DIR`.
Existing checkpoints are not overwritten. Loading one starts a new run with a
fresh optimizer and data stream.

## Export

Export an embedding checkpoint to a local Sentence Transformers model:

```bash
uv run --package embedding --extra export lobotomy-export-embeddings CHECKPOINT_DIR OUTPUT_DIR --max-length 512
```

The export uses the checkpoint tokenizer and the native Hugging Face converter,
then adds last-token pooling and L2 normalization. It preserves tokenizer EOS
handling when it matches training; slow tokenizers that cannot match it are
rejected. `--max-length` should be the training sequence length. Conversion
validates the exported model by default (`--no-validate` skips, `--overwrite`
replaces an existing directory). Load with:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("OUTPUT_DIR", trust_remote_code=True)
embeddings = model.encode(["example text"])
```
