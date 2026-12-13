# Preference optimization

`lobotomy-train-preference` runs single-device offline preference optimization
on a native lobotomy checkpoint using paired preference data:

```bash
uv run --package preference lobotomy-train-preference CHECKPOINT_DIR OUTPUT_DIR \
  --dataset HuggingFaceH4/ultrafeedback_binarized
```

## Input data

Rows stream directly from a Hugging Face dataset (or local dataset directory)
and are tokenized on the fly when each batch is built, so no tokenized copy is
written to disk.

- `--dataset-config` selects a dataset configuration and `--split` restricts
  training to a single split.
- By default, training reads the `train` split (or samples uniformly across all
  splits if there is no `train` split). Training refuses to read the split
  selected for `--eval-split`.
- Each row must contain either:
  - an explicit `prompt` with `chosen` and `rejected` completions (message lists
    or plain strings), or
  - an implicit prompt, where `chosen` and `rejected` are message lists whose
    shared leading turns form the prompt.

```python
{
    "prompt": [{"role": "user", "content": "What color is the sky?"}],
    "chosen": [{"role": "assistant", "content": "It is blue."}],
    "rejected": [{"role": "assistant", "content": "It is green."}],
}
```

Rows that cannot be parsed as a valid pair are dropped and counted rather than
stopping the run.

## Objectives

Select the objective with `--objective`: `dpo` (default), `ipo`, `simpo`,
`orpo`, or `apo_zero`.

- **Reference-model objectives (`dpo`, `ipo`, `apo_zero`)**: compare the policy
  against a frozen reference model (a copy of the starting checkpoint on the
  same device, or `--reference-checkpoint`). This roughly doubles weight memory
  and adds one extra forward pass per completion.
  - `dpo` and `ipo` optimize the difference between the chosen and rejected
    implicit rewards.
  - `apo_zero` weights each completion individually by how close its reward is
    to zero. Because that weight shrinks as rewards drift from zero, a loss near
    zero after large drift indicates the run has stalled rather than converged;
    restart with a lower learning rate.
- **Reference-free objectives (`simpo`, `orpo`)**: require no reference model
  and average log probabilities over completion tokens so longer completions do
  not get larger margins by length. Use `--simpo-margin` for SimPO's target
  margin and `--orpo-weight` for ORPO's odds-ratio weight.

### Length normalization and `--beta`

By default, `dpo`, `ipo`, and `apo_zero` sum log probabilities over completion
tokens (matching their papers), which can couple the margin to completion length
on length-imbalanced data. Pass `--average-log-prob` to compare per-token means
instead (`simpo` and `orpo` always average). Logs report both
`train/logprob margin` (summed) and `train/per-token margin` (averaged; use this
to track trends).

Because each objective decays as it approaches its target margin, `--beta`
determines where optimization settles: roughly `2 / beta` for DPO,
`1 / (2 * beta)` for IPO, and `simpo-margin / beta` for SimPO (in the units the
objective uses). The default `beta=0.1` is sized for summed log probabilities on
~50-token completions. When using `--average-log-prob`, `beta=0.1` sets an
unreachable per-token target and can drive the policy into repetition; tune
`--beta` to a realistic margin for your data.

## Training details

- **Response masking**: the prompt is rendered through the checkpoint
  tokenizer's chat template with a generation prompt, and the full conversation
  is rendered separately. Only tokens after their shared prefix (including the
  completion terminator, never prompt tokens) are supervised.
- **Truncation**: conversations exceeding `--max-length` drop prompt tokens from
  the left first (keeping at least one prompt token), then truncate the
  completion tail.
- **Evaluation mode and fused loss**: log-likelihoods are computed with the
  model in `eval()` mode (even for checkpoints trained with dropout). Scoring
  uses the model's per-token loss, so
  `--model.lm_head.loss_implementation=fused_linear` (with `liger-kernel`)
  avoids materializing full vocabulary-sized logits.
- **Duration and schedule**: defaults to one pass over the dataset. Use
  `--epochs N` for multiple passes with reshuffling, and `--steps` to cap
  optimizer steps. `--lr-schedule cosine` decays over `--steps` (or published
  row count * `--epochs`). Because the row-count estimate includes rows that
  collation later drops, data may run out before decay finishes (a warning is
  logged).
- **Evaluation and checkpoints**: `--eval-split` evaluates a fixed held-out
  sample every `--eval-interval` steps. `--checkpoint-interval` saves under
  `OUTPUT_DIR/checkpoints` (or `--checkpoint-dir`); the final model is always
  written to `OUTPUT_DIR`.
- **Single-device only**: there is no sharding, data parallelism, or mid-run
  resume. To fit within device memory, use `--activation-checkpointing`,
  `--compile-model`, a smaller `--max-length`, or a smaller `--batch-size`.
