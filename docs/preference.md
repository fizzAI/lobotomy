# Preference optimization

`lobotomy-train-preference` optimizes a native lobotomy checkpoint on paired
preference data, single-device:

```bash
uv run --package preference lobotomy-train-preference CHECKPOINT_DIR OUTPUT_DIR \
  --dataset HuggingFaceH4/ultrafeedback_binarized
```

Rows stream from a Hugging Face dataset (a local directory works too) and are
tokenized when their batch is built, so no tokenized copy is written.
`--dataset-config` selects a configuration and `--split` restricts the run to
one split. By default training reads the `train` split, or every split when
there is none, choosing uniformly so uneven splits are consumed at the same
rate. A run refused to train on its own evaluation split.

Each row is an explicit `prompt` with `chosen` and `rejected` completions, or an
implicit prompt where the prompt is the opening turns the two completions share:

```python
{"prompt": [{"role": "user", "content": "What color is the sky?"}],
 "chosen": [{"role": "assistant", "content": "It is blue."}],
 "rejected": [{"role": "assistant", "content": "It is green."}]}
```

Plain strings work too. An implicit prompt requires message lists. Rows that
cannot be read as a pair are dropped and counted rather than ending the run.

## Objectives

`--objective` selects `dpo` (default), `ipo`, `simpo`, `orpo`, or `apo_zero`.
DPO, IPO, and APO-zero compare the policy against a frozen reference model (a
copy of the starting checkpoint on the same device, or
`--reference-checkpoint`), which costs roughly twice the weight memory and one
extra forward pass per completion. SimPO and ORPO need no reference.

- DPO and IPO act on the difference between the two completions' implicit
  rewards; APO-zero weights each completion on its own by how close its reward
  is to zero, correcting the completion that has not yet moved from the
  reference. Because its weight shrinks as a reward leaves zero, a run whose
  loss sits at zero after large reward drift has stopped rather than converged;
  restart with a lower learning rate.
- SimPO and ORPO average over completion tokens, so a longer completion does not
  earn a larger margin by length. `--simpo-margin` sets SimPO's target margin,
  `--orpo-weight` the weight of ORPO's odds-ratio term.

By default the log-probability objectives compare their sums, as their papers
do, which makes the margin partly measure completion length on length-imbalanced
data. `--average-log-prob` compares per-token means instead (SimPO and ORPO
already average). Reported margins come as `train/logprob margin` (summed) and
`train/per-token margin` (per-token, the one to read as a trend).

Every objective pushes toward a margin and decays as it approaches one, so
`--beta` chooses where the run stops, not only how hard it starts: the targets
are roughly `2 / beta` (DPO), `1 / (2 * beta)` (IPO), and
`simpo-margin / beta` (SimPO) in the units the objective works in. The default
`beta=0.1` was chosen for summed log probabilities of fifty-token completions;
per token it targets a margin nothing reaches, and a run that never approaches
its target keeps going until the policy repeats one token. Set `--beta` for a
margin the model can hold on your data.

## Training details

The response span comes from the checkpoint tokenizer's chat template: the
prompt is rendered with a generation prompt, the full conversation is rendered,
and only tokens beyond what the two renders share are supervised (including the
completion's terminator, never a prompt token). Conversations longer than
`--max-length` lose prompt tokens from the left first, keeping one prompt token
of context, then the completion tail.

Likelihoods are measured with the model in evaluation mode, including for
checkpoints trained with dropout. Scoring uses the model's own per-token loss,
so `--model.lm_head.loss_implementation=fused_linear` (with `liger-kernel`
installed) avoids materializing vocabulary-sized logits.

A run makes one pass over the data by default; `--epochs N` makes N passes with
reshuffling between them, and `--steps` caps optimizer steps.
`--lr-schedule cosine` decays over the expected step count (`--steps`, else
published row counts times `--epochs`); the estimate counts rows collation will
drop, so data can run out mid-decay (the run warns).

`--eval-split` scores a fixed held-out sample every `--eval-interval` steps.
`--checkpoint-interval` writes checkpoints under `OUTPUT_DIR/checkpoints` or
`--checkpoint-dir`; the final model always goes to `OUTPUT_DIR`.

Runs are single-device with no sharding, no data-parallel split, and no mid-run
resumption. Use `--activation-checkpointing`, `--compile-model`, a smaller
`--max-length`, or a smaller `--batch-size` to fit device memory.
