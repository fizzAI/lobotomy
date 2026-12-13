# Pretraining with Fizz

The Fizz pretrainer trains transformer language models with configurable model
shapes, optimizers, data mixtures, and single-device, DDP, or FSDP execution.
From the repository root:

```bash
uv run lobotomy-fizz-pretrain --help
uv run lobotomy-fizz-pretrain \
  --recipe.model_shape=10m-v3 \
  --trainer.save_folder=./checkpoints \
  --dry-run
```

`python -m lobotomy.pretrain.pretrain` is equivalent to the entry point.

## Configuration

All settings use `--section.field=value`; `--help` and `--dry-run` are the only
procedural flags. Use explicit `true`/`false` for booleans and quote list values
(`'--model.engram.layers=[0,6]'`). Unknown fields, duplicate assignments,
overlapping parent/child assignments, and removed flags fail. Argument order does
not select precedence.

Settings come in two layers. Typed `recipe.*` fields select presets and
coordinated behavior (model shape, data mix, precision, parallelism, load mode).
Native `model.*`, `dataset.*`, `data_loader.*`, `train_module.*`, and `trainer.*`
fields tune the constructed experiment. Recipe defaults and optimizer/scheduler
type selection happen first, native overrides follow, then dependent values are
derived and validated; explicit conflicting values fail.

`--dry-run` prints the recipe, the resolved experiment, and parameter counts
without downloading data, allocating the model, or initializing distributed
training. Training checkpoints save the recipe and the resolved configuration.

### Recipe choices

| Choice | Configuration |
| --- | --- |
| Model shape | `recipe.model_shape=50m-v3` (also `10m-v3`, `350m-v3`, `150m-v3.1`, `sub-3m-v4`) |
| Sliding windows | `recipe.attention=default_swa` or `default_noswa` |
| Position encoding | `recipe.positional_encoding=hope` or `rope` |
| Data mix / root | `recipe.data.mix=rambley_16k_pretrain_v2`, `recipe.data.root=...` |
| Training data mode | `recipe.data.mode=chunk` (default), `truncate`, or `pack` |
| Optimizer | `train_module.optim.type=muon` |
| Scheduler | `train_module.scheduler.type=linear_with_warmup`, `cos_with_warmup`, `air`, `wsd`, `constant_with_warmup`, `constant`, or `fractionation` |
| Learning rate / decay | `train_module.optim.lr`, `.weight_decay`, `.weight_decay_mode` |
| Scheduled warmup | `train_module.scheduler.warmup=2500` |
| Schedule-free warmup | `train_module.optim.warmup_steps=2500` |
| Global / microbatch tokens | `data_loader.global_batch_size`, `train_module.rank_microbatch_size` |
| Sequence length | `dataset.sequence_length` (updates train module, HoPE, and PPL defaults) |
| Original context length | `recipe.context.original_sequence_length=2048` (preserves the checkpoint's HoPE cutoff) |
| Context scaling | `recipe.context.scaling=yarn` (derives the expansion factor from the original and target lengths) |
| Duration cap | `trainer.max_duration.value=1000`, `trainer.max_duration.unit=steps` |
| Compilation | `train_module.compile_model=false`, `train_module.compile_mode=default` |
| Activation budget | `train_module.ac_config.activation_memory_budget=0.75` |
| Float8 / MXFP8 | `train_module.float8_config.enabled=true` (torchao extra) |
| Z loss | `train_module.z_loss_multiplier=0.0` |
| Load mode | `recipe.load_mode=continue`, `resume`, or `weights` |
| W&B | `trainer.callbacks.wandb.name`, `.project`, `.enabled` |

Feature switches (attention sinks, attention residuals, multi-token prediction,
looped transformers, hyperconnections, Engram, patch pretraining, feed-forward
variants) are covered in [model features](model-features.md).

## Model shapes

`recipe.model_shape` must name a shape in
`lobotomy.pretrain.models.MODEL_SHAPES`. The two trained workhorses:

- `350m-v3`: width 1,024, 28 layers, 16 virtual query heads, 2 KV heads at
  head_dim 128, SwiGLU hidden size 2,560. With the tied Rambley 16k embedding it
  has 369,221,632 parameters (352,444,416 excluding the embedding). The trained
  configuration adds virtual head attention with expansion 2 and 4-stream
  identity hyperconnections, for 342,618,160 parameters (325,840,944 excluding
  the embedding). Budget against the trained count.
- `10m-v3`: width 192, 16 layers, 12 virtual query heads, 2 KV heads at head_dim
  32, SwiGLU hidden size 480. The trained configuration with the same additions
  has 9,976,448 parameters (6,830,720 excluding the embedding).

Other tokenizers or architecture overrides change these counts. Parameter
reports also estimate the folded VHA-equivalent counts; those are hypothetical
GQA equivalents, not the trained model.

## Training data

`recipe.data.mix` selects a named mixture; `recipe.data.paths` reads explicit
shards instead, which is how a run reaches a local or already-tokenized corpus.
Each entry is a path or a glob, expanded when the dataset is built.

A training shard is a headerless array of token IDs, not an `.npy`-formatted
file, even though its name ends in `.npy`: the loader memory-maps it from byte
zero and divides the file size by the item size to find its length.
`numpy.save` prepends a header, which the loader would read as tokens, so write
shards with `tobytes()` or through `lobotomy.data.utils.write_array_to_disk`.
Without an explicit `dataset.dtype`, the dtype is the smallest unsigned integer
that holds the tokenizer vocabulary (`uint16` for the 16k Rambley tokenizers).

Three document-handling modes:

| Mode | Behavior |
| --- | --- |
| `chunk` (default) | Each file is a stream of consecutive, non-overlapping `dataset.sequence_length`-token sequences. Documents can span sequences; an incomplete tail per file is dropped. |
| `truncate` | Each document occupies one sequence, keeping only its first `dataset.sequence_length` tokens. Shorter documents are padded and padding is excluded from the loss. |
| `pack` | Short documents are packed together; unused space is padded. Long documents are truncated unless `dataset.long_doc_strategy=fragment` splits them into pieces. |

Packed mode enables `dataset.generate_doc_lengths=true` by default, so each
document gets independent causal attention and position indices. FlexAttention
(`flex`, `flex_flash`), FlashAttention 4, and the Ascend backends support these
boundaries. Packed targets exclude predictions from the last token of one
document to the first token of the next while preserving EOS predictions, and
multi-token prediction does not cross document boundaries. Packed mode supports
`dataset.source_group_size` to pack documents from multiple consecutive token
files together.

Both document-aware modes find documents through the tokenizer's EOS separators
and cache preprocessing indices under the work directory; they do not
retokenize. PPL evaluation always uses its padded document dataset.

## Precision and execution

Defaults are `recipe.precision=bf16-mixed` and `recipe.parallelism=auto`.

| Precision | Stored weights | Forward computation |
| --- | --- | --- |
| `bf16-mixed` | FP32 | BF16 autocast |
| `fp32` | FP32 | FP32 (set `model.block.sequence_mixer.backend=torch`) |
| `bf16-native` | BF16 | BF16 without autocast |

`model.residual_dtype=bfloat16` changes residual activations independently of
stored weights. Compilation is enabled by default; activation-memory-budget
checkpointing requires it.

`auto` parallelism uses single-device mode at `WORLD_SIZE=1` and DDP otherwise.
Explicit `single` rejects multiple processes, explicit `ddp` supports singleton
DDP, and `recipe.parallelism=fsdp` shards parameters, gradients, and optimizer
state with FSDP2. Distributed bookkeeping still initializes a process group.
Native precision and parallelism overrides must agree with the recipe.

For example, Muon with Hyperball across eight GPUs on one node:

```bash
torchrun --standalone --nproc-per-node=8 -m lobotomy.pretrain.pretrain \
  --recipe.parallelism=fsdp \
  --recipe.model_shape=50m-v3 \
  --recipe.data.mix=rambley_16k_pretrain_v2 \
  --recipe.download.train=true \
  --trainer.save_folder=./checkpoints/50m-fsdp \
  --trainer.work_dir=./work/50m-fsdp \
  --data_loader.global_batch_size=524288 \
  --train_module.rank_microbatch_size=65536 \
  --train_module.optim.type=muon \
  --train_module.optim.weight_decay=0.0 \
  --train_module.optim.weight_decay_mode=hyperball \
  --train_module.optim.adam_weight_decay_mode=none
```

Batch sizes are token counts: the global batch must be divisible by
`rank_microbatch_size * WORLD_SIZE`, and the microbatch must be divisible by the
sequence length. Smaller compatible microbatches accumulate gradients to keep
the same global batch.

FSDP supports AdamW, schedule-free, Muon, and Mechanic recipes, including
Hyperball. Mousse and KL-SOAP require single-device or DDP execution and are
rejected under FSDP.

### Float8 and MXFP8

`train_module.float8_config.enabled=true` (with the `torchao` extra) enables
float8 training. `train_module.float8_config.ao_mxfp8='{...}'` selects MXFP8,
which replaces backbone `nn.Linear` modules with torchao's `MXFP8Linear`,
quantizing activations, weights, and gradients in 32-element blocks of
`float8_e4m3fn`. It requires an SM100 GPU, BF16 parameters
(`recipe.precision=bf16-native`), and the `torchao` extra.

```bash
--train_module.float8_config.enabled=true \
--train_module.float8_config.ao_mxfp8='{scale_calculation_mode: rceil}'
```

Settings are `scale_calculation_mode` (`rceil` or `floor`), `kernel_preference`
(`auto` or `emulated`), and `wgrad_with_hp`. `auto` has no fallback and raises
when it cannot run; `emulated` uses PyTorch casts and FP32 matrix multiplies and
runs on any device. `ao_mxfp8` is mutually exclusive with `ao` and `ao_recipe`.
Linear modules whose sizes are not multiples of 32 keep their original
precision, as do the LM output projection and hyperconnection gate linears.
MXFP8 under FSDP2 is not validated.

`train_module.float8_config.modules_to_convert='[blocks.*.feed_forward.*]'`
limits conversion to matching `fnmatch` patterns, so mixed-precision runs can
convert only part of the model. Patterns matching nothing are rejected.

## Optimizers

Supported optimizers: `skip_step_adamw`, `muon`, `mousse`, `mechanic_adamw`,
`mechanic_muon`, `schedule_free_adamw`, `schedule_free_plus_adamw`.

- Schedule-free optimizers manage their own schedule and reject external
  schedulers; their averaging warmup defaults to twice
  `train_module.optim.warmup_steps` (`.c_warmup_steps` overrides it).
- For Muon/Mousse, Adam fallback decay is set through
  `train_module.optim.adam_weight_decay_mode`; `none` disables both decay and
  Hyperball projection for Adam groups. Hyperball requires full local matrices.
- `train_module.optim.aux_lr` sets a separate learning rate for embeddings,
  output heads, and vectors.
- Mechanic variants learn one global scale for cumulative base updates and
  default to `lr=1.0`; tuner options are `.s_init`, `.s_decay`,
  `.mechanic_betas`, `.mechanic_eps`, `.store_delta`.
- An updated `prejac` checkout enables KL-SOAP execution options
  (`train_module.optim.batch_size`, `.factor_workers`, `.cache_momentum`); see
  `../prejac/examples/benchmark_kl_soap.py` for measurement.

## Learning-rate schedules

Schedulers apply to each parameter group's initial LR. Beyond
`linear_with_warmup` and `cos_with_warmup`:

- `wsd` supports omitting either warmup or decay with a zero duration or
  fraction (`warmup_fraction`, `decay_fraction`, or absolute `decay`).
  `warmup=null` clears Fizz's absolute warmup default.
- `constant_with_warmup` and `constant` give a stable LR after warmup or
  throughout.
- `air` is affine inverse-square-root decay after warmup
  (`alpha_f` sets the final LR as a fraction of the peak, `time_scale_fraction`
  the decay time scale).
- `fractionation` repeats warmup, an optional stable phase, and linear decay
  every `interval` steps, so a run sees a sawtooth or repeated plateaus. Cycle
  timing ignores the training duration, so a run that stops mid-cycle ends above
  the LR floor.

## Patch pretraining

`recipe.patch.size` and `recipe.patch.frac` enable patch-level pretraining: a
fraction of the raw-token budget is spent predicting whole patches before
ordinary token training continues.

```bash
--recipe.patch.size=4 \
--recipe.patch.frac=0.80 \
--trainer.max_duration.unit=tokens \
--trainer.max_duration.value=100000000000
```

`frac` is the fraction of raw tokens, before compression, assigned to patch
prediction. Sequence lengths and batch sizes count transformer positions, so a
patch step reads `size` times as many raw tokens. PPL and downstream evaluations
are skipped for the whole patch phase and resume after the first token step. The
phase transition keeps model weights and the data cursor, rebuilds the
optimizer, and restarts the LR schedule with phase-local progress; it runs
exactly once across resumes. MTP, Engram, and normalized models are rejected.
With `model.lm_head.loss_implementation=fused_linear`, CUDA patch training uses
a fused Triton patch cross-entropy (validated separately, see
[testing](testing.md)).

## Checkpoints and resume

`trainer.load_path` selects the checkpoint and `recipe.load_mode` what to
restore:

| Mode | Model | Optimizer | Trainer state |
| --- | --- | --- | --- |
| `continue` (default) | Restore | Restore | Reset |
| `resume` | Restore | Restore | Restore |
| `weights` | Restore | Fresh | Reset |

Restored optimizer state can retain checkpoint precision; loading BF16 weights
into FP32 storage does not recover lost precision. The trainer checks
`trainer.save_folder` before `trainer.load_path`, so a resumed run needs a fresh
save folder to keep the source checkpoints. `trainer.no_checkpoints=true` also
disables automatic loading, so do not set it when resuming.

Use `recipe.load_mode=resume` when changing the number of workers on a
single-device or DDP run, and keep the complete checkpoint directory, including
all distributed shards and `train/rank*.pt` files. Keep the model, optimizer,
dataset order, global batch, and resolved patch schedule unchanged. When the
world size changes the trainer skips per-rank RNG restoration; the data cursor
is restored but later updates need not be bitwise identical.

## Downloads and work directories

`trainer.work_dir` defaults to the save folder, or `/tmp/olmo-core/dataset-cache`
for remote saves. `recipe.download.train=true` stages the selected mix under
`<work_dir>/data`; `recipe.download.directory=/shared/fizz-data` uses a shared
cache with evaluation data in its `eval-data` subdirectory. Downloads preserve
file locks, atomic staging, deduplication, and HF bucket batching
(`recipe.download.batch_size`, `.workers`). Conflicting custom paths, mix roots,
or tokenizers are rejected when automatic downloads are enabled.

## Evaluation

`recipe.eval.ppl=auto` preserves tokenizer-compatible evaluation selection.
Rambley mixes need `recipe.data.eval_root=...` or `recipe.download.eval=true`;
an explicit `recipe.eval.ppl=true` fails if the configuration is missing and
`false` disables only PPL. `recipe.eval.downstream=true` enables the task suite
independently. Intervals live on the callbacks
(`trainer.callbacks.lm_evaluator.eval_interval`,
`trainer.callbacks.downstream_evaluator.eval_interval`); overriding an absent
callback fails. Gold-answer BPB tasks score answers longer than the context with
overlapping windows, so every answer token is scored once. The available tasks
are described in [evaluation](evaluation.md).

## Export

Export a saved step to a Hugging Face model directory with
`lobotomy-export-hf`; see [Hugging Face checkpoints](hf.md).
