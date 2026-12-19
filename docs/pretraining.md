# Pretraining with Fizz

The Fizz pretrainer (`lobotomy-fizz-pretrain`, or
`python -m lobotomy.pretrain.pretrain`) trains transformer language models on a
single device, DDP, or FSDP.

```bash
uv run lobotomy-fizz-pretrain --help
uv run lobotomy-fizz-pretrain \
  --recipe.model_shape=10m-v3 \
  --trainer.save_folder=./checkpoints \
  --dry-run
```

## Configuration

Every setting uses `--section.field=value`. The only standalone flags are
`--help` and `--dry-run`.

- Use explicit `true` or `false` for booleans.
- Quote list values in your shell (for example, `'--model.engram.layers=[0,6]'`).
- Unknown fields, duplicate assignments, overlapping parent/child assignments,
  and removed flags fail immediately. Argument order does not affect precedence.

Configuration is resolved in two layers:

1. **`recipe.*` fields** select high-level presets and coordinated behavior
   (model shape, data mix, precision, parallelism, load mode).
2. **Native fields** (`model.*`, `dataset.*`, `data_loader.*`, `train_module.*`,
   `trainer.*`) override individual fields on the constructed experiment.

Recipe defaults and optimizer/scheduler types are applied first, followed by
native overrides. Dependent values are then derived and validated; explicit
conflicting values fail.

Use `--dry-run` to print the resolved recipe, experiment config, and parameter
counts without downloading data, allocating the model, or initializing
distributed training. Training checkpoints save both the recipe and the resolved
configuration.

### Common options

**Model and context**

| Setting | Example / values |
| --- | --- |
| Model shape | `recipe.model_shape=50m-v3` (`10m-v3`, `350m-v3`, `150m-v3.1`, `sub-3m-v4`) |
| Sliding windows | `recipe.attention=default_swa` or `default_noswa` |
| Position encoding | `recipe.positional_encoding=hope` or `rope` |
| Sequence length | `dataset.sequence_length` (updates train module, HoPE, and PPL defaults) |
| Original context length | `recipe.context.original_sequence_length=2048` (keeps the checkpoint's HoPE cutoff) |
| Context scaling | `recipe.context.scaling=yarn` (derives the factor from original and target lengths) |

**Data and batching**

| Setting | Example / values |
| --- | --- |
| Data mix / root | `recipe.data.mix=rambley_16k_pretrain_v2`, `recipe.data.root=...` |
| Document mode | `recipe.data.mode=chunk` (default), `truncate`, or `pack` |
| Global / microbatch tokens | `data_loader.global_batch_size`, `train_module.rank_microbatch_size` |
| Duration cap | `trainer.max_duration.value=1000`, `trainer.max_duration.unit=steps` |

**Optimization**

| Setting | Example / values |
| --- | --- |
| Optimizer | `train_module.optim.type=muon` |
| Scheduler | `train_module.scheduler.type=linear_with_warmup`, `cos_with_warmup`, `air`, `wsd`, `constant_with_warmup`, `constant`, `fractionation` |
| Learning rate / decay | `train_module.optim.lr`, `.weight_decay`, `.weight_decay_mode` |
| Scheduled warmup | `train_module.scheduler.warmup=2500` |
| Schedule-free warmup | `train_module.optim.warmup_steps=2500` |
| Z-loss | `train_module.z_loss_multiplier=0.0` |

**Execution, checkpoints, and logging**

| Setting | Example / values |
| --- | --- |
| Compilation | `train_module.compile_model=false`, `train_module.compile_mode=default` |
| Activation checkpointing | `train_module.ac_config.activation_memory_budget=0.75` |
| Float8 / MXFP8 | `train_module.float8_config.enabled=true` (requires `torchao` extra) |
| Load mode | `recipe.load_mode=continue`, `resume`, or `weights` |
| W&B | `trainer.callbacks.wandb.name`, `.project`, `.enabled` |

Architecture options (attention sinks, attention residuals, multi-token
prediction, looped transformers, hyperconnections, Engram, and feed-forward
variants) are documented in [model features](model-features.md).

## Model shapes

`recipe.model_shape` must match an entry in `lobotomy.pretrain.models.MODEL_SHAPES`.
The two primary shapes:

- **`350m-v3`**: width 1,024, 28 layers, 16 virtual query heads, 2 KV heads
  (head dim 128), SwiGLU hidden size 2,560.
  - Base shape (with tied Rambley 16k embeddings): 369,221,632 parameters
    (352,444,416 non-embedding).
  - Trained configuration (adding virtual head attention with expansion 2 and
    4-stream identity hyperconnections): 342,618,160 parameters (325,840,944
    non-embedding). Budget against this trained count.
- **`10m-v3`**: width 192, 16 layers, 12 virtual query heads, 2 KV heads
  (head dim 32), SwiGLU hidden size 480.
  - Trained configuration (with the same VHA and hyperconnection additions):
    9,976,448 parameters (6,830,720 non-embedding).

Different tokenizers or architecture overrides change these counts. Parameter
reports also print a folded VHA-equivalent count; that figure is a hypothetical
GQA equivalent, not the actual trained model.

## Training data

Use `recipe.data.mix` for a named mixture, or `recipe.data.paths` to pass
explicit shard paths or globs (expanded when the dataset is built) for local or
pre-tokenized corpora.

### Shard format

Even though shard filenames end in `.npy`, a training shard is a **headerless**
array of token IDs, not a standard NumPy `.npy` file. The loader memory-maps
the file from byte 0 and divides the file size by the element size to determine
its length.

Do not use `numpy.save`, because its header will be read as token IDs. Write
shards with `array.tobytes()` or `lobotomy.data.utils.write_array_to_disk`. If
`dataset.dtype` is not set, it defaults to the smallest unsigned integer that
fits the tokenizer vocabulary (`uint16` for the 16k Rambley tokenizers).

### Document modes

| Mode | Behavior |
| --- | --- |
| `chunk` (default) | Reads each file as a stream of consecutive, non-overlapping `dataset.sequence_length` chunks. Documents can cross chunk boundaries; an incomplete tail at the end of a file is dropped. |
| `truncate` | Places one document per sequence, keeping only the first `dataset.sequence_length` tokens. Shorter documents are padded, and padding is excluded from the loss. |
| `pack` | Packs short documents together and pads any unused space. Long documents are truncated unless `dataset.long_doc_strategy=fragment` splits them across sequences. |

In `pack` mode:

- `dataset.generate_doc_lengths=true` is enabled by default so each document
  gets independent causal attention and position indices. FlexAttention
  (`flex`, `flex_flash`), FlashAttention 4, and the Ascend backends support
  document boundaries.
- Targets exclude predictions from the last token of one document to the first
  token of the next, while still predicting EOS. Multi-token prediction does not
  cross document boundaries.
- `dataset.source_group_size` lets you pack documents across multiple
  consecutive token files.

Both `truncate` and `pack` detect document boundaries using the tokenizer's EOS
token and cache their preprocessing indices under `trainer.work_dir` without
retokenizing. PPL evaluation always uses its own padded document dataset.

## Precision and parallelism

The defaults are `recipe.precision=bf16-mixed` and `recipe.parallelism=auto`.

| Precision | Stored weights | Forward computation |
| --- | --- | --- |
| `bf16-mixed` | FP32 | BF16 autocast |
| `fp32` | FP32 | FP32 (set `model.block.sequence_mixer.backend=torch`) |
| `bf16-native` | BF16 | BF16 without autocast |

`model.residual_dtype=bfloat16` sets residual activation precision independently
of stored weights. Model compilation is enabled by default and is required for
activation-memory-budget checkpointing.

Parallelism modes:

- `auto`: single-device when `WORLD_SIZE=1`, DDP otherwise.
- `single`: rejects multiple processes.
- `ddp`: supports single-process or multi-process DDP.
- `fsdp`: shards parameters, gradients, and optimizer state with FSDP2.

Distributed bookkeeping initializes a process group in all modes. Native
precision and parallelism overrides must agree with the recipe.

Batch sizes are specified in **tokens**:

- `data_loader.global_batch_size` must be divisible by
  `train_module.rank_microbatch_size * WORLD_SIZE`.
- `train_module.rank_microbatch_size` must be divisible by
  `dataset.sequence_length`.
- Smaller compatible microbatches accumulate gradients to maintain the same
  global batch size.

FSDP supports AdamW, schedule-free, Muon, and Mechanic optimizers (including
Hyperball). Mousse and KL-SOAP require single-device or DDP execution and are
rejected under FSDP.

Example (Muon with Hyperball across 8 GPUs with FSDP):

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

Zero-initialized matrices, such as the virtual-head postmix projection and the
dynamic-convolution filter generators, are kept out of the Hyperball projection.
A zero matrix has no direction on its fixed-norm sphere, so the projection would
pin it at zero. To apply Hyperball to them anyway, for example after resuming
from a pretrained checkpoint where they are no longer zero, set
`train_module.optim.hyperball_exempt_ignore` to a list of parameter-name glob
patterns.

### Float8 and MXFP8

Enable float8 training with `train_module.float8_config.enabled=true` (requires
the `torchao` extra).

To use MXFP8, set `train_module.float8_config.ao_mxfp8`:

```bash
--train_module.float8_config.enabled=true \
--train_module.float8_config.ao_mxfp8='{scale_calculation_mode: rceil}'
```

MXFP8 replaces backbone `nn.Linear` modules with torchao's `MXFP8Linear`,
quantizing activations, weights, and gradients in 32-element blocks of
`float8_e4m3fn`. Requirements and behavior:

- Requires an SM100 GPU, BF16 parameters (`recipe.precision=bf16-native`), and
  the `torchao` extra.
- Supported fields in `ao_mxfp8`: `scale_calculation_mode` (`rceil` or `floor`),
  `kernel_preference` (`auto` or `emulated`), and `wgrad_with_hp`.
  `auto` raises an error if it cannot run; `emulated` uses PyTorch casts and
  FP32 matmuls so it can run on any device.
- `ao_mxfp8` cannot be combined with `ao` or `ao_recipe`.
- Linear layers whose dimensions are not multiples of 32, the LM output
  projection, and hyperconnection gate linears stay in their original precision.
- MXFP8 under FSDP2 is not validated.

To convert only a subset of modules, pass `fnmatch` patterns to
`train_module.float8_config.modules_to_convert` (for example,
`'[blocks.*.feed_forward.*]'`). Patterns that match no modules are rejected.

## Optimizers

Supported values for `train_module.optim.type`:

- `skip_step_adamw`
- `muon`
- `mousse`
- `kl_soap`, `skip_step_kl_soap`
- `foam`, `kl_foam`, `skip_step_kl_foam`
- `mechanic_adamw`, `mechanic_muon`
- `schedule_free_adamw`, `schedule_free_plus_adamw`

Optimizer-specific notes:

- **Schedule-free**: manages its own schedule and rejects external schedulers.
  Its averaging warmup defaults to `2 * train_module.optim.warmup_steps`
  (override with `.c_warmup_steps`).
- **Muon / Mousse**: configure Adam fallback decay with
  `train_module.optim.adam_weight_decay_mode` (`none` disables both weight decay
  and Hyperball projection for Adam parameter groups). Hyperball requires full
  local matrices.
- **Auxiliary learning rate**: `train_module.optim.aux_lr` sets a separate
  learning rate for embeddings, output heads, and 1D vectors.
- **Mechanic**: learns a single global scale for cumulative base updates and
  defaults to `lr=1.0`. Tuner options are `.s_init`, `.s_decay`,
  `.mechanic_betas`, `.mechanic_eps`, and `.store_delta`.
- **KL-SOAP**: supports execution options `train_module.optim.batch_size`,
  `.factor_workers`, and `.cache_momentum`.
- **FOAM / KL-FOAM**: one-sided factored preconditioning for hidden matrices with
  AdamW for embeddings, output heads, and vectors. `precondition_frequency` sets the
  eigendecomposition interval and `tolerance` skips refreshes when the input factor is
  already close to diagonal. `kl_foam` defaults to `mode=full_kl`; set
  `train_module.optim.mode=partial_kl` for the partial KL ablation.

## Learning-rate schedules

Schedulers scale each parameter group's initial learning rate. In addition to
`linear_with_warmup` and `cos_with_warmup`:

- **`wsd`**: warmup-stable-decay. You can omit warmup or decay by setting a
  zero duration or fraction (`warmup_fraction`, `decay_fraction`, or absolute
  `decay`). Set `warmup=null` to clear Fizz's default absolute warmup.
- **`constant_with_warmup` / `constant`**: holds the learning rate flat after
  warmup (or for the entire run).
- **`air`**: affine inverse-square-root decay after warmup (`alpha_f` sets the
  final LR as a fraction of peak; `time_scale_fraction` sets the decay time
  scale).
- **`fractionation`**: repeats warmup, an optional stable phase, and linear
  decay every `interval` steps. Cycle timing ignores `trainer.max_duration`, so
  stopping mid-cycle ends above the LR floor.

## Patch pretraining

Set `recipe.patch.size` and `recipe.patch.frac` to spend a fraction of the
raw-token budget predicting whole patches before switching to standard
next-token training:

```bash
--recipe.patch.size=4 \
--recipe.patch.frac=0.80 \
--trainer.max_duration.unit=tokens \
--trainer.max_duration.value=100000000000
```

- `frac` is the fraction of raw tokens (before compression) allocated to the patch
  phase.
- Sequence lengths and batch sizes count transformer positions, so each patch
  step consumes `size` times as many raw tokens.
- PPL and downstream evaluations are skipped during the patch phase and resume
  after the first token step.
- At the phase transition, model weights and the data cursor are kept, the
  optimizer is rebuilt, and the LR schedule restarts with phase-local progress.
  The transition runs once even across resumes.
- MTP, Engram, and normalized models are not supported with patch pretraining.
- On CUDA with `model.lm_head.loss_implementation=fused_linear`, patch training
  uses a fused Triton patch cross-entropy kernel (see
  [kernel notes](kernels.md#patch-cross-entropy-patch_losspy)).

## Distillation

Fizz can distill a frozen teacher into the training model on the same corpus
batches used for ordinary pretraining. Enable it with a teacher checkpoint:

```bash
uv run lobotomy-fizz-pretrain \
  --recipe.model_shape=350m-v3 \
  --recipe.distill.teacher=/path/to/teacher-run-or-checkpoint \
  --recipe.distill.loss=full_kl \
  --trainer.save_folder=./checkpoints
```

Options under `recipe.distill`:

| Setting | Meaning |
| --- | --- |
| `teacher` | Teacher checkpoint step directory, or run folder; required to enable distillation |
| `loss` | `full_kl` over the full vocabulary or `topk_kl` over the teacher's top-k tokens |
| `direction` | `forward` gives KL(teacher || student); `reverse` gives KL(student || teacher) |
| `top_k` | Number of teacher tokens kept by `topk_kl` (both distributions are renormalized over them) |
| `temperature` | Temperature applied to both logits before the KL term |
| `kl_coef` | Weight of the per-token KL term (must be positive) |
| `ce_coef` | Weight of an optional next-token CE term on the same labels (default 0) |

The teacher's model configuration and tokenizer metadata are read from the
teacher checkpoint's `config.json`. Teacher and student must have identical
tokenizer metadata and vocabulary sizes. Teacher weights are loaded and frozen
on each rank; they are not saved in the student's checkpoints, so resuming needs
the same teacher path to remain available. The run logs `train/distillation KL`
separately from `train/CE loss`.

Distillation currently rejects patch training, MTP, looped transformers, NPU
graph replay, and Float8 training. Full-vocabulary logits are computed in
bounded chunks and checkpointed during backward.

## GEM regularization

GEM regularizes the post-normalization hidden state consumed by the LM head toward the
expected vocabulary embedding under the model's own top-k predictive distribution:

```bash
uv run lobotomy-fizz-pretrain \
  --recipe.model_shape=350m-v3 \
  --recipe.gem.top_k=64 \
  --recipe.gem.coef=0.1 \
  --trainer.save_folder=./checkpoints
```

For each unmasked position, the top `top_k` logits are renormalized into mixture weights
and combined with the input embedding rows to form the target. The mean squared distance
between the post-normalization hidden state and that target is scaled by `coef` (λ) and
added to cross entropy. The target is detached, so GEM gradients flow through the hidden
state while vocabulary embeddings continue to be trained by cross entropy. The run logs
`train/GEM loss` separately from `train/CE loss`.

GEM computes logits in bounded checkpointed chunks so it does not require materializing
full micro-batch logits. In a patch-plus-token run, GEM is inactive during the patch phase
and activates for the token phase. It cannot be combined with distillation or
multi-token prediction. `top_k` must not exceed the model vocabulary size.

## Checkpoints and resuming

Set `trainer.load_path` to choose a checkpoint and `recipe.load_mode` to control
what is restored:

| `recipe.load_mode` | Model weights | Optimizer state | Trainer state |
| --- | --- | --- | --- |
| `continue` (default) | Restored | Restored | Reset |
| `resume` | Restored | Restored | Restored |
| `weights` | Restored | Fresh | Reset |

Important details:

- Restored optimizer state keeps its checkpoint precision; loading BF16 weights
  into FP32 storage does not recover lost precision.
- The trainer checks `trainer.save_folder` before `trainer.load_path`. Use a
  fresh `save_folder` when starting from an existing checkpoint if you want to
  preserve the source checkpoints.
- Do not set `trainer.no_checkpoints=true` when resuming, as it also disables
  automatic checkpoint loading.
- To change the number of workers on a single-device or DDP run, use
  `recipe.load_mode=resume` and keep the full checkpoint directory (including
  all distributed shards and `train/rank*.pt` files). Keep the model, optimizer,
  dataset order, global batch size, and resolved patch schedule unchanged. When
  `WORLD_SIZE` changes, per-rank RNG state is not restored, so the data cursor
  is preserved but subsequent updates may not be bitwise identical.

## Downloads and work directories

`trainer.work_dir` defaults to `trainer.save_folder` (or
`/tmp/olmo-core/dataset-cache` for remote save folders).

- `recipe.download.train=true` stages the selected data mix under
  `<work_dir>/data`.
- `recipe.download.directory=/shared/fizz-data` uses a shared cache directory,
  with evaluation data in `<directory>/eval-data`.
- Downloads use file locks, atomic staging, deduplication, and Hugging Face
  bucket batching (`recipe.download.batch_size`, `recipe.download.workers`).
- Automatic downloads reject conflicting custom paths, mix roots, or tokenizers.

## Evaluation

- `recipe.eval.ppl=auto` selects tokenizer-compatible PPL evaluations. Rambley
  mixes require `recipe.data.eval_root=...` or `recipe.download.eval=true`. An
  explicit `recipe.eval.ppl=true` fails if evaluation data is missing; `false`
  disables PPL only.
- `recipe.eval.downstream=true` enables the downstream task suite independently.
- Evaluation intervals are configured on the callbacks
  (`trainer.callbacks.lm_evaluator.eval_interval`,
  `trainer.callbacks.downstream_evaluator.eval_interval`). Overriding a callback
  that is not enabled fails.
- Gold-answer BPB tasks score answers longer than the context window using
  overlapping windows so every answer token is scored once.

See [evaluation](evaluation.md) for the available tasks and metrics.

## Export

To convert a saved checkpoint into a Hugging Face model directory, use
`lobotomy-export-hf`. See [Hugging Face checkpoints](hf.md).
