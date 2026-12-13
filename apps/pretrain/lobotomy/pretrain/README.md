# Fizz pretraining

From the repository root:

```bash
python -m lobotomy.pretrain.pretrain --help
python -m lobotomy.pretrain.pretrain --trainer.save_folder=./checkpoints --dry-run
```

With the package installed, `python -m lobotomy.pretrain.pretrain` also works.
The retained tools are this pretrainer and `lobotomy.tokenize.tokenize_hf_stream`.

## Configuration

All settings use `--section.field=value`; only `--help` and `--dry-run` are procedural flags.
Use explicit booleans (`true`, `false`) and quote list arguments to protect them from the shell
(e.g. `'--model.engram.layers=[0,6]'`). Unknown fields, duplicate assignments, overlapping
parent/child assignments, and removed flags fail. Argument order does not select precedence.

Typed `recipe.*` fields select presets and coordinated behavior. Native `model.*`, `dataset.*`,
`data_loader.*`, `train_module.*`, and `trainer.*` fields tune the constructed experiment.
Recipe defaults and optimizer/scheduler type selection happen first; native overrides follow.
Dependent values are then derived and validated. Explicit conflicting values fail.
`--dry-run` prints the recipe, resolved experiment, and parameter counts without downloads,
model allocation, or distributed initialization. Training checkpoints save the recipe and
resolved configuration.

For virtual head attention, parameter reports also estimate the total and non-embedding
counts after folding its query and output mixing into standard GQA projections. The estimate
includes MTP layers if configured; export may omit those layers or require a different
representation for options such as query clipping or attention gating.

Add `--model.block.sequence_mixer.dynamic_conv='{width: 4, rank: 16}'` to enable
low-rank dynamic short convolutions on Q, K, and V. With virtual attention, Q is
convolved before virtual expansion. CUDA uses the vendored Triton kernel for ordinary
sequences; packed documents use a boundary-aware PyTorch implementation. The query
convolution sits between the physical query projection and virtual premix, so the
reported folded VHA parameter count is a hypothetical estimate for this combination.

| Choice | Configuration |
| --- | --- |
| Model shape | `recipe.model_shape=50m-v3` (also `10m-v3`, `350m-v3`, `150m-v3.1`, `sub-3m-v4`) |
| Sliding windows | `recipe.attention=default_swa` or `default_noswa` |
| Learned attention sinks | `model.block.sequence_mixer.use_attention_sink=true` |
| Attention residuals | `model.attention_residual.block_size=4` (1 for Full AttnRes) |
| Multi-token prediction | `model.mtp.num_layers=1`, `model.mtp.loss_weight=0.3` |
| Block normalization | `model.block.name=reordered_norm` or `default` |
| SwiGLU clamping | `model.block.feed_forward.swiglu_limit=10` (`null` disables) |
| Ungated MLP | `model.block.feed_forward.name=ungated` with `model.block.feed_forward.activation=relu2` |
| STEM feed-forward | `model.block.feed_forward.name=stem` (see [STEM feed-forward](#stem-feed-forward)) |
| Dropout | `recipe.regularization.dropout=none`, `pre_norm` (masks branch outputs), `pre_linear` (masks normalized branch inputs), or `vpad` (pre-linear, variance preserving); `recipe.regularization.p` sets the rate |
| Position encoding | `recipe.positional_encoding=hope` or `rope` |
| Data mix/root | `recipe.data.mix=rambley_16k_pretrain_v2`, `recipe.data.root=...` |
| Training data mode | `recipe.data.mode=chunk` (default), `truncate`, or `pack` |
| Optimizer | `train_module.optim.type=muon` |
| Scheduler | `train_module.scheduler.type=linear_with_warmup`, `cos_with_warmup`, `air`, `wsd`, `constant_with_warmup`, `constant`, or `fractionation` |
| Learning rate / decay | `train_module.optim.lr`, `.weight_decay`, `.weight_decay_mode` |
| Adam betas | `'--train_module.optim.betas=[0.9,0.999]'` |
| Scheduled warmup | `train_module.scheduler.warmup=2500` |
| Schedule-free warmup | `train_module.optim.warmup_steps=2500` |
| Global / microbatch tokens | `data_loader.global_batch_size`, `train_module.rank_microbatch_size` |
| Sequence length | `dataset.sequence_length` (updates train module, HoPE, and PPL defaults) |
| Original context length | `recipe.context.original_sequence_length=2048` (preserves the checkpoint's HoPE cutoff) |
| Context scaling | `recipe.context.scaling=yarn` (derives the expansion factor from the original and target lengths) |
| Duration cap | `trainer.max_duration.value=1000`, `trainer.max_duration.unit=steps` |
| Compilation | `train_module.compile_model=false`, `train_module.compile_mode=default` |
| Activation budget | `train_module.ac_config.activation_memory_budget=0.75` |
| Float8 | `train_module.float8_config.enabled=true` (requires the torchao extra) |
| MXFP8 | `train_module.float8_config.ao_mxfp8='{...}'` (see [MXFP8 training](#mxfp8-training)) |
| Z loss | `train_module.z_loss_multiplier=0.0` |
| W&B | `trainer.callbacks.wandb.name`, `.project`, `.enabled` |

### Continued pretraining for longer context

For a checkpoint trained with HoPE at 2,048 tokens, extend to 8,192 tokens by adding these
options to the command that reconstructs its architecture and tokenizer:

```bash
--trainer.load_path=hf://buckets/allura-forge/rambley-v2-50m-ckpts/350m/step8270 \
--trainer.save_folder=./checkpoints/rambley-350m-8k \
--recipe.load_mode=continue \
--recipe.context.original_sequence_length=2048 \
--recipe.context.scaling=yarn \
--dataset.sequence_length=8192 \
--train_module.rank_microbatch_size=8192
```

Use `dataset.sequence_length=16384` and `train_module.rank_microbatch_size=16384` for 16K.
The factors are derived as 4 and 8 respectively. These are fixed factors during both training
and inference, including shorter inputs. Use a new save folder and set the new stage's duration,
learning rate, and warmup explicitly. `continue` restores the optimizer but resets trainer progress;
use the original optimizer type, or choose `weights` for a fresh optimizer.

HoPE selects position-dependent frequency bands on the **unscaled** grid, using the original
training length. YaRN interpolates those retained bands while the other bands stay position
independent. Its magnitude factor scales the entire Q/K vectors, including position-independent
coordinates, to implement attention-logit scaling. Frequencies are not reclassified after
interpolation. The original cutoff also applies to sliding-window layers and MTP blocks.

By default, `recipe.context.full_attn_layers_only=true` applies YaRN only to full-attention
layers, as in the official OLMo context-extension recipes. Set it to `false` to scale sliding
layers too. An inherited MTP block uses the final backbone layer's settings; a custom MTP block
uses its own sliding-window settings at the final layer index. The standard YaRN transition
parameters are `recipe.context.beta_fast=32` and `recipe.context.beta_slow=1`.

The [HoPE paper](https://arxiv.org/abs/2410.21216) reports HoPE + YaRN results, but neither the
paper nor the authors' released HoPE code specifies the combined YaRN hyperparameters or provides
that branch. This implementation composes the paper's original-length HoPE mask with standard
[YaRN](https://arxiv.org/abs/2309.00071) using the existing native coordinate layout, preserving
checkpoint compatibility. It is not a reproduction of unspecified experimental settings.

Setting only `recipe.context.original_sequence_length` preserves HoPE without enabling scaling.
An explicit native `rope.hope.training_sequence_length` may also be shorter than the training
sequence length. With neither option, HoPE still defaults to `dataset.sequence_length` for new
pretraining runs. Changing the target length alone therefore changes the cutoff.

Use documents with substantial content beyond the original window and evaluate retrieval/copying
at different depths alongside short-context regressions and long-document perplexity. Packing
many short, independently masked documents does not teach long-range attention. Fizz supports single-device, DDP, and FSDP execution.

HF exports retain the original cutoff, per-layer PI/YaRN parameters, and magnitude scaling,
including MTP configurations. Keep the same settings for inference as for continued pretraining.

### Training document handling

`recipe.data.mode=chunk` preserves the default behavior: read each token file as a stream of
consecutive, non-overlapping `dataset.sequence_length`-token sequences. Documents can span sequences,
and sequences can contain multiple documents. An incomplete tail at the end of each file is dropped.

Use `recipe.data.mode=truncate` to keep only the first `dataset.sequence_length` tokens of each
document. Each document occupies one sequence; shorter documents are padded, with padding excluded
from the loss. For example, to truncate documents to 512 tokens:

```bash
python -m lobotomy.pretrain.pretrain \
  --trainer.save_folder=./checkpoints \
  --recipe.data.mode=truncate \
  --dataset.sequence_length=512
```

Use `recipe.data.mode=pack` to pack shorter documents together into sequences and pad any unused
space. Long documents are truncated by default. Select `dataset.long_doc_strategy=fragment` to split
long documents into pieces and retain their remaining tokens instead:

```bash
python -m lobotomy.pretrain.pretrain \
  --trainer.save_folder=./checkpoints \
  --recipe.data.mode=pack \
  --dataset.sequence_length=512 \
  --dataset.long_doc_strategy=fragment
```

Packed mode enables `dataset.generate_doc_lengths=true` by default, so each document has independent
causal attention and position indices. FlexAttention (`flex` and `flex_flash`), FlashAttention 4,
and the Ascend backends (`npu_fusion`, `flash_npu`, `flash_npu_3`) support these boundaries.
For example:

```bash
--recipe.data.mode=pack \
--dataset.sequence_length=512 \
--model.block.sequence_mixer.backend=flex
```

Ascend's device default is `npu_fusion`. Packed training supports compilation but not
[Ascend graph replay](#ascend-graph-replay).

To use [FlashAttention for Ascend](https://github.com/MinghuasLab/flash-attention-npu)
on a 910B/C, install a build matching your versions of CANN, PyTorch and torch-npu. For source
builds, set `FLASH_ATTN_BUILD_NPU=910` and choose the API version when following the upstream
installation instructions:

| Training option | Build setting | Attention dropout |
| --- | --- | --- |
| `--model.block.sequence_mixer.backend=flash_npu` | `FLASH_ATTN_BUILD_VERSION=v2` | Supported |
| `--model.block.sequence_mixer.backend=flash_npu_3` | `FLASH_ATTN_BUILD_VERSION=v3` | Must be zero |

Both backends support FP16 and BF16, sliding windows and packed documents. Neither supports KV
caching or learned attention sinks in this integration. Check `Using attention backend` in the log:
if the requested extension cannot load, backend selection warns and falls back to the device default.

`recipe.data.paths` reads explicit shards instead of a named mix, which is how a run reaches a local
or already-tokenized corpus. Each entry is a path or a glob; globs expand when the dataset is built.
A shard is a headerless array of token IDs, not an `.npy`-formatted file, even though its name ends in
`.npy`: the loader memory-maps it from byte zero and divides the file size by the item size to find
its length. `numpy.save` prepends a header, which the loader then reads as tokens, so write shards
with `tobytes()` or through `lobotomy.data.utils.write_array_to_disk`. Without an explicit
`dataset.dtype`, the dtype is the smallest unsigned integer that holds the tokenizer's vocabulary,
which is `uint16` for the 16k Rambley tokenizers.

```bash
--recipe.data.paths='["/shards/*.npy"]' \
--recipe.data.mode=pack
```

Packed targets exclude predictions from the last token of one document to the first token of the
next, while preserving predictions of EOS. Padding is excluded from the loss. These target masks
also apply when document attention boundaries are explicitly disabled with
`dataset.generate_doc_lengths=false`. With boundaries enabled, multi-token prediction also excludes
targets that would cross a document boundary.

Packed mode supports `dataset.source_group_size` (default `1`) to pack documents from multiple
consecutive token files together.
`dataset.long_doc_strategy` accepts `truncate` or `fragment` only in packed mode. Padded truncation
supports `dataset.max_instances` to cap the number of documents. Chunking supports
`dataset.max_target_sequence_length`; Fizz derives it from the training sequence length.

Both document-aware modes use the tokenizer's EOS separators to identify documents and cache
preprocessing indices under the work directory; they do not require retokenizing the data. Truncation
keeps the original prefix without appending a new EOS token if the original EOS was beyond the limit.
Document lengths come from the packing indices, including fragments and a separate padding segment,
so masking does not depend on every packed piece ending with EOS. PPL evaluation continues to use its
padded document dataset regardless of training mode.
Add `--dry-run` to either command to inspect the resolved configuration without preprocessing data.

The `350m-v3` preset follows `50m-v3`: width 1,024, 28 layers, 16 virtual query heads and
2 KV heads at head_dim 128, and a SwiGLU hidden size of 2,560 (2.5x the width). The virtual
query width is 2,048 and the KV width is 256. With the tied Rambley 16k embedding it has
**369,221,632 parameters** (352,444,416 excluding the embedding). It is sized for the trained
configuration, which adds VHA and 4-stream identity hyper-connections:

```bash
python -m lobotomy.pretrain.pretrain \
  --recipe.model_shape=350m-v3 \
  --recipe.data.mix=rambley_16k_pretrain_v2 \
  --model.block.sequence_mixer.name=virtual \
  --model.block.sequence_mixer.virtual_expansion=2 \
  --model.hyper_connection.preset=identity_hc \
  --trainer.save_folder=./checkpoints/350m-v3 \
  --recipe.eval.ppl=false \
  --dry-run
```

That configuration has **342,618,160 parameters** (325,840,944 excluding the embedding), with
8 physical query heads over 1,024 query columns. The trained count is the one to budget
against when exporting these weights. The dry run's VHA-folded estimate (371,057,200 here)
is a hypothetical GQA equivalent, not the trained model.

The `10m-v3` preset is the same architecture at its smallest scale: width 192, 16 layers,
12 virtual query heads and 2 KV heads at head_dim 32, and a SwiGLU hidden size of 480 (2.5x
the width). The virtual query width is 384, twice the residual stream, and the query
projection matches the width, the proportions `350m-v3` uses. Without VHA or
hyper-connections it has 10,335,424 parameters (7,189,696 excluding the embedding). The
trained configuration with VHA expansion 2 and 4-stream identity hyper-connections has
**9,976,448 parameters** (6,830,720 excluding the embedding), under the 10M budget:

```bash
python -m lobotomy.pretrain.pretrain \
  --recipe.model_shape=10m-v3 \
  --recipe.data.mix=rambley_16k_pretrain_v2 \
  --model.block.sequence_mixer.name=virtual \
  --model.block.sequence_mixer.virtual_expansion=2 \
  --model.hyper_connection.preset=identity_hc \
  --trainer.save_folder=./checkpoints/10m-v3 \
  --recipe.eval.ppl=false \
  --dry-run
```

That configuration has 6 physical query heads over 192 query columns. Its VHA-folded
estimate is 10,532,352, above the 10M budget, so export the unfolded form or recount before
submitting folded weights. Folding gives every virtual head its own query columns instead
of mixing from the physical heads, which costs more here than the mixing it replaces.

Other tokenizers or architecture overrides can change the parameter count.

SwiGLU clamping caps the gate before SiLU and clamps the linear branch symmetrically:
`silu(min(gate, limit)) * clamp(linear, -limit, limit)`. The limit must be finite and
positive, and requires `model.block.feed_forward.activation=silu`. Clamping is disabled
by default. It adds no parameters, so existing model checkpoints remain loadable.

An ungated MLP drops the gate branch and applies the activation to the input projection
only: `w2(activation(w1(x)))`. With `activation=relu2` this is the ReLU² MLP. Ungated
variants have two projections instead of three. `llama_like` derives the default
`hidden_size` from the three-projection convention, so an ungated model at that width has
two thirds of the feed-forward parameters of the SwiGLU model. For a parameter-matched
comparison, set `model.block.feed_forward.hidden_size` to 1.5x the width you would use for
SwiGLU. `swiglu_limit` applies only to gated variants and is rejected otherwise.
Hugging Face export represents ungated blocks with `gate_proj` as the only input projection
and no `up_proj`, and records `gated` and `activation` for every block in the config.

### STEM feed-forward

A STEM block replaces the `w3` up-projection with a per-layer token table:
`w2(silu(w1(x)) * U[t])`. The table has one row per vocabulary token, using the model's
`vocab_size`, and the forward pass receives the token IDs alongside the hidden states.
Select it with `model.block.feed_forward.name=stem`. `dedup=true` (the default) looks up
each distinct token in the batch once and expands the result.

`model.block.feed_forward.offload=true` keeps the table in CPU memory and copies only the
distinct rows a batch needs, on a separate CUDA stream that overlaps the `w1` projection.
This path is inference-only: it raises when gradients are enabled, and it is rejected by
`apply_ddp` and `apply_fsdp`. The GPU-resident table is trainable. Hugging Face export
does not support STEM, because the checkpoint has no `w3` projection and adds a table.

Supported Fizz optimizers are `skip_step_adamw`, `muon`, `mousse`, `mechanic_adamw`,
`mechanic_muon`, `schedule_free_adamw`, and `schedule_free_plus_adamw`. Schedule-free optimizers
manage their own schedule: external schedulers are rejected. Their averaging warmup defaults
to twice `train_module.optim.warmup_steps`; set `.c_warmup_steps` explicitly to change it.
For Muon/Mousse, Adam fallback decay is independently configurable through
`train_module.optim.adam_weight_decay_mode`. Set it to `none` to disable both decay and
Hyperball projection for Adam groups. `train_module.optim.aux_lr` sets a separate learning
rate for embeddings, output heads, and vectors; `null` inherits the matrix base LR.
Schedulers apply to each group's initial LR independently. Hyperball requires full local matrices.

Mechanic variants learn one global scale for the cumulative base updates. Both default to
`train_module.optim.lr=1.0`, and support external schedulers for the base learning rates.
Tuner options are `.s_init`, `.s_decay`, `.mechanic_betas`, `.mechanic_eps`, and `.store_delta`;
they are independent of the base optimizer's moments and weight decay. Setting
`.store_delta=false` saves one parameter-sized buffer at the cost of precision.
`mechanic_muon` inherits Muon's matrix/AdamW routing and auxiliary-group options, including
`.aux_lr` and `.adam_weight_decay_mode`. Both variants preserve tuner and base optimizer
state in distributed checkpoints and support Hyperball projection for full local matrices.

### Multi-token prediction

Enable DeepSeek-V3/MiMo-style MTP through native model overrides:

```bash
python -m lobotomy.pretrain.pretrain \
  --trainer.save_folder=./checkpoints \
  --model.mtp.num_layers=1 \
  --model.mtp.loss_weight=0.3 \
  --dry-run
```

Remove `--dry-run` to train. One auxiliary depth matches their pretraining setup; larger
values enable sequential prediction depths. `--model.mtp=null` disables MTP. The training
objective includes the weighted MTP loss while next-token CE and perplexity retain their
usual meanings. Training logs include `MTP loss` and each depth's CE loss. Parameters and
optimizer state are saved through the standard checkpoint lifecycle.

MTP works with Fizz's single-device/DDP/FSDP recipes and all three precision modes. By default,
MTP blocks inherit the final backbone block's attention backend, precision, normalization,
and HoPE/RoPE settings. For a custom block, use paths such as
`--model.mtp.block.feed_forward.hidden_size=1024`; its starting config inherits the fully
resolved backbone settings before applying these overrides. HoPE sequence length and
backend validation also apply to explicit MTP blocks. Schedule-free optimizers exclude
the new input norms from weight decay, unless you supply your own group overrides.

Model presets can contain `"mtp": MTPConfig(num_layers=1, loss_weight=0.3)`. MTP is a training objective
here; the script does not implement speculative decoding. Enabling it adds checkpoint
parameters, so resuming requires a checkpoint with the same MTP architecture.

### Looped transformers

Train a looped transformer instead of the standard dense model by enabling the loop recipe:

```bash
python -m lobotomy.pretrain.pretrain \
  --trainer.save_folder=./checkpoints \
  --recipe.loop.loop_counts=[2,4] \
  --recipe.loop.num_prelude_blocks=1 \
  --recipe.loop.num_loop_blocks=4 \
  --recipe.loop.num_coda_blocks=1 \
  --recipe.loop.residual_gate=infiloop \
  --dry-run
```

The prelude blocks run once, the loop body runs with shared weights for a number of
iterations sampled from `loop_counts` per micro-batch, and the coda blocks run once.
The model shape supplies the loop body size unless `recipe.loop.num_loop_blocks` is
set, and `model.n_layers` is derived as the sum of the segment sizes, so set the segment
sizes in the recipe rather than overriding `model.n_layers`. Evaluations run once per
count in `recipe.loop.eval_loop_counts` (defaulting to `loop_counts`) with per-count
metrics. Engram, attention residuals, and YaRN context scaling are not supported.

`recipe.loop.residual_gate` selects what each loop iteration writes into the residual
stream: `none` (default) adds the loop body's update unchanged, `infiloop` aggregates
loop residuals with the learned content-weighted decay from
https://arxiv.org/abs/2610.11570, and `sigmoid` scales the update with a learned
elementwise gate shared across iterations. `dynamic_sigmoid` uses a low-rank MLP to
compute a separate acceptance fraction for each token and channel from the RMS-normalized
previous state and loop proposal. It defaults to rank 16 and initial acceptance 0.5;
the random down-projection and zero up-projection let it begin as a constant gate and
learn state-dependent updates. Gate computation stays FP32 under autocast, and its
parameters use the auxiliary AdamW path with matrix-aware optimizers. Gate
hyperparameters are native overrides,
e.g. `--model.loop.residual_gate.beta_init=0.7` or
`--model.loop.residual_gate.init_value=0.99`, and
`--model.loop.residual_gate.type=...` can switch the gate without changing the recipe.
Schedule-free optimizers exclude the gate parameters from weight decay, matching the
attention residual treatment.

For the dynamic gate, use:

```bash
--recipe.loop.residual_gate=dynamic_sigmoid \
--model.loop.residual_gate.rank=16 \
--model.loop.residual_gate.init_value=0.5
```

Changing gate types requires a fresh run or explicit checkpoint conversion because
their parameters differ.

### Warmup, stable, and decay schedules

WSD supports omitting either phase with a zero duration or fraction, including at step zero and
the final training update. For warmup over 90% of a run followed by a stable LR:

```bash
--train_module.scheduler.type=wsd \
--train_module.scheduler.warmup=null \
--train_module.scheduler.warmup_fraction=0.9 \
--train_module.scheduler.decay_fraction=0.0
```

Set `warmup_fraction=0.0` for no warmup. With both fractions zero, the LR stays constant throughout
the run. Positive fractions that round to zero scheduler steps/tokens also skip their phase.
`warmup=null` clears Fizz's absolute warmup default; absolute and fractional warmup are mutually
exclusive. To specify an absolute decay duration, set `decay_fraction=null` and `decay=...`.

`constant_with_warmup` provides warmup followed by a stable LR, and `constant` provides a stable LR
throughout. Use these schedules with Muon or another optimizer that supports external scheduling.

### AIR LR schedule

Select `--recipe.data.mix=dclm_edu_1b --train_module.optim.type=muon --train_module.scheduler.type=air` to use
affine inverse-square-root decay after warmup. `train_module.scheduler.alpha_f` sets
the final LR as a fraction of each parameter group's peak LR (default `0.1`).
`train_module.scheduler.time_scale_fraction` sets the decay time scale as a fraction
of the post-warmup duration (default `0.125`, as in the paper). Warmup defaults to
Fizz's usual step count and can be overridden with `train_module.scheduler.warmup`.
AIR schedules nominal LR; the effective LR also depends on parameter norms.

### Fractionation LR schedule

Repeat warmup, an optional stable phase, and linear decay throughout training:

```bash
python -m lobotomy.pretrain.pretrain \
  --trainer.save_folder=./checkpoints \
  --train_module.optim.type=muon \
  --train_module.scheduler.type=fractionation \
  --train_module.scheduler.interval=1000 \
  --train_module.scheduler.warmup=100 \
  --train_module.scheduler.stable=200 \
  --train_module.scheduler.alpha_f=0.1 \
  --recipe.eval.ppl=false \
  --dry-run
```

Each cycle warms up for 100 steps, holds the peak LR for 200, then decays for 700 to
10% of each parameter group's initial LR. Warmup repeats in every cycle. `stable=0`
(the default) removes the plateau; also setting `warmup=0` gives a sawtooth with an
abrupt rise after each interval. Durations use steps unless `.units=tokens` is selected.
Exact interval endpoints return the LR floor. Cycle timing ignores the training duration;
a run that stops partway through a cycle may finish above the floor.

Choose an optimizer that supports external schedulers: `muon`, `mousse`, `mechanic_adamw`,
`mechanic_muon`, or `skip_step_adamw`. The default `schedule_free_plus_adamw` and
`schedule_free_adamw` manage their own schedule and reject fractionation.

### KL-SOAP execution

An updated prejac checkout enables persistent matrix batching, foreach updates,
fused covariance EMAs, projected-momentum caching, and concurrent CUDA QR solvers:

```bash
pip install --no-deps -e ../prejac
```

The execution defaults use eight matrices per CUDA batch, four solver workers,
and momentum caching. Native overrides expose those settings:

```bash
--train_module.optim.batch_size=8 \
--train_module.optim.factor_workers=4 \
--train_module.optim.cache_momentum=true
```

Use smaller batches/worker counts to reduce working memory. `batch_size=1` with
`cache_momentum=false` provides a serial comparison. Covariances and eigenvalues
still update every accepted step, and `precondition_frequency` only controls QR
refreshes. The momentum cache is derived runtime state and is rebuilt after a
checkpoint load. Existing configs remain compatible with the pinned older prejac
release; explicit new execution options require the updated implementation.

`../prejac/examples/benchmark_kl_soap.py --shape 350m --tf32 --steps 20` measures
ordinary and refresh optimizer steps separately, excluding model execution and
auxiliary AdamW. GPU speedups require measurement on the intended training machine.

### Learned attention sinks

Enable a learned softmax sink bias for each query head with the native attention override:

```bash
python -m lobotomy.pretrain.pretrain \
  --trainer.save_folder=./checkpoints \
  --model.block.sequence_mixer.use_attention_sink=true \
  --dry-run
```

Fizz's default `flash_4` backend requires `flash-attn-4>=4.0.0b26` for sink gradients,
and support depends on the GPU kernel. In `4.0.0b34`, SM120 GPUs (including RTX PRO 6000
Blackwell and RTX 5090) do not support native FlashAttention sinks. Use compiled
PyTorch FlexAttention on these GPUs:

```bash
--model.block.sequence_mixer.backend=flex \
--model.block.sequence_mixer.use_attention_sink=true
```

FlexAttention requires PyTorch >= 2.7 and compiles its attention kernels even with
`train_module.compile_model=false`. It uses shared sparse block masks for causal/full
and sliding attention, supports GQA, and keeps sink normalization and Q/K/V/sink gradients
in the compiled graph. It does not materialize the dense attention score matrix.
The first step includes compilation; compare speed after warmup. This backend currently
requires zero attention dropout, and does not support intra-document masking or KV caching. MTP inherits the backbone backend; for an explicitly configured
MTP block, also set `--model.mtp.block.sequence_mixer.backend=flex`.

For GPUs supported by PyTorch's
[FA4-backed FlexAttention integration](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/),
select `--model.block.sequence_mixer.backend=flex_flash`. This explicitly requests
`kernel_options={"BACKEND": "FLASH"}` and requires a PyTorch build with that integration,
compatible `flash-attn-4`/CuTe DSL packages, and FP16/BF16 computation. It shares the
FlexAttention sink implementation, including differentiable LSE. Sparse mask tiles are
128×128 on Hopper and 256×128 on SM100/SM110. With FA4 `4.0.0b34`, SM120 does not support
the custom-mask/block-sparse backward required by this path; use `flex` on RTX PRO 6000
Blackwell. Unsupported GPUs fail with a clear error instead of silently changing kernels.

The `torch` backend also supports sinks; set `--model.block.sequence_mixer.backend=torch`
and use `--recipe.precision=fp32` for FP32 computation. All three Fizz precision recipes
support sinks. The biases start at zero, contribute only to the softmax denominator,
and train through the optimizer's vector parameter group. Full and sliding window
attention both support them. Set the option to `false` to disable it.

Enabling sinks adds parameters, so existing checkpoints without sinks require conversion
before loading. For model presets with multiple block configs or block overrides, enable
the option on each desired `sequence_mixer`.

### Attention residuals

Enable Block AttnRes with reordered-norm blocks (also supported with `default` pre-norm):

```bash
python -m lobotomy.pretrain.pretrain \
  --trainer.save_folder=./checkpoints \
  --model.block.name=reordered_norm \
  --model.attention_residual.block_size=4 \
  --model.attention_residual.eps=1e-6 \
  --dry-run
```

`block_size` counts attention/MLP sublayers: `1` enables Full AttnRes and `4`
groups two transformer blocks. Setting either nested field enables AttnRes;
`--model.attention_residual=null` disables it. Reordered norm applies each branch's
norm to its output before saving/accumulating it as an AttnRes source. This adds
learned parameters, so existing standard-residual checkpoints need conversion.
Engram and other block variants are not supported.

HF export uses the `rambley_v2` architecture for default pre-norm blocks, with or without
Full or Block AttnRes, headwise or elementwise gates, and learned attention sinks.
RoPE/HoPE, Q/K normalization, sliding windows, SwiGLU clamping, and residual scales
are recorded per layer, so variants share one modeling file. Norm order stays fixed
to default pre-norm. Export
a saved step (replace `step2500` with the step to export):

```bash
.venv/bin/lobotomy-export-hf \
  hf://buckets/allura-forge/rambley-v2-50m-ckpts/10m-v4.1/step2500 \
  --output-dir=./exports/rambley-v4.1 --max-sequence-length=2048
```

The export includes standalone `rambley_v2.py` modeling code and preserves the
learned depth queries, key scales, gates, sink biases, and tied embeddings. MTP
checkpoints also retain all auxiliary weights and custom MTP block settings;
ordinary inference and generation do not execute those modules or add MTP loss.
Validation compares
the exported model against the original weights using SDPA. The training-only
`residual_dtype` override is disabled during conversion; `--dtype=bfloat16` selects
BF16 weights and inference activations instead of the checkpoint's weight dtype.
Load and generate with Transformers (OLMo Core and FlashAttention are not needed):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./exports/rambley-v4.1"
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(path)
inputs = tokenizer("Hello!", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

Score computation factors the RMS scalar out of the query dot product to avoid full-size
normalized-key intermediates, and `compile_model=true` also compiles the final AttnRes aggregation.
Checkpoint parameter names and the attention equation are unchanged; floating-point reduction
order can produce small numerical differences.

For a reproducible single-GPU forward/backward benchmark with synthetic data:

```bash
python -m lobotomy.experiments.scripts.benchmark_attention_residual --block-size 4
python -m lobotomy.experiments.scripts.benchmark_attention_residual --block-size 1
python -m lobotomy.experiments.scripts.benchmark_attention_residual --block-size 0
```

To use the optional fused FLA backend, install the `fla` extra and set
`--model.attention_residual.backend=fla` in training. The dependency is pinned to
upstream commit `6c8909f99aa8251d2a567c813dde34961222a2da` (post-0.5.2).
The default remains `torch`, and non-CUDA/float64 execution falls back to PyTorch.
This initial implementation retains the tensorized residual history and does not
fuse branch norms; Hugging Face exports retain their PyTorch implementation.
The fused path supports first-order gradients. CUDA parity, dynamic-depth compilation,
and activation checkpointing are validated on an RTX PRO 4500 Blackwell with
PyTorch 2.14.1/CUDA 13.0. Distributed execution remains unvalidated.

Compare the backends with identical benchmark arguments:

```bash
python -m lobotomy.experiments.scripts.benchmark_attention_residual --backend torch --block-size 4
python -m lobotomy.experiments.scripts.benchmark_attention_residual --backend fla --block-size 4
```

`--model.attention_residual.fla_checkpoint_level=1` (default) recomputes the mixed
residual during backward; `0` saves it in float32 instead. The benchmark exposes the same
setting as `--fla-checkpoint-level` independently of full block `--checkpoint`.

Run identical arguments against each checkout to measure an implementation change. For example,
from the modified checkout, prefix the command with `PYTHONPATH=/path/to/original/OLMo-core/src`
to measure the original package using the same benchmark and environment. `--kind mixer --depth 8`
isolates the residual mixer; `--checkpoint` enables full block checkpointing. Use `--help` for
model dimensions, batch/sequence sizes, residual dtype, and compilation settings.

Results include every timing repetition and peak allocated CUDA memory after warmup. Defaults
use the 10m dimensions with PyTorch SDPA, BF16 autocast, and BF16 residuals. Timings include the
LM loss and backward pass, but exclude the optimizer, data loading, and distributed communication.
Repeat comparisons in alternating order on a contended GPU and validate gains in the actual
training job, especially when its attention backend or batch shape differs.

Pass `--profile=attention-residuals-trace.json` to capture an additional step after timing.
The JSON output also records parameter count and hashes of the measured implementation files.

### Larger-shape measurements (2026-10-07)

On an RTX 4060 Ti with light contention, PyTorch 2.10/CUDA 12.8, sequence length 2,048,
FP32 weights, BF16 autocast/residuals, and compilation enabled, median forward/backward times
were as follows. Each median uses five groups of five steps after five warmup steps.

| Width × layers | Microbatch tokens | Residual block size | Original `af12b6c` | Primary patch |
| --- | ---: | ---: | ---: | ---: |
| 192 × 8 | 32,768 | 1 | 321.8 ms | 229.3 ms |
| 384 × 13 | 8,192 | 1 | 288.4 ms | 212.9 ms |
| 384 × 13 | 8,192 | 4 | 166.2 ms | 144.9 ms |
| 512 × 16 | 8,192 | 4 | 310.6 ms | 277.2 ms |
| 1,024 × 16 | 4,096 | 4 | 414.1 ms | 381.1 ms |

For example, reproduce the 384 × 13 Full AttnRes workload with:

```bash
python -m lobotomy.experiments.scripts.benchmark_attention_residual \
  --width 384 --layers 13 --heads 12 --kv-heads 3 \
  --batch-size 4 --sequence-length 2048 --block-size 1 \
  --warmup 5 --steps 5 --repeats 5
```

All timings, memory measurements, arguments, and exploratory results are in
[`benchmarks/attention_residuals_2026-10-07.json`](../../../../benchmarks/attention_residuals_2026-10-07.json).
These synthetic measurements exclude optimizer and distributed overhead; they do not establish
throughput on a Blackwell training job.

The separate [`optimize-attention-residuals-large`](https://code.allura.moe/stefan/OLMo-core/src/branch/optimize-attention-residuals-large)
branch keeps the active residual block separate and caches high-precision normalization statistics.
It reduces memory and improves several larger workloads, but was slower on the deep, small-batch
control. The `optimize-attention-residuals` branch retains the simpler history representation.
Benchmark both on the intended training configuration before choosing the additional optimization.

## Before and after

The old mixed command (migration reference only; its flags are no longer accepted):

```bash
python -m lobotomy.pretrain.pretrain \
  --name=rambley-v2.2-10m \
  --model-shape=10m \
  --data-mix=rambley_16k_pretrain_v2 \
  --optim=muon \
  --lr=0.02 \
  --save-folder=hf://buckets/allura-forge/rambley-v2-50m-ckpts/10m-2.2-run3 \
  --work-dir=./work/rambley-v2-50m \
  --predownload-data \
  --downstream-eval \
  --disable-eval \
  --eval-interval=2500 \
  --trainer.callbacks.wandb.project=rambley-v2.1 \
  --global-batch-tokens=524288 \
  --microbatch-tokens=524288 \
  --warmup-steps=2500 \
  --weight-decay=0.0 \
  --weight-decay-mode=hyperball \
  --scheduler=linear \
  --train_module.scheduler.alpha_f=0.0 \
  --model.lm_head.loss_implementation=fused_linear \
  --compile-mode=max-autotune-no-cudagraphs \
  --data_loader.prefetch_factor=2 \
  --model.block.sequence_mixer.backend=flash_4 \
  --residual-dtype=bfloat16 \
  --train_module.optim.adam_weight_decay_mode=none
```

The equivalent dotted command:

```bash
python -m lobotomy.pretrain.pretrain \
  --recipe.model_shape=10m-v3 \
  --recipe.data.mix=rambley_16k_pretrain_v2 \
  --recipe.download.train=true \
  --recipe.eval.ppl=false \
  --recipe.eval.downstream=true \
  --trainer.save_folder=hf://buckets/allura-forge/rambley-v2-50m-ckpts/10m-2.2-run3 \
  --trainer.work_dir=./work/rambley-v2-50m \
  --trainer.callbacks.wandb.name=rambley-v2.2-10m \
  --trainer.callbacks.wandb.project=rambley-v2.1 \
  --trainer.callbacks.downstream_evaluator.eval_interval=2500 \
  --data_loader.global_batch_size=524288 \
  --data_loader.prefetch_factor=2 \
  --train_module.rank_microbatch_size=524288 \
  --train_module.optim.type=muon \
  --train_module.optim.lr=0.02 \
  --train_module.optim.weight_decay=0.0 \
  --train_module.optim.weight_decay_mode=hyperball \
  --train_module.optim.adam_weight_decay_mode=none \
  --train_module.scheduler.type=linear_with_warmup \
  --train_module.scheduler.warmup=2500 \
  --train_module.scheduler.alpha_f=0.0 \
  --train_module.compile_mode=max-autotune-no-cudagraphs \
  --model.lm_head.loss_implementation=fused_linear \
  --model.block.sequence_mixer.backend=flash_4 \
  --model.residual_dtype=bfloat16
```

This disables PPL evaluation and enables downstream evaluation every 2,500 steps.
Add `--dry-run` to inspect the configuration first.

## Precision and execution

Defaults are `recipe.precision=bf16-mixed` and `recipe.parallelism=auto`.

| Precision | Stored weights | Forward computation |
| --- | --- | --- |
| `bf16-mixed` | FP32 | BF16 autocast |
| `fp32` | FP32 | FP32; set `model.block.sequence_mixer.backend=torch` |
| `bf16-native` | BF16 | BF16 without autocast |

`auto` uses single mode at `WORLD_SIZE=1` and DDP otherwise. Explicit `single` rejects multiple
processes; explicit `ddp` supports singleton DDP. Select `recipe.parallelism=fsdp` to shard model
parameters, gradients, and optimizer state with FSDP2 across the data-parallel ranks. Explicit
FSDP also supports a singleton process group for development. Distributed bookkeeping still
initializes a process group. Native precision and parallelism overrides must agree with the recipe.
`model.residual_dtype=bfloat16` changes residual activations independently of stored weights.
Compilation defaults to enabled; activation-memory-budget checkpointing requires it.
Runtime reporting checks actual parameter dtypes and reports optimizer groups and allocated state.
No optimizer algorithm or mixed-precision arithmetic policy changes with this CLI migration.

For example, train with Muon and Hyperball across eight GPUs on one node:

```bash
torchrun --standalone --nproc-per-node=8 -m lobotomy.pretrain.pretrain \
  --recipe.parallelism=fsdp \
  --recipe.model_shape=50m-v3 \
  --recipe.data.mix=rambley_16k_pretrain_v2 \
  --recipe.download.train=true \
  --recipe.download.eval=true \
  --trainer.save_folder=./checkpoints/50m-fsdp \
  --trainer.work_dir=./work/50m-fsdp \
  --data_loader.global_batch_size=524288 \
  --train_module.rank_microbatch_size=65536 \
  --train_module.optim.type=muon \
  --train_module.optim.weight_decay=0.0 \
  --train_module.optim.weight_decay_mode=hyperball \
  --train_module.optim.adam_weight_decay_mode=none \
  --model.block.sequence_mixer.backend=flex \
  --model.mtp.num_layers=1 \
  --model.mtp.loss_weight=0.3
```

Use `--nproc-per-node=4` and `--train_module.rank_microbatch_size=131072` for the same global
batch on four GPUs. Batch sizes are token counts: the global batch must be divisible by
`rank_microbatch_size * WORLD_SIZE`, and the microbatch must be divisible by the sequence length.
Smaller compatible microbatches accumulate gradients to maintain the same global batch.

FSDP supports the AdamW, schedule-free, Muon, and Mechanic recipes, including Hyperball with the
pinned `prejac` version. Mousse, KL-SOAP, and SkipStep KL-SOAP require single-device or DDP execution
and are rejected during FSDP configuration validation. FSDP retains the existing evaluation and
checkpoint lifecycle, including MTP's shared embedding/output head. Compilation, Flex attention,
and the fused-linear loss remain native model/train-module settings.

### Ascend graph replay

On one Ascend NPU or with DDP, graph replay reduces CPU dispatch work by recording the
compiled dense transformer blocks and reusing them across microbatches. It is off by default.
For a dropout-free dense model, use these overrides with your pretraining command:

```bash
--recipe.data.mode=chunk \
--recipe.precision=bf16-native \
--model.residual_dtype=bfloat16 \
--model.block.sequence_mixer.backend=npu_fusion \
--model.lm_head.loss_implementation=default \
--train_module.compile_model=true \
--train_module.compile_mode=default \
--train_module.npu_graph=true
```

Keep the microbatch shape constant. Replay requires BF16 residuals and does not support packed
inputs, activation checkpointing, autocast, FP8, Engram or MTP. Leave replay off for those
configurations. To compare replay with ordinary compilation, change only `npu_graph` to `false`.

The first token-phase training forward warms up and captures the blocks. Look for
`Captured ... Ascend blocks for residual shape ...` in the log before measuring throughput.
The patch phase, evaluation, embeddings, loss, gradient synchronization and optimizer stay
outside replay. Checkpoints store the original model parameters, not the graph. Each new
process captures its own graph, including after resume.

### MXFP8 training

MXFP8 replaces the backbone's `nn.Linear` modules with torchao's `MXFP8Linear`, which
quantizes activations, weights, and gradients in 32-element blocks of `float8_e4m3fn` for
both the forward and backward matrix multiplies. It requires the `torchao` extra and an
SM100 GPU, and it stores BF16 parameters:

```bash
uv sync --package modeling --extra torchao

python -m lobotomy.pretrain.pretrain \
  --recipe.precision=bf16-native \
  --recipe.model_shape=350m-v3 \
  --trainer.save_folder=./checkpoints/mxfp8 \
  --train_module.float8_config.enabled=true \
  --train_module.float8_config.ao_mxfp8='{scale_calculation_mode: rceil}' \
  --dry-run
```

The MXFP8 settings are `scale_calculation_mode` (`rceil`, the default, or `floor`),
`kernel_preference` (`auto`, the default, or `emulated`), and `wgrad_with_hp`
(`false` by default) to compute the weight gradient in high precision. The configuration
is a single YAML mapping because `ao_mxfp8` has no default value to override field by
field. `ao_mxfp8` is mutually exclusive with `ao` and `ao_recipe`.

`kernel_preference=auto` sends the GEMM to block-scaled `torch._scaled_mm`, the activation
cast to a triton kernel, and the weight cast to torchao's compiled CUDA op. That path has
no fallback: each of those raises when it cannot run, so a completed step used the
Blackwell kernels. Conversion checks the prerequisites first and refuses to start without
all of them, naming each missing one: an SM100 or newer GPU, a torchao build with its
MXFP8 CUDA kernels, and triton. Use a `torchao` wheel for the platform you train on, since
the pure-Python wheel lacks the CUDA op.

`kernel_preference=emulated` uses PyTorch casts and FP32 matrix multiplies instead. It runs
on any device, which makes it usable for numerical checks and for testing the configuration
without an SM100 GPU. It requires the batch dimension of those GEMMs to be a multiple of 32
as well. To confirm which path ran, a profiler trace shows the block-scaled GEMM and
`torchao::mxfp8_quantize` for `auto`, and elementwise dequantization followed by an ordinary
BF16 GEMM for `emulated`.

Linear modules whose input or output size is not a multiple of 32 stay in their original
precision, and the conversion logs them. The LM output projection and the gate linears
inside hyperconnections are never converted. Parameters must be BF16, so MXFP8 pairs with
`recipe.precision=bf16-native`; other precision recipes fail at conversion instead of
failing inside a cast kernel. FSDP skips its float8 all-gather scale precompute for this
path, and MXFP8 under FSDP2 has not been validated.

To mix precisions, `train_module.float8_config.modules_to_convert` limits conversion to
linear layers whose fully-qualified names match `fnmatch` patterns. For example, this
converts the feed-forward projections and leaves attention in its original precision:

```bash
--train_module.float8_config.modules_to_convert='[blocks.*.feed_forward.*]'
```

A pattern that matches no linear layer is rejected, as is an ignored name that does not
exist. Ignored names take precedence over selected ones. Both lists also apply to the `ao`
and `ao_recipe` float8 conversions.

## Checkpoints and data

Use `trainer.load_path=...` with `recipe.load_mode`:

| Mode | Model | Optimizer | Trainer state |
| --- | --- | --- | --- |
| `continue` (default) | Restore | Restore | Reset |
| `resume` | Restore | Restore | Restore |
| `weights` | Restore | Fresh | Reset |

Restored optimizer state can retain checkpoint precision and settings. Loading BF16 weights into
FP32 storage does not recover lost precision. The trainer checks `trainer.save_folder` before
`trainer.load_path`. To resume a specific step, point `trainer.load_path` at that step and use
a fresh save folder. Do not set `trainer.no_checkpoints=true`; it also disables automatic loading.

For a single-device or DDP run, use `--recipe.load_mode=resume` when changing the number of
workers. Keep the complete checkpoint directory, including all distributed checkpoint shards
and `train/rank*.pt` files. Keep the model, optimizer, dataset order, global batch and resolved
patch schedule unchanged. With `--recipe.parallelism=auto`, changing `--nproc-per-node` from
8 to 1 switches from DDP to single-device training. At 524,288 global tokens and 16,384 tokens
per rank microbatch, accumulation increases from 4 to 32 microbatches per update.

Check the restored step and data loader position before comparing losses. When the world size
changes, the trainer skips per-rank RNG restoration. The data cursor is restored, but subsequent
updates need not be bitwise identical.

`trainer.work_dir` defaults to a local save folder, or `/tmp/olmo-core/dataset-cache` for remote saves.
`recipe.download.train=true` stages the selected mix under `<work_dir>/data`.
`recipe.download.directory=/shared/fizz-data` instead uses a shared training cache, with evaluation
in its `eval-data` subdirectory. Work directories remain independent. Downloads preserve file locks,
atomic staging, deduplication, and HF bucket batching. `recipe.download.batch_size=256` controls
bucket batches; `.workers=16` controls non-bucket threads. Conflicting custom paths, mix roots,
or tokenizers are rejected when automatic downloads are enabled.

`recipe.eval.ppl=auto` preserves tokenizer-compatible evaluation selection. Rambley mixes require
`recipe.data.eval_root=...` or `recipe.download.eval=true`; the latter defaults to the WildAI
training-data source and evaluates its capped 10,000-document sample. An explicit
`recipe.eval.ppl=true` fails if the required configuration is missing; `false` disables only PPL.
`recipe.eval.downstream=true` independently enables the current task suite. Intervals belong to
`trainer.callbacks.lm_evaluator.eval_interval` and
`trainer.callbacks.downstream_evaluator.eval_interval`. Overriding an absent callback fails.

Gold-answer BPB tasks such as Minerva Math automatically use overlapping evaluation windows when
an answer exceeds the model context. Every answer token is scored once; window losses are summed
before applying the original answer's byte normalization. Short answers retain the existing scoring
behavior. This lets a 512-token model evaluate longer answers without truncating their targets.
Distributed sampler duplicates are removed, and an evaluation duration cap excludes answers whose
windows were not all scored. Longer answers require additional evaluation batches.

Rambley presets use EOS-only document boundaries and disable BOS for training, PPL, and downstream
evaluation. Existing shards from `tokenize_hf_stream.py` already use this format and do not need
retokenization.

## Engram memory

Enable `model.engram.type=hashed` or `tensorized`. All tuning fields are native:
`model.engram.layers`, `.max_order`, `.num_heads`, `.embedding_dim`, `.table_size`, `.rank`,
`.kernel_size`, `.padding_token_id`, `.hash_seed`, `.signed_sqrt_gate`, and `.share_factors`.
Memory dtype and padding default to the model and tokenizer. Invalid dimensions or dtype conflicts
fail before execution. Adam variants retain the memory-embedding decay exclusion.

Use `recipe.engram.token_id_map_path=/local/map.json` for a local array of canonical token IDs,
or `model.engram.token_id_map=[...]` inline. These are mutually exclusive. Local mappings covering
the unpadded tokenizer vocabulary are expanded for padded model vocabulary entries.

## Streaming tokenizer

```bash
python -m lobotomy.tokenize.tokenize_hf_stream \
  --tokenize.dataset=mlfoundations/dclm-baseline-1.0-parquet \
  --tokenize.tokenizer=allenai/dolma2-tokenizer \
  --tokenize.dest=./tokenized \
  '--tokenize.text_fields=[text]' \
  --tokenize.num_workers=4 \
  --tokenize.store_sample=false
```

All tokenizer fields live under `tokenize.*`; `--help` lists defaults and `--dry-run` validates
without dataset/tokenizer loading or destination access. `tokenize.text_fields` replaces repeated
text-field flags. Streaming, shard formats, spawn workers, upload batching, resume fingerprints,
and manifests retain their existing behavior. Do not change fingerprinted settings while resuming;
use a new output prefix for a different tokenization configuration.

## Validation

```bash
python -m pytest apps/pretrain/tests/scripts/fizz_pretrain_test.py apps/pretrain/tests/scripts/fizz_fsdp_test.py apps/tokenize/tests/tokenize_hf_stream_test.py -q
```

The suite includes the captured configuration for the before command, native override validation,
precision/DDP/FSDP and optimizer updates, Engram, shared downloads, and tokenizer publication/resume
tests. FSDP integration covers accumulated Muon/Hyperball updates with MTP, evaluation, and
checkpoint continuation. CUDA cases use 2, 4, or 8 GPUs as available, including compiled Flex
attention with the fused-linear loss when Liger is installed; CPU cases use PyTorch 2.14+.

### ScheduleFree+ production diagnostics

For `schedule_free_plus_adamw`, enable sampled diagnostics with:

```bash
--train_module.sfplus_diagnostics_interval=100 \
--train_module.sfplus_diagnostics_prediction_tokens=128
```

Both default to `0` (disabled). The interval counts **trainer steps**, including
rejected steps. Choose a multiple of `trainer.metrics_collect_interval`. Logging
starts after optimizer state has been initialized, and these settings can be
changed when resuming without changing optimizer hyperparameters.

Metrics are sent through the existing logger to W&B under `optim/sfplus/`:

- `loss`, `correction_inner`, `beta`, `correction`, `numerator_unclamped`, and
  `numerator` separate the reported CE-plus-Z objective from
  `beta * <g_raw, z-x>` and its nonnegative truncation.
- `denominator/proxy` is the instantaneous L1 approximation;
  `denominator/ema` is the actual bias-corrected EMA used by SF+.
  `denominator/quadratic` uses the **updated** Adam second moment, bias correction,
  epsilon, and Hyperball's `R / ||direction||` factor where applicable.
- `gradient_scale` records the clipping multiplier `s`. With clipped gradients
  `g_c = s*g_raw` and Adam denominator `d`, the compared metrics are
  `sqrt(pi/2) * sum(k*abs(g_c))/s` and `sum(k*g_c**2/d)/s`.
  The `*_clipped` fields omit that final division. The separately named
  `quadratic_raw_gradient` is `sum(k*g_raw**2/d)` with the same preconditioner;
  it is **not** the same clipping convention. `k=1` without Hyperball.
  The quadratic measurement is sampled, not a second per-step EMA.
- `gradient_dot_proposed_direction` measures alignment with the pre-projection Adam
  direction; `gradient_dot_realized_y_update` is the raw gradient dotted with the
  actual training-parameter displacement (negative predicts descent).
- `movement/{x,y,z}/{absolute_norm,relative_norm,angle_deg}` measures realized
  optimizer movement. Angles are in degrees; relative movement divides by the
  previous state's norm. `angle_defined=0` identifies zero-norm states where the
  reported zero angle is a placeholder. `step_accepted` distinguishes rejections.
- `parameter/<model parameter name>/...` gives denominator contributions and
  x/y/z movement for each matrix, so the final MLP can be compared with other layers.
- `prediction/{kl_before_after,top1_changed,logit_change_rms}` compares the same
  standalone prefix of the first training sequence on each rank immediately
  before and after the update. These metrics average across ranks. The probe
  uses evaluation mode at **y**, retains the training autocast precision, omits
  packing metadata, and preserves RNG and module modes. It is a small training
  prefix diagnostic, **not held-out validation** or an x/z prediction comparison.

Snapshots temporarily add approximately three parameter-sized buffers, plus
moment-preview work and distributed reductions. Prediction logging adds two
no-gradient forwards and vocabulary logits for the sampled prefix; it may also
trigger a separate compiled graph. Set `sfplus_diagnostics_prediction_tokens=0`
for optimizer statistics alone. No gradients, moments, or step sizes are changed.

The diagnostics support single-device and data-parallel SF+ Adam training,
including DTensor-sharded optimizer statistics. Pipeline, tensor, and context
parallel configurations are rejected explicitly. Prediction probes require
a dense, non-FP8 model. The dependency pin includes the existing prejac Hyperball
implementation needed by these configurations.

## Patch pretraining

Use `recipe.patch.size` and `recipe.patch.frac` to enable
[patch-level pretraining](https://arxiv.org/abs/2407.12665):

```bash
python -m lobotomy.pretrain.pretrain \
  --trainer.save_folder=./checkpoints \
  --recipe.data.mix=rambley_16k_pretrain_v1 \
  --trainer.max_duration.unit=tokens \
  --trainer.max_duration.value=100000000000 \
  --recipe.patch.size=4 \
  --recipe.patch.frac=0.80
```

`frac` is the fraction of the **raw-token budget**, before compression, assigned to
patch prediction. This example trains on approximately 80B raw tokens as 20B patches,
then 20B ordinary tokens. It processes the same total data as a 100B-token baseline,
with approximately 40% as many transformer positions. With constant model positions
per optimizer step, each phase takes half the steps. Runtime savings depend on data
loading, vocabulary projection, and communication overhead.

`dataset.sequence_length`, `data_loader.global_batch_size`, and
`train_module.rank_microbatch_size` describe transformer positions. Patch steps read
`size` times as many raw tokens with unchanged sequence and microbatch counts.
Step-based durations specify the baseline budget: 100 baseline steps with K=4 and
frac=0.80 resolve to 20 patch steps and 20 token steps. Epoch durations (including
the default one epoch) automatically derive their raw-token budget from the prepared datamix loader. This counts the actual long-block sequences,
including padding and source repetitions, after normal incomplete-batch truncation.
Patch steps round down, and token steps round up to cover the remaining raw-token
budget; frac=1 instead rounds up to whole patch steps. `--dry-run` reports resolved
budgets for token/step durations; epoch budgets are resolved and reported at training
startup after loading the datamix. The defaults, frac=0 or size=1, retain ordinary training.

Both phases read the selected datamix normally using one shuffled ordering of long
raw blocks. Token training splits the remaining blocks into shorter windows. Loader
checkpoints preserve partially consumed blocks, and resume requires the same resolved
schedule. Truncate mode uses the longer raw document limit throughout this run; packed
mode pads documents to patch boundaries and preserves document-isolated attention.
Token counts include padding, following the normal loader's accounting.

The model averages each patch's token embeddings and predicts every token of the next
patch with a shared vocabulary distribution. With
`--model.lm_head.loss_implementation=fused_linear`, CUDA patch training uses chunked
vocabulary projections and a Triton kernel that computes patch cross entropy, z-loss,
and logit gradients together. Linear gradients are computed during forward with FP32
weight/bias accumulation, avoiding projection recomputation during backward. This path
supports scalar `sum`/`mean` losses and first-order gradients. It does not require Liger
for patch loss (the ordinary fused token loss still does).

The default backend, CPU/float64 execution, unreduced losses, and explicit-logit requests
retain chunked, checkpointed vocabulary projections. Compilation reuses one fallback
patch-loss chunk while the outer chunk loop runs eagerly, keeping compilation independent
of the number of full chunks in a microbatch. Token training retains the selected
ordinary/fused loss backend. No patch parameters are added. Positions and
sliding windows use patch coordinates during the patch phase. PPL and downstream
evaluations are skipped throughout the patch phase, including startup, fixed-step,
and finish evaluations. Normal evaluation schedules resume after the first token-training
step; evaluations use ordinary next-token prediction. Patch-only runs perform no evaluations.

The phase transition retains model weights and the data cursor, rebuilds the optimizer
(including schedule-free averaging state), and restarts the learning-rate schedule
using phase-local progress. It runs exactly once across checkpoint resumes. Dense
and looped models support single-device, DDP, and FSDP execution. MTP, Engram, and
normalized models are currently rejected.
Combine the normal loop recipe with patch settings, for example
`--recipe.loop.loop_counts=[2,4] --recipe.patch.size=4 --recipe.patch.frac=0.80`.
Each microbatch samples its loop count normally in both training phases. Patch embeddings
are pooled before the prelude/body/coda, and the same shared head predicts the next patch.
Loop residual gates, deterministic loop sampling on resume, and the phase-boundary optimizer
reset retain their normal behavior. After the patch phase, token-level evaluations still
sweep the configured evaluation loop counts. The existing InfiLoop gate uses a scalar
parameter that FSDP cannot shard; use an ungated loop, sigmoid gate, or dynamic sigmoid
gate with FSDP.

Validate the fused patch path on a CUDA node with Triton installed:

```bash
python -m pytest -q libs/modeling/tests/nn/functional/patch_loss_test.py
python -m pytest -q apps/pretrain/tests/scripts/fizz_patch_test.py
```

The first suite compares losses and input/weight/bias gradients against independent
token cross entropy, including the 896-wide, 16,384-vocabulary head, BF16 autocast,
native BF16, repeated/ignored targets, tied embeddings, and compilation. These CUDA
checks skip on CPU; passing CPU regression tests does not validate the Triton kernel.
An identical-logit test isolates the Triton loss and gradients with strict tolerances.
The end-to-end BF16 comparison allows 0.05% relative loss error and bounds gradient
RMS/peak errors to 1% of their reference scales, accounting for different GEMM shapes,
chunk accumulation, and upstream gradient scaling. FP32 checks retain tight tolerances.

Compare the existing and fused patch loss using the synthetic head-only benchmark:

```bash
for backend in default fused_linear; do
  python -m lobotomy.experiments.scripts.benchmark_attention_residual \
    --kind patch_loss --loss-implementation "$backend" \
    --width 896 --vocab-size 16384 --batch-size 32 --sequence-length 2048 \
    --patch-size 4 --warmup 10 --steps 20 --repeats 5
done
```

This measures forward plus backward after compilation/warmup and reports peak allocated
GPU memory. Throughput counts patch positions, not raw targets. Lower `--batch-size` for
smaller GPUs. Run both backends in alternating order on an otherwise idle node; head-only
speedups must still be checked in full training. Add `--profile=patch-loss.json` to collect
a trace. GPU correctness and B200 throughput must be established before a long run.

Token metrics retain `throughput/total tokens` as the cumulative raw-token count and
also expose `throughput/total raw tokens` and `throughput/total effective tokens`.
Effective tokens count one position per patch during patch training and one per token
thereafter. These totals include the first step and are reconstructed from the saved
raw-token count and patch schedule on resume. Both counts include padding, following
the data loader's accounting. Without patches, raw and effective totals are equal.


### Hyperconnections

Hyperconnections keep multiple residual streams and configure the read, write,
and stream mixer independently. For example:

```bash
lobotomy-fizz-pretrain \
  --recipe.model_shape=10m-v3 \
  --trainer.save_folder=/path/to/run \
  --model.hyper_connection.preset=identity_hc \
  --model.hyper_connection.read.granularity=elementwise \
  --model.hyper_connection.read.generator=low_rank_mlp \
  --model.hyper_connection.read.rank=16 \
  --model.hyper_connection.mixer.kind=unconstrained
```

The table shows the resolved configuration for each preset. Gate entries list
`granularity / generator / context / activation`; mixer entries list
`kind / generator / context`. Static gates ignore their context, and identity
mixers ignore their generator and context.

| Preset | Read gate | Write gate | Mixer | Normalization and reduction | Other settings |
| --- | --- | --- | --- | --- | --- |
| `hc` (`shc`) | `scalar / static / all_streams / identity` | `scalar / static / all_streams / identity` | `unconstrained / static / all_streams` | `read_norm=none`, `gate_norm=per_stream_rms`, `read_reduction=sum` | Defaults |
| `dhc` | `scalar / linear / per_stream / base_plus_tanh` | `scalar / linear / per_stream / base_plus_tanh` | `unconstrained / linear / per_stream` | `read_norm=none`, `gate_norm=per_stream_layer_norm`, `read_reduction=sum` | `eps=1e-5`, `share_read_mixer_scale=true` |
| `identity_hc` (`identityhc`) | `scalar / linear / all_streams / sigmoid` | `scalar / linear / all_streams / sigmoid_x2` | `identity / linear / all_streams` | `read_norm=none`, `gate_norm=full_state_rms`, `read_reduction=sum` | Defaults |
| `gated_residual` (`gated_residual_like`) | `elementwise / low_rank_mlp / all_streams / sigmoid` | `scalar / linear / all_streams / sigmoid_x2` | `identity / linear / all_streams` | `read_norm=per_stream_rms`, `gate_norm=per_stream_rms`, `read_reduction=mean` | Both gates: `learned_base=false`, `scale_mode=divide_streams`; `stream_affine=true`, `branch_norm=false`, `final_read=true` |

All presets default to `streams=4` and `eps=1e-6`, except where shown. Gate
defaults are `rank=null`, `learned_base=true`, and `scale_mode=learned`; a null
rank resolves to `max(1, d_model // 8)` for a low-rank generator. Unless shown,
`share_read_mixer_scale=false`, `stream_affine=false`, `branch_norm=true`, and
`final_read=false`. Preset values can be overridden by other
`model.hyper_connection.*` arguments. The `gated_residual` preset reproduces
the previous gated-residual architecture, including stream-wise affine
normalization and the final gated read. Existing GR checkpoints need explicit
parameter conversion before loading.

`read` and `write` each support `granularity` (`scalar`, `elementwise`),
`generator` (`static`, `linear`, `low_rank_mlp`), `context` (`per_stream`,
`all_streams`), and `activation` (`identity`, `sigmoid`, `sigmoid_x2`,
`base_plus_tanh`). Low-rank generators accept `rank`, defaulting to model width
divided by eight. Per-stream generators share their projection across streams;
all-stream generators project the flattened state. Dynamic gates have learned
base and scale parameters by default; `learned_base` and `scale_mode` configure
these. `base_plus_tanh` adds a scaled tanh to its base. Static `base_plus_tanh`
returns its learned base. `stream_affine`, `branch_norm`, and `final_read`
control the stream normalization and branch/final reads used by the gated
residual preset.

Compatible linear read and write projections share one matrix multiplication by
default. Set `--model.hyper_connection.combine_gate_projections=false` to use
separate projections for comparison or when that is faster on your hardware.
Both modes retain the same parameter names and checkpoint format; floating-point
rounding can differ, particularly in BF16 gradients.

VHA and hyperconnections select their supported Triton kernels automatically on CUDA.
The explicit settings are `--model.block.sequence_mixer.virtual_kernel_backend=auto`
and `--model.hyper_connection.kernel_backend=auto`; set either to `torch` to use
PyTorch for that component. Unsupported dtypes, layouts, and configurations also
fall back to PyTorch. With compiled hyperconnections, `auto` uses Inductor because
it was faster and used less memory in the tested training workload. VHA query
expansion and postmix can use Triton during compiled training. The FlexAttention
mask-block optimization is selected independently on supported GPUs and PyTorch
versions. Triton must be installed in the training environment for these kernels;
FLA is not required. FLA's HC kernels were benchmarked but are not selected by Fizz.

The mixer uses `kind=identity` or `unconstrained`, with `generator=static` or
`linear` and `context=per_stream` or `all_streams`. Dynamic unconstrained
mixing adds a scaled tanh projection to a learned identity-initialized matrix.
`doubly_stochastic` is reserved and currently rejected. `read_norm` controls
normalization before read aggregation; `gate_norm` independently controls the
gate inputs (`per_stream_rms`, `full_state_rms`, or `per_stream_layer_norm`).
`read_reduction` chooses `sum` or `mean` for reads and for the final stream
reduction before the LM head. SimpleHC's grouped gate inputs and fused kernels
are not part of the identity HC preset.

Hyperconnections are mutually exclusive with attention residuals.
They support standard and ungated pre-norm FFNs, patch training,
FP8 backbone projections, activation checkpointing, compilation, and data
parallelism. Gate projections stay in model precision under FP8. Loop models, MTP,
Engram, and embedding norms are not supported.
The exact `gated_residual` and `identity_hc` presets support standalone Rambley V2 HF export.
Other hyperconnection variants are not supported.

The gated residual preset follows [Qwen3.8-Flash-Next §2.2](https://arxiv.org/html/2608.30320v1#S2.SS2)
and its [Hugging Face implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py).
