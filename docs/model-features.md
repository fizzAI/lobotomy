# Model features

Native `model.*` overrides select the architectural features below. They apply
to the Fizz pretrainer and any app that reconstructs a model from a checkpoint
configuration. `--dry-run` prints the resolved experiment and parameter counts,
which is the cheapest way to check what a feature adds.

## Feed-forward and block variants

| Feature | Configuration |
| --- | --- |
| Block normalization | `model.block.name=reordered_norm` or `default` |
| SwiGLU clamping | `model.block.feed_forward.swiglu_limit=10` (`null` disables) |
| Ungated MLP | `model.block.feed_forward.name=ungated` with `activation=relu2` |
| STEM feed-forward | `model.block.feed_forward.name=stem` |

- **SwiGLU clamping** caps the gate before SiLU and clamps the linear branch
  symmetrically: `silu(min(gate, limit)) * clamp(linear, -limit, limit)`. It adds
  no parameters and requires `activation=silu`.
- **Ungated MLP** drops the gate branch: `w2(activation(w1(x)))`. Two
  projections instead of three; for a parameter-matched comparison set
  `hidden_size` to 1.5x the SwiGLU width. `swiglu_limit` is rejected for ungated
  variants.
- **STEM feed-forward** replaces the `w3` up-projection with a per-layer token
  table: `w2(silu(w1(x)) * U[t])`, one row per vocabulary token. `dedup=true`
  (default) looks up each distinct token once. `offload=true` keeps the table in
  CPU memory and copies needed rows on a separate CUDA stream, but is
  inference-only and rejected by DDP/FSDP. Hugging Face export does not support
  STEM.

## Virtual head attention and dynamic convolutions

`model.block.sequence_mixer.name=virtual` with
`model.block.sequence_mixer.virtual_expansion=2` enables virtual head attention
(VHA). Parameter reports estimate the folded GQA-equivalent count for exports.
VHA kernels use Triton automatically on CUDA
(`model.block.sequence_mixer.virtual_kernel_backend=auto`, `torch` to force
PyTorch).

`model.block.sequence_mixer.dynamic_conv='{width: 4, rank: 16}'` adds low-rank
dynamic short convolutions on Q, K, and V (before virtual expansion for Q).
CUDA uses a Triton kernel for ordinary sequences and a boundary-aware PyTorch
implementation for packed documents.

## Multi-token prediction

DeepSeek-V3/MiMo-style MTP:

```bash
--model.mtp.num_layers=1 \
--model.mtp.loss_weight=0.3
```

`--model.mtp=null` disables it. The objective gains the weighted MTP loss while
next-token CE keeps its meaning; logs include `MTP loss` and each depth's CE.
MTP blocks inherit the final backbone block's attention backend, precision,
normalization, and positional settings unless overridden under
`model.mtp.block.*`. MTP is a training objective; there is no speculative
decoding. Enabling it adds parameters, so resuming requires a checkpoint with
the same MTP architecture. MTP works with single-device, DDP, and FSDP and all
three precision modes, but not with patch pretraining or hyperconnections.

## Looped transformers

```bash
--recipe.loop.loop_counts=[2,4] \
--recipe.loop.num_prelude_blocks=1 \
--recipe.loop.num_loop_blocks=4 \
--recipe.loop.num_coda_blocks=1 \
--recipe.loop.residual_gate=infiloop
```

Prelude blocks run once, the loop body runs with shared weights for a count
sampled per microbatch from `loop_counts`, and the coda blocks run once. Set
segment sizes through the recipe; `model.n_layers` is derived. Evaluations sweep
`recipe.loop.eval_loop_counts` (default `loop_counts`) with per-count metrics.
Engram, attention residuals, and YaRN context scaling are not supported.

`recipe.loop.residual_gate` selects what each iteration writes into the
residual stream: `none`, `infiloop` (learned content-weighted decay),
`sigmoid` (learned elementwise gate), or `dynamic_sigmoid` (low-rank MLP
computing per-token/channel acceptance, default rank 16, initial acceptance
0.5). Gate parameters use the auxiliary AdamW path and are excluded from weight
decay by schedule-free optimizers. Changing gate types requires a fresh run or
checkpoint conversion, because the parameter sets differ.

## Learned attention sinks

```bash
--model.block.sequence_mixer.use_attention_sink=true
```

Adds a learned softmax sink bias per query head, starting at zero and trained in
the optimizer's vector parameter group. Full and sliding window attention both
support it. Enabling sinks adds parameters, so checkpoints without sinks need
conversion first; with multiple block configs, enable the option on each
`sequence_mixer`.

Backend support depends on the kernel:

| Backend | Notes |
| --- | --- |
| `flash_4` (default) | Needs `flash-attn-4>=4.0.0b26` for sink gradients. In `4.0.0b34`, SM120 GPUs (RTX PRO 6000 Blackwell, RTX 5090) do not support native sinks. |
| `flex` | Compiled PyTorch FlexAttention (PyTorch >= 2.7). Sparse block masks, GQA, differentiable sink normalization, no dense score matrix. Requires zero attention dropout; no intra-document masking or KV caching. |
| `flex_flash` | FlexAttention with `kernel_options={"BACKEND": "FLASH"}`, for GPUs with the FA4-backed integration. FP16/BF16 only. Unsupported GPUs fail with a clear error. |
| `torch` | Eager PyTorch; use `recipe.precision=fp32` for FP32 computation. |

FlexAttention compiles its kernels even with `train_module.compile_model=false`,
so the first step includes compilation. MTP blocks inherit the backbone backend
unless configured explicitly.

## Attention residuals

Block AttnRes with reordered-norm blocks (also supported with `default`
pre-norm):

```bash
--model.block.name=reordered_norm \
--model.attention_residual.block_size=4
```

`block_size` counts attention/MLP sublayers: `1` is Full AttnRes, `4` groups two
transformer blocks. `--model.attention_residual=null` disables it. Reordered
norm applies each branch's norm to its output before saving it as an AttnRes
source. This adds parameters, so standard-residual checkpoints need conversion.
Engram and other block variants are not supported.

The default `torch` backend can be replaced by the fused FLA backend
(`model.attention_residual.backend=fla`, `fla` extra, pinned upstream commit),
with `fla_checkpoint_level=1` recomputing the mixed residual during backward and
`0` saving it in FP32. Non-CUDA or float64 execution falls back to PyTorch.

Benchmarking: `python -m lobotomy.experiments.scripts.benchmark_attention_residual
--block-size 4 --backend fla` measures a reproducible single-GPU forward/backward
with synthetic data; see [kernel notes](kernels.md) for measured results.

## Hyperconnections

Hyperconnections keep multiple residual streams and configure the read, write,
and stream mixer independently:

```bash
--model.hyper_connection.preset=identity_hc \
--model.hyper_connection.read.granularity=elementwise \
--model.hyper_connection.read.generator=low_rank_mlp \
--model.hyper_connection.mixer.kind=unconstrained
```

| Preset | Read gate | Write gate | Mixer | Normalization and reduction |
| --- | --- | --- | --- | --- |
| `hc` (`shc`) | `scalar / static / all_streams / identity` | `scalar / static / all_streams / identity` | `unconstrained / static / all_streams` | `read_norm=none`, `gate_norm=per_stream_rms`, `read_reduction=sum` |
| `dhc` | `scalar / linear / per_stream / base_plus_tanh` | `scalar / linear / per_stream / base_plus_tanh` | `unconstrained / linear / per_stream` | `read_norm=none`, `gate_norm=per_stream_layer_norm`, `read_reduction=sum`, `eps=1e-5`, `share_read_mixer_scale=true` |
| `identity_hc` | `scalar / linear / all_streams / sigmoid` | `scalar / linear / all_streams / sigmoid_x2` | `identity / linear / all_streams` | `read_norm=none`, `gate_norm=full_state_rms`, `read_reduction=sum` |
| `gated_residual` | `elementwise / low_rank_mlp / all_streams / sigmoid` | `scalar / linear / all_streams / sigmoid_x2` | `identity / linear / all_streams` | `read_norm=per_stream_rms`, `gate_norm=per_stream_rms`, `read_reduction=mean`, plus `stream_affine=true`, `branch_norm=false`, `final_read=true` |

All presets default to `streams=4` and `eps=1e-6` unless shown. Gate entries are
listed as `granularity / generator / context / activation`, mixer entries as
`kind / generator / context`. Preset values can be overridden by other
`model.hyper_connection.*` arguments. `read` and `write` support `granularity`
(`scalar`, `elementwise`), `generator` (`static`, `linear`, `low_rank_mlp`),
`context` (`per_stream`, `all_streams`), and `activation` (`identity`,
`sigmoid`, `sigmoid_x2`, `base_plus_tanh`); `read_norm`, `gate_norm`, and
`read_reduction` configure normalization and reduction.

Compatible linear read/write projections share one matrix multiplication by
default (`combine_gate_projections=false` for separate ones, same parameters).
CUDA selects Triton kernels automatically (`model.hyper_connection.kernel_backend`,
`torch` to force PyTorch); FLA's HC kernels are not selected.

Hyperconnections are mutually exclusive with attention residuals. They support
standard and ungated feed-forwards, patch training, FP8 projections, activation
checkpointing, compilation, and data parallelism. Loop models, MTP, Engram, and
embedding norms are not supported. The `gated_residual` and `identity_hc`
presets support Rambley V2 Hugging Face export; other variants do not. The
gated residual preset follows [Qwen3.8-Flash-Next §2.2](https://arxiv.org/html/2608.30320v1#S2.SS2).
Existing gated-residual checkpoints need explicit parameter conversion.

## Engram memory

`model.engram.type=hashed` or `tensorized` adds Engram memory. Tuning fields are
native: `model.engram.layers`, `.max_order`, `.num_heads`, `.embedding_dim`,
`.table_size`, `.rank`, `.kernel_size`, `.padding_token_id`, `.hash_seed`,
`.signed_sqrt_gate`, `.share_factors`. Memory dtype and padding default to the
model and tokenizer. `recipe.engram.token_id_map_path=...` supplies a local token
ID map, or `model.engram.token_id_map=[...]` inline (mutually exclusive). Engram
is not supported by loop models, patch pretraining, hyperconnections, or
attention residuals.
