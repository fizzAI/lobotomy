# Model features

Architectural features are configured through `model.*` overrides (and a few
`recipe.*` presets). They apply to the Fizz pretrainer and any app that builds
a model from a checkpoint config.

Run with `--dry-run` to inspect the resolved config and parameter counts before
starting a training run.

## Feed-forward and block variants

| Feature | Configuration |
| --- | --- |
| Block normalization | `model.block.name=reordered_norm` or `default` |
| SwiGLU clamping | `model.block.feed_forward.swiglu_limit=10` (`null` disables) |
| Ungated MLP | `model.block.feed_forward.name=ungated`, `activation=relu2` |
| STEM feed-forward | `model.block.feed_forward.name=stem` |
| FiLM modulation | `model.block.feed_forward.film='{rank: 64, n: 1}'` (`null` disables) |

- **SwiGLU clamping**: caps the gate before SiLU and clamps the linear branch
  symmetrically: `silu(min(gate, limit)) * clamp(linear, -limit, limit)`. Adds
  no parameters and requires `activation=silu`.
- **Ungated MLP**: removes the gate projection (`w2(activation(w1(x)))`), using
  two projections instead of three. For a parameter-matched comparison, set
  `hidden_size` to 1.5x the SwiGLU width. `swiglu_limit` is rejected.
- **STEM feed-forward**: replaces the `w3` up-projection with a per-layer token
  table (`w2(silu(w1(x)) * U[t])`, one row per vocabulary token).
  - `dedup=true` (default) looks up each distinct token once.
  - `offload=true` keeps the table in CPU memory and copies needed rows on a
    separate CUDA stream; this is inference-only and rejected under DDP/FSDP.
  - Hugging Face export does not support STEM.
- **FiLM modulation**: scales and shifts the hidden activation per channel with
  coefficients predicted from the input embeddings of the current position and
  up to `n - 1` preceding positions:
  `w2((1 + gamma) * act + beta)` where `(gamma, beta) = film(e_{t-n+1}, ..., e_t)`.
  The modulation map is zero at initialization, so the model starts identical to
  an unmodulated one and the film parameters learn away from the identity.
  - `rank=null` (default) maps the windowed embedding to the modulation with one
    full-rank projection, costing `2 * n * d_model * hidden_size` matrix
    parameters per layer, about two thirds of a SwiGLU MLP when `n=1`. Set
    `rank` to factorize the map and cut that cost to
    `rank * (n * d_model + 2 * hidden_size)`.
  - `n` sets the historical window size and defaults to `1`, which reads only
    the current token embedding. For larger values, the embedding window is
    ordered oldest to newest and zero-padded before the start of the sequence.
    Cached decoding is not supported for `n > 1` yet.
  - Supported by the dense and ungated MLPs, including MTP depths, `npu_graph`
    replay, and Hugging Face export through the Rambley v2 modeling files
    (default pre-norm and attention-residual blocks). Rejected by `stem`
    feed-forward and hybrid Hugging Face export.
  - The parameters are part of the checkpoint, so enabling or resizing the
    modulation or its window needs a fresh run or checkpoint conversion.

## Virtual head attention and dynamic convolutions

Enable virtual head attention (VHA) with:

```bash
--model.block.sequence_mixer.name=virtual \
--model.block.sequence_mixer.virtual_expansion=2
```

- On CUDA, VHA dispatches to Triton kernels automatically
  (`model.block.sequence_mixer.virtual_kernel_backend=auto`; set to `torch` to
  force PyTorch).
- Parameter reports also print a hypothetical folded GQA-equivalent count for
  export budgeting.

To add low-rank dynamic short convolutions on Q, K, and V (applied before
virtual expansion for Q):

```bash
--model.block.sequence_mixer.dynamic_conv='{width: 4, rank: 16}'
```

CUDA uses a Triton kernel for standard sequences and a boundary-aware PyTorch
path for packed documents.

## Multi-token prediction (MTP)

DeepSeek-V3/MiMo-style multi-token prediction:

```bash
--model.mtp.num_layers=1 \
--model.mtp.loss_weight=0.3
```

Set `--model.mtp=null` to disable it.

- Adds the weighted MTP loss to the training objective while keeping next-token
  cross-entropy unchanged. Logs report `MTP loss` and per-depth CE.
- MTP blocks inherit the final backbone block's attention backend, precision,
  normalization, and positional settings unless overridden under
  `model.mtp.block.*`.
- MTP is a training objective only (there is no speculative decoding).
- Because MTP adds parameters, resuming requires a checkpoint with the same MTP
  architecture.
- Supported with single-device, DDP, FSDP, and all three precision modes. Not
  supported with patch pretraining or hyperconnections.

## Looped transformers

```bash
--recipe.loop.loop_counts=[2,4] \
--recipe.loop.num_prelude_blocks=1 \
--recipe.loop.num_loop_blocks=4 \
--recipe.loop.num_coda_blocks=1 \
--recipe.loop.residual_gate=infiloop
```

Prelude blocks run once, the shared-weight loop body runs for a count sampled
per microbatch from `loop_counts`, and coda blocks run once. Configure segment
sizes through `recipe.loop.*`; `model.n_layers` is derived automatically.

- Evaluations sweep `recipe.loop.eval_loop_counts` (defaults to `loop_counts`)
  and report per-count metrics.
- Engram, attention residuals, and YaRN context scaling are not supported.

`recipe.loop.residual_gate` controls how each loop iteration updates the
residual stream:

- `none`: standard residual addition.
- `infiloop`: learned content-weighted decay.
- `sigmoid`: learned elementwise gate.
- `dynamic_sigmoid`: low-rank MLP computing per-token/channel acceptance
  (default rank 16, initial acceptance 0.5).

Gate parameters use the auxiliary AdamW group. Changing gate types changes the
parameter set and requires a fresh run or checkpoint conversion.

## Learned attention sinks

```bash
--model.block.sequence_mixer.use_attention_sink=true
```

Adds a learned softmax sink bias per query head (initialized to zero, trained in
the optimizer's vector parameter group). Supported for both full and sliding
window attention. With multiple block configs, enable it on each
`sequence_mixer`. Because it adds parameters, checkpoints without sinks require
conversion.

Backend support:

| Backend | Support and limitations |
| --- | --- |
| `flash_4` (default) | Requires `flash-attn-4>=4.0.0b26` for sink gradients. In `4.0.0b34`, SM120 GPUs (RTX PRO 6000 Blackwell, RTX 5090) do not support native sinks. |
| `flex` | Compiled PyTorch FlexAttention (PyTorch >= 2.7). Supports sparse block masks, GQA, and differentiable sink normalization without a dense score matrix. Requires zero attention dropout; no intra-document masking or KV caching. |
| `flex_flash` | FlexAttention with `kernel_options={"BACKEND": "FLASH"}` (FA4-backed). FP16/BF16 only; unsupported GPUs fail with a clear error. |
| `npu_fusion` | Ascend NPU fused attention on recent `torch-npu` builds with sink-gradient support (BF16, 2,048-token causal or 128-window, head dim 128, zero dropout). See [accelerators](accelerators.md#ascend-npus). |
| `torch` | Eager PyTorch. Use `recipe.precision=fp32` for FP32 computation. |

FlexAttention compiles its kernels even when `train_module.compile_model=false`,
so the first step includes compilation time. MTP blocks inherit the backbone
backend unless overridden.

## Attention residuals

Block AttnRes with reordered-norm blocks (also supported with `default`
pre-norm):

```bash
--model.block.name=reordered_norm \
--model.attention_residual.block_size=4
```

Set `--model.attention_residual=null` to disable it.

- `block_size` counts attention and MLP sublayers (`1` is Full AttnRes; `4`
  groups two transformer blocks).
- `reordered_norm` applies each branch's norm to its output before saving it as
  an AttnRes source.
- Adds parameters, so standard-residual checkpoints require conversion. Engram
  and other block variants are not supported.

To use the fused FLA backend instead of PyTorch, install the `fla` extra (pinned
upstream commit) and set `model.attention_residual.backend=fla`:

- `fla_checkpoint_level=1` recomputes the mixed residual during backward; `0`
  saves it in FP32.
- Non-CUDA devices and float64 fall back to PyTorch.

Benchmark single-GPU forward/backward with:

```bash
python -m lobotomy.experiments.scripts.benchmark_attention_residual --block-size 4 --backend fla
```

## Hyperconnections

Hyperconnections maintain multiple residual streams with configurable read,
write, and stream-mixing operations:

```bash
--model.hyper_connection.preset=identity_hc \
--model.hyper_connection.read.granularity=elementwise \
--model.hyper_connection.read.generator=low_rank_mlp \
--model.hyper_connection.mixer.kind=unconstrained
```

### Presets

All presets default to `streams=4` and `eps=1e-6` unless noted. Individual
`model.hyper_connection.*` flags can override any preset field.

- **`hc` (`shc`)**: static scalar read/write gates (`all_streams`, `identity`),
  static unconstrained mixer (`all_streams`), `read_norm=none`,
  `gate_norm=per_stream_rms`, `read_reduction=sum`.
- **`dhc`**: linear per-stream scalar read/write gates (`base_plus_tanh`),
  linear per-stream unconstrained mixer, `read_norm=none`,
  `gate_norm=per_stream_layer_norm`, `read_reduction=sum`, `eps=1e-5`,
  `share_read_mixer_scale=true`.
- **`identity_hc`**: linear `all_streams` scalar read (`sigmoid`) and write
  (`sigmoid_x2`) gates, linear `all_streams` identity mixer, `read_norm=none`,
  `gate_norm=full_state_rms`, `read_reduction=sum`.
- **`gated_residual`** (following
  [Qwen3.8-Flash-Next §2.2](https://arxiv.org/html/2608.30320v1#S2.SS2)):
  `elementwise` `low_rank_mlp` `all_streams` `sigmoid` read gate, scalar linear
  `all_streams` `sigmoid_x2` write gate, linear `all_streams` identity mixer,
  `read_norm=per_stream_rms`, `gate_norm=per_stream_rms`, `read_reduction=mean`,
  `stream_affine=true`, `branch_norm=false`, `final_read=true`.

### Customization and compatibility

- `read` and `write` gates support `granularity` (`scalar`, `elementwise`),
  `generator` (`static`, `linear`, `low_rank_mlp`), `context` (`per_stream`,
  `all_streams`), and `activation` (`identity`, `sigmoid`, `sigmoid_x2`,
  `base_plus_tanh`).
- `read_norm`, `gate_norm`, and `read_reduction` control normalization and
  reduction.
- Compatible linear read/write projections share a single matmul by default
  (set `combine_gate_projections=false` for separate matmuls with the same
  parameters).
- CUDA and Ascend NPUs select Triton kernels automatically when available
  (`model.hyper_connection.kernel_backend=torch` forces PyTorch; see
  [kernel notes](kernels.md)). FLA's hyperconnection kernels are not used.
- **Supported with**: standard and ungated feed-forwards, patch training, FP8
  projections, activation checkpointing, compilation, and data parallelism.
- **Not supported with**: attention residuals, looped transformers, MTP, Engram,
  and embedding norms.
- **Export**: only `gated_residual` and `identity_hc` support Rambley V2
  Hugging Face export. Existing gated-residual checkpoints require explicit
  parameter conversion.

## Engram memory

Enable Engram memory with `model.engram.type=hashed` or `tensorized`.

- Native tuning fields: `model.engram.layers`, `.max_order`, `.num_heads`,
  `.embedding_dim`, `.table_size`, `.rank`, `.kernel_size`,
  `.padding_token_id`, `.hash_seed`, `.signed_sqrt_gate`, `.share_factors`.
- Memory dtype and padding default to the model and tokenizer settings.
- Supply a token ID map either from a file
  (`recipe.engram.token_id_map_path=...`) or inline
  (`model.engram.token_id_map=[...]`); the two are mutually exclusive.
- Not supported with looped transformers, patch pretraining, hyperconnections,
  or attention residuals.
