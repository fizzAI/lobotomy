# Accelerators

`lobotomy.runtime.accelerator` is the central capability layer for hardware
devices. Higher-level code queries accelerator capabilities rather than checking
`torch.device.type` directly. An unregistered device type that PyTorch
recognizes (`torch.get_device_module("<type>")`) resolves to a generic `Accelerator` 
instead,runs eager PyTorch, and reports optional features as unavailable.

## Adding an accelerator

Registering an `Accelerator` subclass supplies device-specific capabilities and
operations that cannot be implemented generically:

| Member | Purpose |
| --- | --- |
| `device_type` | `torch.device.type` string (registry key) |
| `dist_backend` | Default `torch.distributed` backend |
| `supports_compile`, `supports_graph_capture`, `supports_streams`, `supports_sync_debug`, `supports_triton_kernels`, `supports_reduced_precision`, `supports_flex_attention`, `supports_compiled_attention_lse` | Feature availability flags |
| `is_available`, `default_device`, `device_count` | Device discovery |
| `memory_stats`, `allocation_counters`, `reset_peak_memory_stats` | Memory reporting |
| `compute_capability`, `has_compute_capability`, `shared_memory_per_block`, `device_name`, `peak_flops_per_second` | Hardware properties |
| `get_rng_state`, `set_rng_state`, `rng_version`, `manual_seed_all`, `fork_rng_devices` | Random number generator state |
| `create_stream`, `current_stream`, `stream_context`, `create_event`, `device_guard`, `synchronize`, `empty_cache`, `set_device`, `sync_debug_mode` | Streams, events, and execution control |

The base class provides generic defaults for all of these, so subclasses
(`CPUAccelerator`, `MPSAccelerator`, `CUDAAccelerator`, `NPUAccelerator`) only
override what differs.

To add a device-specific attention backend, add its name to
`AttentionBackendName`, register the class with `register_backend`, and declare
its requirements in `assert_supported`.

Custom kernels are organized per-accelerator under the
`lobotomy.modeling.kernels` namespace, such as `lobotomy.modeling.kernels.cuda`
for CUDA kernels or `lobotomy.modeling.kernels.npu` for Ascend kernels.

## Ascend NPUs

Ascend devices use `torch_npu` (the `ascend` extra on `runtime`). See the
[Ascend installation guide](install.md#ascend-npus) for tested versions, setup
commands, NPU tests and optional Triton support.

Default NPU behavior:

- `get_default_device()` returns `npu`, distributed training uses `hccl`,
  autocast uses `bfloat16`, and `npu_fusion` is the default attention backend.
- `npu_fusion` supports packed document attention (which the portable backend
  does not).
- On recent `torch-npu` builds with sink-gradient support, learned attention
  sinks are passed as FP32 logits for BF16, 2,048-token causal or 128-window
  attention with head dim 128 and zero dropout (running once per document for
  packed inputs). Other sink configurations and KV caching fall back to the
  portable backend.
- The pretrainer needs no NPU-specific flags. For recognized Ascend 910B and
  910C variants, the speed monitor estimates BF16 MFU from the rated Cube core
  count and frequency per logical device (about 295 TFLOP/s for `Ascend910B3`
  and 354 TFLOP/s for `Ascend910_9382`). For a virtual partition, set
  `device_peak_flops_per_second` on the speed monitor to the partition's peak
  in FLOP/s. Unknown devices still report throughput without automatic MFU.

### FlashAttention for Ascend

To use [FlashAttention for Ascend](https://github.com/MinghuasLab/flash-attention-npu)
on 910B/C hardware, install a build matching your CANN, PyTorch, and `torch-npu`
versions. For source builds, set `FLASH_ATTN_BUILD_NPU=910` and:

| CLI option | Build variable | Attention dropout |
| --- | --- | --- |
| `--model.block.sequence_mixer.backend=flash_npu` | `FLASH_ATTN_BUILD_VERSION=v2` | Supported |
| `--model.block.sequence_mixer.backend=flash_npu_3` | `FLASH_ATTN_BUILD_VERSION=v3` | Must be `0.0` |

Both backends support FP16, BF16, sliding windows, and packed documents, and neither
supports KV caching (for generation) or learned attention sinks. If the extension 
fails to load, backend selection logs a warning and falls back to the device default
(look for `Using attention backend` in the log).

### Compilation and graph replay

When compilation is enabled on Ascend, `NPUAccelerator` defaults to Ascend
Inductor's DVM backend, setting `TORCHINDUCTOR_NPU_BACKEND=dvm` and `TORCHNPU_PRECOMPILE_THREADS=1`
unless already set in the environment. It also enables `allow_internal_format`
so ACLNN kernels can keep internal tensor formats between operations.
Fixed-length `npu_fusion` attention compiles; currently, packed attention runs
outside the compiled graph because document boundaries are variable.

For single-NPU or DDP training of dropout-free dense models, optional graph
replay records the compiled transformer blocks and replays them across
microbatches to reduce host dispatch overhead (off by default):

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

Graph replay requirements and behavior:

- Microbatch shape must stay constant.
- Requires BF16 residuals; does not support packed inputs, activation
  checkpointing, autocast, FP8, Engram, or MTP.
- The first training forward (in either the patch or token phase) warms up and
  captures the blocks; the pooled patch residual and the token residual share one
  shape, so one graph serves both. Wait for
  `Captured ... Ascend blocks for residual shape ...` in the log before
  measuring throughput.
- Embedding pooling, evaluation, loss, gradient sync, and optimizer steps
  run outside replay.
- Checkpoints do not store graphs, and each new process will capture its own graph.

Performance notes on Ascend:

- Patch training predicts several raw tokens per model position from one
  distribution. On NPU this uses a fused Triton kernel
  (`lobotomy.modeling.kernels.npu.patch_loss`) instead of the decomposed
  gather/softmax/scatter autograd path, matching the CUDA `fused_linear` speedup.
- `npu_fusion` uses the BSND layout (no transposes) at head widths 64 and 128 for
  fixed 2048-token inputs; the native-sink and blocked-window fast paths still
  require head width 128.

### Optional: jemalloc on Linux

If host memory allocation overhead limits throughput, try preloading jemalloc
(`sudo apt install libjemalloc2` on Debian/Ubuntu):

```bash
LD_PRELOAD="libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}" lobotomy-fizz-pretrain ...
```

This affects host allocations only. In one 8-device 910B3 DDP run without graph
replay, it improved aggregate throughput by ~12%. Benchmark steady-state
throughput with and without it on your workload.
