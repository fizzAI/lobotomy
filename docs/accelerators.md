# Accelerators

`lobotomy.runtime.accelerator` is the central capability layer for hardware
devices. Higher-level code queries accelerator capabilities rather than checking
`torch.device.type` directly. An unregistered device type that PyTorch
recognizes (`torch.get_device_module("<type>")`) still resolves to a generic
`Accelerator`, runs eager PyTorch, and reports optional features as unavailable.

## Adding an accelerator

Registering an `Accelerator` subclass supplies device-specific capabilities and
operations that cannot be probed generically:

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

Hand-written kernels are organized per target device under
`lobotomy.modeling.kernels.cuda` and `lobotomy.modeling.kernels.npu`, so
porting kernels is separate from registering an accelerator.

## Ascend NPUs

Ascend devices use `torch_npu` (the `ascend` extra on `runtime`). Two
installation constraints apply:

1. **Use the CPU build of PyTorch.** The CUDA build registers allocator settings
   that conflict with `torch_npu` and cause the interpreter to abort on import.
2. **Pin matching `torch` and `torch-npu` versions.** `torch_npu` only supports
   one exact PyTorch release. Because `uv sync` installs the default PyTorch
   build from the lockfile, install with `uv pip` so PyTorch is not replaced:

```bash
uv pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install "torch-npu==2.14.0"

# Third-party dependencies
uv pip install cached-path dataclass-extensions pyyaml rich transformers safetensors \
    huggingface_hub tqdm bettermap importlib_resources requests urllib3 click packaging \
    tokenizers 'filelock<4' pytest pytest-xdist

# Optional: in-loop evaluation and W&B logging
uv pip install torchmetrics 'datasets>=5.1.0' wandb
uv pip install "prejac @ git+https://cgit.allura.moe/git/fizz/prejac.git@0abaead908680ba34e28dc3262ab71b225dda949"

# Workspace packages in editable mode without re-resolving torch.
# Each path requires its own -e flag.
for p in libs/utils libs/io libs/config libs/runtime libs/modeling libs/data libs/eval \
         libs/train libs/cli libs/experiments apps/pretrain apps/tokenize apps/hf \
         apps/preference apps/embedding apps/rl; do
  uv pip install --no-deps -e "$p"
done

# Required in every shell that runs Python on Ascend
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

Verify that versions match with `uv pip show torch-npu`, then run the NPU tests:

```bash
python -m pytest libs/modeling/tests/nn/attention/npu_test.py -m npu
python -m pytest libs/train/tests/train_module/transformer/npu_graph_test.py -m npu
```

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
- The pretrainer needs no NPU-specific flags. The speed monitor reports tokens
  per second without MFU/peak FLOPS, because published chip figures do not
  account for virtual partitions.

### Triton kernels on Ascend

Hand-written NPU Triton kernels (see [kernel notes](kernels.md#ascend-npu-kernels-lobotomymodelingkernelsnpu))
require an Ascend build of Triton. Importing `triton` alone does not confirm NPU
support; verify the active target with:

```bash
python - <<'PY'
import torch_npu
from triton.runtime import driver
from lobotomy.modeling.kernels._triton import has_npu_triton

print(driver.active.get_current_target())
assert has_npu_triton(), "Expected the Ascend Triton backend"
PY
```

Calling `driver.active.get_current_target()` surfaces initialization errors that
would otherwise silently fall back to PyTorch. On 910B3, `triton-ascend`
3.6.0.post2 works with PyTorch and `torch-npu` 2.14.0 on CANN 9.1.0 and 9.2.0.
If building `npu_utils.cpp` fails with a C++20 error, check `CC` (GCC 13
succeeded where the system default GCC 9 could not compile PyTorch headers).

### FlashAttention for Ascend

To use [FlashAttention for Ascend](https://github.com/MinghuasLab/flash-attention-npu)
on 910B/C hardware, install a build matching your CANN, PyTorch, and `torch-npu`
versions. For source builds, set `FLASH_ATTN_BUILD_NPU=910` and:

| CLI option | Build variable | Attention dropout |
| --- | --- | --- |
| `--model.block.sequence_mixer.backend=flash_npu` | `FLASH_ATTN_BUILD_VERSION=v2` | Supported |
| `--model.block.sequence_mixer.backend=flash_npu_3` | `FLASH_ATTN_BUILD_VERSION=v3` | Must be `0.0` |

Both backends support FP16, BF16, sliding windows, and packed documents; neither
supports KV caching or learned attention sinks. If the extension fails to load,
backend selection logs a warning and falls back to the device default (check
`Using attention backend` in the log).

### Compilation and graph replay

When compilation is enabled on Ascend, `NPUAccelerator` defaults to Ascend
Inductor's DVM backend (tested with PyTorch and `torch-npu` 2.14 on 910B3),
setting `TORCHINDUCTOR_NPU_BACKEND=dvm` and `TORCHNPU_PRECOMPILE_THREADS=1`
unless already set in the environment. Fixed-length `npu_fusion` attention
compiles; packed attention runs outside the compiled graph because document
boundaries vary.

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
- The first token-phase forward warms up and captures the blocks (wait for
  `Captured ... Ascend blocks for residual shape ...` in the log before
  measuring throughput).
- Patch phase, evaluation, embeddings, loss, gradient sync, and optimizer steps
  run outside replay.
- Checkpoints store parameters only; each new process captures its own graph.

### Optional: jemalloc on Linux

If host memory allocation overhead limits throughput, try preloading jemalloc
(`sudo apt install libjemalloc2` on Debian/Ubuntu):

```bash
LD_PRELOAD="libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}" lobotomy-fizz-pretrain ...
```

This affects host allocations only. In one 8-device 910B3 DDP run without graph
replay, it improved aggregate throughput by ~12%. Benchmark steady-state
throughput with and without it on your workload.
