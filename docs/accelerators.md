# Accelerators

`lobotomy.runtime.accelerator` is the one place the workspace asks what a device
can do. Code above it queries capabilities instead of comparing
`torch.device.type`, so an unregistered device type still resolves to an
`Accelerator`, runs eager PyTorch, and reports every optional feature as
unavailable.

## Adding an accelerator

A device Torch already knows (`torch.get_device_module("<type>")` returns a
module) runs with no new code. Registering an `Accelerator` adds the knowledge
that cannot be probed:

| Member | What it answers |
| --- | --- |
| `device_type` | The `torch.device.type` string this implementation serves (the registry key) |
| `dist_backend` | The default `torch.distributed` backend |
| `supports_compile`, `supports_graph_capture`, `supports_streams`, `supports_sync_debug`, `supports_triton_kernels`, `supports_reduced_precision`, `supports_flex_attention`, `supports_compiled_attention_lse` | Which optional paths may run here |
| `is_available`, `default_device`, `device_count` | What exists and what to use |
| `memory_stats`, `allocation_counters`, `reset_peak_memory_stats` | Memory reporting |
| `compute_capability`, `has_compute_capability`, `shared_memory_per_block`, `device_name`, `peak_flops_per_second` | Device properties |
| `get_rng_state`, `set_rng_state`, `rng_version`, `manual_seed_all`, `fork_rng_devices` | Random state |
| `create_stream`, `current_stream`, `stream_context`, `create_event`, `device_guard`, `synchronize`, `empty_cache`, `set_device`, `sync_debug_mode` | Execution control |

The base class implements all of these generically, so an implementation
overrides only what differs; `CPUAccelerator`, `MPSAccelerator`, and
`CUDAAccelerator` are short for that reason.

An attention backend is the other half: name it in `AttentionBackendName` (the
configuration schema) and register the class next to its definition with
`register_backend`; its `assert_supported` states what it needs.

Registering an accelerator is not the same as supporting one. Hand-written
kernels are split by target device (`lobotomy.modeling.kernels.cuda`,
`lobotomy.modeling.kernels.npu`), so porting kernels is separate work.

## Ascend NPUs

Ascend devices run through `torch_npu` (the `ascend` extra on `runtime`). Two
constraints make the setup less obvious than it looks:

- The Torch build must be the CPU one. The CUDA build registers allocator
  settings that `torch_npu` registers again, and the interpreter aborts on
  import.
- `torch_npu` accepts exactly one Torch release, so pin both to matching versions
  and install them before anything can re-resolve Torch. `uv sync` installs the
  default Torch build from the lock, which is why these steps use `uv pip` and
  leave Torch alone.

```bash
uv pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install "torch-npu==2.14.0"

# Third-party dependencies of the workspace packages.
uv pip install cached-path dataclass-extensions pyyaml rich transformers safetensors \
    huggingface_hub tqdm bettermap importlib_resources requests urllib3 click packaging \
    tokenizers 'filelock<4' pytest pytest-xdist
# In-loop evaluation and W&B logging:
uv pip install torchmetrics 'datasets>=5.1.0' wandb
uv pip install "prejac @ git+https://cgit.allura.moe/git/fizz/prejac.git@0abaead908680ba34e28dc3262ab71b225dda949"

# The workspace packages, without letting their torch>=2.6 requirement pick a
# different build. Each path needs its own -e: one -e with several paths
# installs the rest as copies.
for p in libs/utils libs/io libs/config libs/runtime libs/modeling libs/data libs/eval \
         libs/train libs/cli libs/experiments apps/pretrain apps/tokenize apps/hf \
         apps/preference apps/embedding apps/rl; do
  uv pip install --no-deps -e "$p"
done

# Every shell that runs Python needs the CANN environment.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

Check the versions agree with `uv pip show torch-npu`, which declares the Torch
release it was built against. Then check the device:

```bash
python -m pytest libs/modeling/tests/nn/attention/npu_test.py -m npu
python -m pytest libs/train/tests/train_module/transformer/npu_graph_test.py -m npu
```

What runs: the device is selected automatically (`get_default_device()` returns
`npu`), `hccl` is the distributed backend, autocast is in `bfloat16`, and
`npu_fusion` is the default attention backend. `npu_fusion` attends within a
packed batch of documents, which the portable backend refuses. With recent
torch-npu builds that support sink gradients it passes learned sinks as FP32
logits for BF16, 2,048-token causal or 128-window attention with head width 128
and zero dropout; other sink configurations and KV caching use the portable
backend. With packed documents and learned sinks it runs once per document.

The pretrainer needs no NPU-specific flags. Packed documents are the case to
check first, because the portable backend refuses them. The speed monitor still
reports tokens per second without a peak FLOPS figure for an NPU, since
published figures describe a whole chip and a virtual partition shares it.

### Triton kernels

The optional hand-written Triton kernels need an Ascend build of Triton.
Importing `triton` alone does not establish that it can use the NPU. Check the
target selection Lobotomy uses with:

```bash
python - <<'PY'
import torch_npu
from triton.runtime import driver
from lobotomy.modeling.kernels._triton import has_npu_triton

print(driver.active.get_current_target())
assert has_npu_triton(), "Expected the Ascend Triton backend"
PY
```

The direct driver call exposes initialization errors that would otherwise
silently select fallback implementations. On 910B3, `triton-ascend` 3.6.0.post2
worked with Torch and `torch-npu` 2.14.0 on CANN 9.1.0 and 9.2.0. If the driver
fails to build `npu_utils.cpp` with a C++20 error, check the compiler selected
by `CC`; GCC 13 worked where the default GCC 9 could not build the Torch
headers.

### FlashAttention for Ascend

To use [FlashAttention for Ascend](https://github.com/MinghuasLab/flash-attention-npu)
on a 910B/C, install a build matching your CANN, PyTorch, and torch-npu
versions. For source builds set `FLASH_ATTN_BUILD_NPU=910` and:

| Training option | Build setting | Attention dropout |
| --- | --- | --- |
| `--model.block.sequence_mixer.backend=flash_npu` | `FLASH_ATTN_BUILD_VERSION=v2` | Supported |
| `--model.block.sequence_mixer.backend=flash_npu_3` | `FLASH_ATTN_BUILD_VERSION=v3` | Must be zero |

Both support FP16 and BF16, sliding windows, and packed documents; neither
supports KV caching or learned attention sinks here. If the requested extension
cannot load, backend selection warns and falls back to the device default (check
`Using attention backend` in the log).

### Graph replay

On one NPU or with DDP, graph replay reduces CPU dispatch work by recording the
compiled dense transformer blocks and reusing them across microbatches. It is
off by default. For a dropout-free dense model:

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

Keep the microbatch shape constant. Replay requires BF16 residuals and does not
support packed inputs, activation checkpointing, autocast, FP8, Engram, or MTP.
The first token-phase forward warms up and captures the blocks (look for
`Captured ... Ascend blocks for residual shape ...` in the log before measuring
throughput). Patch phase, evaluation, embeddings, loss, gradient sync, and the
optimizer stay outside replay. Checkpoints store model parameters, not the
graph, and each new process captures its own graph.

Model compilation otherwise uses Ascend Inductor's DVM backend by default
(tested with Torch and `torch-npu` 2.14 on a 910B3); when compilation is
requested `NPUAccelerator` sets `TORCHINDUCTOR_NPU_BACKEND=dvm` and
`TORCHNPU_PRECOMPILE_THREADS=1` unless already set. Use
`--train_module.compile_mode=default` or `--train_module.compile_model=false`
for eager training. Fixed-length `npu_fusion` attention compiles; packed
attention runs outside the compiled graph because document boundaries vary.

### Optional: jemalloc on Linux

If CPU allocation overhead limits throughput, try jemalloc for the trainer and
its workers (`sudo apt install libjemalloc2` on Debian/Ubuntu):

```bash
LD_PRELOAD="libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}" lobotomy-fizz-pretrain ...
```

This changes host allocation, not device allocation. One eight-device 910B3 DDP
run without graph replay gained about 12% aggregate throughput. Compare
steady-state throughput with and without the prefix on your workload.
