# lobotomy

A PyTorch library for language-model training and experimentation, derived from
OLMo-core. It includes transformer models, data pipelines, distributed training,
evaluation, and checkpoint tools under the `lobotomy` Python namespace.

The Fizz pretrainer provides an end-to-end training workflow with configurable
model architectures, optimizers, data mixtures, and single-device, DDP, or FSDP
execution. Experiments include looped transformers, attention residuals,
multi-token prediction, Engram memory, and patch pretraining.

## Setup

Requires Python 3.12 or newer and `uv`. From the repository root:

```bash
uv sync
```

This installs all workspace packages in editable mode, along with the
development dependencies. Optional integrations are declared on individual
packages. For example, install Hugging Face dataset tooling and W&B support for the
pretrainer with:

```bash
uv sync --package pretrain --extra hf --extra wandb
```

Other extras include `eval` and `comet` on `cli` and `pretrain` (and `hf`, `wandb`
on `experiments`), `ascend` on `runtime`, and `fa4`, `fla`, and `torchao`
on `modeling`. Install the dependencies required by your chosen attention backend
and training configuration; the base installation does not include every backend.

### Upgrading an existing environment

Older builds used `hatch-una` to bundle internal dependencies into multiple
packages. This could mix an editable CLI with stale modeling/data code copied
into `site-packages`. Packages now declare normal dependencies and ship only their
own namespace directory; `uv sync` installs workspace members in editable mode.

After updating the checkout, stop running training/tokenization processes and run
this once from the repository root:

```bash
uv pip uninstall cli tokenize config data eval io modeling runtime train utils experiments pretrain
uv sync --locked --inexact
```

Uninstall the old workspace packages together before reinstalling so their
shared file records cannot delete or shadow another package's files. The uninstall
targets only workspace packages; `--inexact` retains extra installed packages, while
sync still enforces locked dependency versions. Checkpoints and datasets are
unaffected. Keep any optional extras you normally specify when syncing. Remove the earlier `PYTHONPATH` workaround and restart Python processes
or notebook kernels; already-imported modules stay in memory until restarted.
Future source updates require no manual path overrides.

### Building packages

```bash
uv build --all-packages --wheel
```

Each wheel contains only its own `lobotomy.<package>` files and retains its
internal dependencies in package metadata. For deployment outside the workspace,
provide the required workspace wheels together, for example with
`uv pip install dist/*.whl`. A single application wheel no longer bundles all
internal library code. Source distributions can also be built and rebuilt outside
the workspace with standard Hatchling.

## Training

Inspect the available options and resolve a configuration before training:

```bash
uv run lobotomy-fizz-pretrain --help
uv run lobotomy-fizz-pretrain \
  --recipe.model_shape=10m-v3 \
  --trainer.save_folder=./checkpoints \
  --dry-run
```

`--dry-run` prints the resolved configuration and parameter counts without
loading data, allocating the model, or initializing distributed training.
Settings use `--section.field=value`, with explicit `true` and `false` values
for booleans.

Before starting a run, configure the tokenized data source, attention backend,
batch sizes, and evaluation settings for your environment. The
[training guide](apps/pretrain/lobotomy/pretrain/README.md)
covers data preparation, model presets, optimizers, distributed launches,
checkpoint loading, and experimental features.

For streaming tokenization of Hugging Face datasets:

```bash
uv run lobotomy-fizz-tokenize --help
```

See the [tokenization guide](apps/pretrain/lobotomy/pretrain/README.md#streaming-tokenizer)
for a complete example. Both commands are also available as Python modules:
`lobotomy.pretrain.pretrain` and
`lobotomy.tokenize.tokenize_hf_stream`.

## Repository layout

| Directory | Python namespace | Contents |
| --- | --- | --- |
| [`libs/utils`](libs/utils) | `lobotomy.utils` | Dependency-free shared primitives: base exceptions and environment errors |
| [`libs/io`](libs/io) | `lobotomy.io` | Local and remote file operations, storage backends, and filesystem caching |
| [`libs/config`](libs/config) | `lobotomy.config` | Configuration dataclasses, enums, registries, errors, and dotted command-line overrides |
| [`libs/runtime`](libs/runtime) | `lobotomy.runtime` | Accelerator capabilities, devices, tensors, distributed helpers, RNG state, logging, and environment setup |
| [`libs/modeling`](libs/modeling) | `lobotomy.modeling` | Model layers, attention backends, generation, distributed primitives, and tokenizers |
| [`libs/data`](libs/data) | `lobotomy.data` | Datasets, data loaders, packing, and data mixtures |
| [`libs/eval`](libs/eval) | `lobotomy.eval` | In-loop evaluation tasks, metrics, tokenizers, and bundled datasets |
| [`libs/train`](libs/train) | `lobotomy.train` | Training modules, optimizers, and learning-rate schedules |
| [`libs/cli`](libs/cli) | `lobotomy.cli` | Trainer, callbacks, evaluation, and checkpoint tools |
| [`libs/experiments`](libs/experiments) | `lobotomy.experiments` | Experimental architectures and trainers: RL/OPD, benchmarks, and Engram memory |
| [`apps/tokenize`](apps/tokenize) | `lobotomy.tokenize` | Streaming Hugging Face dataset tokenization and shard publication |
| [`apps/pretrain`](apps/pretrain) | `lobotomy.pretrain` | The Fizz pretraining application |
| [`apps/hf`](apps/hf) | `lobotomy.hf` | Hugging Face checkpoint import/export, merging, and Hub upload (`lobotomy-export-hf`) |
| [`apps/preference`](apps/preference) | `lobotomy.preference` | Offline preference optimization: DPO, IPO, SimPO, and ORPO (`lobotomy-train-preference`) |
| [`tools/`](tools) | not a package | Repository scripts. `tools/run_tests.py` runs every suite in its own process |

`utils`, `io`, and `config` form the dependency base. `runtime` adds execution-time
primitives on top of `config`, including `lobotomy.runtime.testing`, the multi-process
harness that distributed tests in every package share. `modeling` depends on all four.
`data` depends on
`modeling`; `train` depends on both; `cli` adds the trainer and callbacks on top. `experiments`
depends on `cli` (experimental architectures and trainers, plus benchmarks and debug
scripts); `pretrain` is the application that brings everything together.

### Adding an accelerator

`lobotomy.runtime.accelerator` is the one place the workspace asks what a device can do.
Code above it queries capabilities instead of comparing `torch.device.type`, so a device
type that nothing has registered still resolves to an `Accelerator`, still runs eager
PyTorch, and reports every optional feature as unavailable.

A device Torch already knows, meaning `torch.get_device_module("<type>")` returns a
module, runs without any new code. Registering an `Accelerator` adds the knowledge that
cannot be probed:

| Member | What it answers |
| --- | --- |
| `device_type` | The `torch.device.type` string this implementation serves, which is the registry key |
| `dist_backend` | The default `torch.distributed` backend |
| `supports_compile`, `supports_graph_capture`, `supports_streams`, `supports_sync_debug`, `supports_triton_kernels`, `supports_reduced_precision`, `supports_flex_attention`, `supports_compiled_attention_lse` | Which optional paths may run here |
| `is_available`, `default_device`, `device_count` | What exists and what to use |
| `memory_stats`, `allocation_counters`, `reset_peak_memory_stats` | Memory reporting |
| `compute_capability`, `has_compute_capability`, `shared_memory_per_block`, `device_name`, `peak_flops_per_second` | Device properties |
| `get_rng_state`, `set_rng_state`, `rng_version`, `manual_seed_all`, `fork_rng_devices` | Random state |
| `create_stream`, `current_stream`, `stream_context`, `create_event`, `device_guard`, `synchronize`, `empty_cache`, `set_device`, `sync_debug_mode` | Execution control |

The base class implements every one of those generically, so an implementation overrides
only what differs. `CPUAccelerator`, `MPSAccelerator` and `CUDAAccelerator` are short for
that reason, and the CUDA one is the reference for a device that has kernels.

An attention backend is the other half. Name it in `AttentionBackendName`, which is the
configuration schema, and register the class next to its definition with
`register_backend`; its `assert_supported` is where it states what it needs.

Registering an accelerator is not the same as supporting one. The hand-written kernels are
split by the accelerator they are written for: `lobotomy.modeling.kernels.cuda` holds the
CUDA ones (as do the flash-attention backends) and `lobotomy.modeling.kernels.npu` holds the
Ascend ones. Porting a kernel to another accelerator is separate work that the accelerator
layer makes visible rather than performs.

#### Ascend NPUs

Ascend devices are supported through `torch_npu`, which is the `ascend` extra on
`runtime`. Two things make the setup less obvious than it looks:

- The Torch build must be the CPU one. The CUDA build registers allocator settings that
  `torch_npu` registers again, and the interpreter aborts during import.
- `torch_npu` accepts exactly one Torch release, so pin both to the versions that match
  and install them before anything that might re-resolve Torch. `uv sync` installs the
  default Torch build from the lock (and resolves the optional git dependencies), which is
  why the steps below use `uv pip` and leave Torch alone.

```bash
uv pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install "torch-npu==2.14.0"

# The third-party dependencies the workspace packages declare.
uv pip install cached-path dataclass-extensions pyyaml rich transformers safetensors \
    huggingface_hub tqdm bettermap importlib_resources requests urllib3 click packaging \
    tokenizers 'filelock<4' pytest pytest-xdist
# For in-loop evaluation and W&B logging, respectively:
uv pip install torchmetrics 'datasets>=5.1.0' wandb
uv pip install "prejac @ git+https://cgit.allura.moe/git/fizz/prejac.git@0abaead908680ba34e28dc3262ab71b225dda949"

# The workspace packages, without letting their torch>=2.6 requirement pick a different
# build. Each path needs its own -e: one -e followed by several paths installs the rest
# as copies, so edits to the checkout stop taking effect.
for p in libs/utils libs/io libs/config libs/runtime libs/modeling libs/data libs/eval \
         libs/train libs/cli libs/experiments apps/pretrain apps/tokenize apps/hf \
         apps/preference apps/embedding apps/rl; do
  uv pip install --no-deps -e "$p"
done

# Every shell that runs Python needs the CANN environment.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

Check the versions agree with `uv pip show torch-npu`, which declares the Torch release it
was built against. Then check the device with:

```bash
python -m pytest libs/modeling/tests/nn/attention/npu_test.py -m npu
python -m pytest libs/train/tests/train_module/transformer/npu_graph_test.py -m npu
```

What runs: the device is selected automatically (`get_default_device()` returns `npu`),
`hccl` is the distributed backend, autocast is in `bfloat16`, and the fused attention
backend `npu_fusion` is the default there. It is the backend that attends within a packed
batch of documents, which the portable one refuses; those two are checked against each
other in the test above. With a recent torch-npu that supports sink gradients,
`npu_fusion` passes learned sinks as FP32 logits for BF16, 2,048-token causal or 128-window
attention with head width 128 and zero dropout. Other sink configurations and KV caching use
the portable backend. With packed documents and learned sinks it runs once per document.

Model compilation uses Ascend Inductor's DVM backend by default (tested with Torch and
`torch-npu` 2.14 on an Ascend 910B3). When compilation is requested, `NPUAccelerator`
sets two process-wide environment defaults: `TORCHINDUCTOR_NPU_BACKEND=dvm` and
`TORCHNPU_PRECOMPILE_THREADS=1`. It leaves existing values alone. Use
`--train_module.compile_mode=default` or set `--train_module.compile_model=false` for
eager training. Fixed-length `npu_fusion` attention can be compiled; packed attention
runs outside the compiled graph because document boundaries vary between batches.
Compilation and graph replay are separate options. For fixed-shape BF16 training on one
NPU or with DDP, see [Ascend graph replay](apps/pretrain/lobotomy/pretrain/README.md#ascend-graph-replay).

The optional hand-written Triton kernels need an Ascend build of Triton. Importing
`triton` alone does not establish that it can use the NPU. To check the same target
selection that Lobotomy uses, run this in the training environment:

```bash
python - <<'PY'
import torch_npu
from triton.runtime import driver
from lobotomy.modeling.kernels._triton import has_npu_triton

print(driver.active.get_current_target())
assert has_npu_triton(), "Expected the Ascend Triton backend"
PY
```

The direct driver call exposes initialization errors that would otherwise select fallback
implementations. On 910B3 we used `triton-ascend` 3.6.0.post2 with Torch and `torch-npu`
2.14.0 on CANN 9.1.0 and 9.2.0. If the driver fails to build `npu_utils.cpp` with a C++20
error, check the compiler selected by `CC` and its standard library. GCC 13 worked on a
host where the default GCC 9 could not build the Torch headers.

The speed monitor can still report tokens per second when it has no peak FLOPS figure
for an NPU. Published figures describe a whole chip, and a virtual partition shares it.

#### Optional: jemalloc on Linux

If CPU allocation overhead limits training throughput, try jemalloc for the trainer and
its workers. On Debian or Ubuntu, install `libjemalloc2` with `sudo apt install libjemalloc2`.
If you already have a local build, use the absolute path to `libjemalloc.so.2` instead of
its name below. Prefix your usual `lobotomy-fizz-pretrain` or `torchrun` command:

```bash
LD_PRELOAD="libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}" lobotomy-fizz-pretrain ...
```

This changes host memory allocation, not device memory allocation. In one eight-device
Ascend 910B3 DDP run **without graph replay**, aggregate throughput rose from 158,410 to
177,599 tokens/s (+12%) over 100 steps per configuration. Compare steady-state throughput
with and without the prefix on your workload. We left `PYTHONMALLOC` unchanged.

#### Pretraining on an NPU

The pretrainer needs no NPU-specific flags. Packed documents are the case the fused
backend exists for, and the case to check first, because the portable backend refuses
them:

```bash
lobotomy-fizz-pretrain \
  --recipe.model_shape=10m-v3 \
  --recipe.data.paths='["/shards/*.npy"]' \
  --recipe.data.mode=pack \
  --recipe.eval.ppl=false \
  --trainer.callbacks.wandb.enabled=false \
  --trainer.save_folder=/checkpoints/10m-v3 \
  --dataset.sequence_length=512 \
  --data_loader.global_batch_size=16384 \
  --train_module.rank_microbatch_size=2048 \
  --trainer.max_duration.value=400 \
  --trainer.max_duration.unit=steps
```

`--recipe.model_shape` must name a shape that `lobotomy.pretrain.models.MODEL_SHAPES`
defines; `--dry-run` prints the resolved configuration and parameter counts before
anything is allocated. W&B is enabled by default and requires `WANDB_API_KEY`, so a first
run on a new host sets `trainer.callbacks.wandb.enabled=false`.

A training shard is a headerless array of token IDs, not an `.npy`-formatted file, even
though its name ends in `.npy`: the loader memory-maps it from byte zero and divides the
file size by the item size to find its length. `numpy.save` prepends a header, which the
loader then reads as tokens, so write shards with `tobytes()` or through
`lobotomy.data.utils.write_array_to_disk`.

## Import path changes

In-loop evaluation now lives in `libs/eval`. Replace `olmo_eval` imports with
`lobotomy.eval`; the CLI `eval` extra uses this workspace package. The imported
source, bundled data, and provenance are documented in [the eval guide](libs/eval/README.md).

`lobotomy.config` and `lobotomy.runtime` were extracted out of `lobotomy.modeling`.
The old import paths were removed rather than re-exported, so existing code has to
be updated. Mapping for the moved APIs:

| Old | New |
| --- | --- |
| `lobotomy.modeling.config.Config` | `lobotomy.config.Config` |
| `lobotomy.modeling.config.StrEnum` | `lobotomy.config.StrEnum` |
| `lobotomy.modeling.config.Registrable` | `lobotomy.config.Registrable` |
| `lobotomy.modeling.config.UNSET` | `lobotomy.config.UNSET` |
| `lobotomy.modeling.config.DType` | `lobotomy.runtime.dtypes.DType` |
| `lobotomy.modeling.exceptions.OLMoConfigurationError` | `lobotomy.config.exceptions.OLMoConfigurationError` |
| `lobotomy.modeling.exceptions.OLMoCLIError` | `lobotomy.runtime.exceptions.OLMoCLIError` |
| `lobotomy.modeling.exceptions.OLMoThreadError` | `lobotomy.runtime.exceptions.OLMoThreadError` |
| `lobotomy.modeling.distributed.utils.*` | `lobotomy.runtime.distributed.*` |
| `lobotomy.modeling.utils.apply_to_tensors`, `move_to_device`, `mark_dynamic`, `get_element_size` | `lobotomy.runtime.tensor.*` |
| `lobotomy.modeling.utils.get_default_device`, `has_compute_capability` | `lobotomy.runtime.device.*` |
| `lobotomy.modeling.utils.gc_cuda` | `lobotomy.runtime.device.release_memory` |
| `lobotomy.modeling.utils.cuda_sync_debug_mode` | `lobotomy.runtime.device.sync_debug_mode` |
| `lobotomy.modeling.utils.get_default_thread_count`, `wait_for`, `threaded_generator` | `lobotomy.runtime.concurrency.*` |
| `lobotomy.modeling.utils.set_env_var`, `set_env_variables`, `filter_warnings`, `prepare_cli_environment` | `lobotomy.runtime.environment.*` |
| `lobotomy.modeling.utils.LogFilterType`, `setup_logging`, `log_extra_field`, `excepthook`, `install_excepthook`, `log_or_print`, `log_once`, `warn_once`, `format_float`, `format_int`, `format_timedelta` | `lobotomy.runtime.logging.*` |
| `lobotomy.modeling.utils.seed_all`, `EnvRngStates` | `lobotomy.runtime.random.*` |

The following stay in `lobotomy.modeling.utils` because they are modeling
concerns: `generate_uuid`, `roundrobin`, `powers_of_2`, `capped_powers_of_2`,
`flatten_dict`, `ensure_multiple_of`, and `record_flops`.

This is an intentional compatibility break. Saved configuration that names the old
class paths through `_CLASS_`, and pickled objects referencing moved symbols, are not
guaranteed to load. Newly written configuration and state use the canonical new
paths; no automatic fallback resolution is performed.

### Upstream `olmo_core` compatibility is deprecated

Checkpoints and configuration written by upstream `olmo_core` receive best-effort support
only. `lobotomy.cli.scripts.migrate_core_checkpoint` still applies the field renames it
knows (`attention` to `sequence_mixer`, `use_flash` to `backend`, scheduler field names,
and so on), and it emits a `DeprecationWarning` whenever a config still names an
`olmo_core.*` class through `_CLASS_`. Those class paths are not rewritten: the named
classes have to be importable, or the config has to be migrated explicitly, as
`lobotomy.cli.standalone.migrate_checkpoint_config` does for the fine-tuning trainers. New
upstream layouts will not be supported. Migrate existing checkpoints now.

## Tests

Run the whole workspace with one command:

```bash
uv run python tools/run_tests.py
```

That runs the default fast lane: it starts a separate pytest process per package and
excludes the `gpu`, `slow`, and `network` markers, so it needs no device, no credentials,
and no optional dependencies beyond the base install. Useful options:

```bash
uv run python tools/run_tests.py --list                 # show the suites it would run
uv run python tools/run_tests.py --suite modeling       # only suites whose path matches
uv run python tools/run_tests.py -m "not slow"          # include GPU and network tests
uv run python tools/run_tests.py -n 4 --empty-cache     # 4 xdist workers per suite
uv run python tools/run_tests.py -x                     # stop at the first failing suite
uv run python tools/run_tests.py -- --lf                # after '--', args go to pytest
```

A process per package is required, not a preference. Most suites declare a
`tests/__init__.py`, so they all claim the Python module name `tests` and cannot be
collected into one session. Fresh processes also release the memory
these tests consume, and keep a fault in one native kernel from ending the whole run.

The suites are small enough to run directly when you are working on one package:

```bash
uv run pytest libs/modeling/tests -m "not gpu and not slow and not network"
```

### Linting and type checking

One entry point runs the formatter, the linter, and the type checker over the whole
workspace:

```bash
uv run python tools/lint.py          # report
uv run python tools/lint.py --fix    # apply the formatter and ruff's safe fixes
```

`ruff` selects every rule family (`select = ["ALL"]`). The exceptions in
`[tool.ruff.lint].ignore` are conventions this workspace does not adopt (docstrings on
every symbol, annotations on every argument, copyright headers) or rules that conflict
with the formatter or with the package layout; each one is commented where it is declared.
Per-file ignores cover test fixtures, standalone scripts, and Triton kernel signatures.

Pyrefly reads `pyrefly.toml` at the repository root and checks the same files. Optional
extras (`triton`, `fla`, `torchao`, `wandb`, `comet_ml`) are listed under
`ignore-missing-imports` because a base install does not contain them.

The tools can also be run directly:

```bash
uv run ruff format --check .
uv run ruff check .
uv run pyrefly check
```

Imports of other workspace packages (`lobotomy.*`) belong at the top of a module. Imports
of optional or slow third-party packages (`datasets`, `transformers`, GPU kernels) stay
local to the function that needs them, so importing a package does not require every extra;
`PLC0415` is disabled for that reason.

### Markers

| Marker | Meaning |
| --- | --- |
| `gpu` | Requires a GPU device. Covers Apple MPS as well as CUDA, so `-m "not gpu"` is a CPU-only lane on any machine. |
| `npu` | Requires an Ascend NPU. Also marked `gpu`, so the CPU lane skips it, and `-m npu` runs only the Ascend tests. |
| `slow` | Full evaluation metric integration tests. |
| `network` | Reaches S3, GCS, or Hugging Face and needs credentials. Applied automatically to any test using a cloud fixture (`s3_checkpoint_dir`, `gcs_checkpoint_dir`, `hf_checkpoint_dir`, and the bucket-name fixtures); mark a test by hand when it fetches a URL directly. |
| `cpu_intensive` | Sustained CPU work: Inductor/Triton code generation or autotuning, package builds, or one spawned torch process per distributed rank. |
| `gpu_intensive` | Substantial device work: kernel autotuning, CUDA graph capture, or training a full-size model on device. Distinct from `gpu`, which only says a device is required. |
| `memory_intensive` | Peak allocations near a gigabyte or more: full-size model builds, large logits tensors, or several concurrent torch processes. |
| `storage_intensive` | Writes hundreds of megabytes or more to temporary storage: model checkpoints, dataset or checkpoint downloads, or package builds. |

The four intensity markers are estimates for planning runs, not measurements, and they
are orthogonal to the capability markers: a test can require a GPU (`gpu`) without
loading it, or run on CPU and still exhaust memory. The criteria used to apply them:

- `cpu_intensive`: the test deliberately compiles with a code-generating backend
  (Inductor, `max-autotune`, Triton, CuTe), builds packages, or spawns distributed
  workers. Each worker is a full torch process, so CPU and memory scale with the world
  size even when the per-rank compute is tiny. Tracing-only backends (`eager`,
  `aot_eager`, compile counters) do not qualify.
- `gpu_intensive`: the device does substantial work (autotuning, graph capture, or
  training a large model), not merely hosting ranks or running small kernels.
- `memory_intensive`: a single test allocates on the order of a gigabyte, whether in
  one process (a 271M-parameter fp32 model, 50k-vocabulary logits) or across several
  spawned ranks.
- `storage_intensive`: a single test writes on the order of hundreds of megabytes to
  `tmp_path` or a download cache.

To run a light lane that also skips heavy CPU, memory, and disk work:

```bash
uv run python tools/run_tests.py -m "not gpu and not slow and not network and not cpu_intensive and not memory_intensive and not storage_intensive"
```

Tests for an attention backend that is not installed are skipped by their own `skipif`
condition, independently of these markers, so a base install still runs every torch-backend
test.

### Memory and disk

`libs/modeling/tests` collects about 2,500 cases, most of them parametrized over device,
dtype, backend, and model features; the `gpu` marker deselects roughly two thirds of them.
Per test the cases are small, but a single long-lived process never gives the memory back,
which is what exhausts a laptop. `tools/run_tests.py` avoids that by using one process per
suite, and `--empty-cache` additionally asks the caching allocator to return freed blocks
after each test.

Disk is a harder limit than memory. The checkpoint and conversion suites write real model
files under `tmp_path`, and pytest keeps the three most recent runs, so a full run wants
several gigabytes free. `tools/run_tests.py` checks and refuses to start otherwise, since
running out of space fails tests in ways that look like code bugs. To reclaim scratch:

```bash
rm -rf "${TMPDIR:-/tmp}/pytest-of-$USER"
```

Depending on the suite, tests may also require optional dependencies or distributed
execution.

### Embedding training

Train a native lobotomy transformer checkpoint on query/document pairs from
[Nomic's unsupervised dataset](https://huggingface.co/datasets/nomic-ai/nomic-embed-unsupervised-data):

```sh
uv run --package embedding lobotomy-train-embeddings CHECKPOINT_DIR OUTPUT_DIR
```

The corpus is downloaded once to `$XDG_CACHE_HOME/lobotomy/embeddings` (or
`~/.cache/lobotomy/embeddings`), outside `OUTPUT_DIR`, and reused by every later
run regardless of which output directory it writes to. Use `--work-dir PATH` to
put it somewhere else, such as a larger disk. The unsupervised corpus is about
243 GiB across 981 parquet files, so keep it where you have room and do not delete
it between runs. The corpus sits in `PATH/unsupervised` or `PATH/supervised`, and
the held-out evaluation data in `PATH/sts` and `PATH/nanobeir`. Downloads use 16
parallel workers by default; change this with `--download-workers`.

Training streams those parquet files directly and never converts them into the
Arrow format. The conversion that `datasets` performs by default copies the whole
corpus into a cache directory, which for this dataset takes longer than a day of
training and doubles the disk it occupies. Startup therefore costs a short check
that the downloaded files are current, and the held-out evaluation data is cached
in the same work directory. Set `HF_HUB_OFFLINE=1` to skip even that check when the
corpus is already present.

By default, training reads every split once and runs until exhaustion; use
`--split reddit_title_body` to select a split or `--steps 1000` to limit the run.
At each optimizer update the trainer chooses uniformly among the source splits
that still have data. Every microbatch in that update comes from that split,
including when gradient accumulation is enabled. Splits are read until
exhausted; no source is restarted. Smaller splits can run out earlier, leaving
only larger splits near the end. `--seed` controls both source selection
and each split's shuffle. `--shuffle-buffer` is divided across the selected splits
(with at least one row per split), bounding the total shuffle buffer approximately.
Progress uses published split row counts to estimate total steps; filtering invalid
pairs can reduce the actual total. The final batch from each split is trained if it
contains at least two pairs; a lone final pair is skipped because both objectives
need an in-batch negative.

To train on [Nomic's supervised dataset](https://huggingface.co/datasets/nomic-ai/nomic-embed-supervised-data), select it explicitly:

```sh
uv run --package embedding lobotomy-train-embeddings CHECKPOINT_DIR OUTPUT_DIR \
  --dataset supervised --hard-negatives 1
```

The trainer samples up to one hard negative per query by default; change that
with `--hard-negatives` (use `all` for every valid negative, or `0` for in-batch
negatives only). Sampling is
seeded by `--seed`. All positive documents and sampled hard negatives in a
microbatch are candidates for each query; only the query's paired document is
labeled positive. Rows with fewer valid hard negatives contribute those available.
Each additional negative requires another encoded document and increases memory
use; `all` can use very large amounts of memory because all negatives are encoded
with gradients in each microbatch. Adjust the microbatch size for your device. The dataset defaults to
`unsupervised`, and `--split`, accumulation, and checkpointing work in both modes.

Microbatch sequence lengths are padded up to a multiple of 64 by default,
capped at `--max-length`. This limits the number of allocation shapes for
variable-length data, at the cost of extra padding and computation. Use
`--pad-to-multiple-of 1` to disable rounding or select a different multiple.

Use `--gradient-accumulation-steps 4` to accumulate four microbatches before
an optimizer update. `--batch-size` is the number of pairs per microbatch, so
this example processes up to four times that many pairs per update. Negatives
remain within each microbatch; accumulation does not enlarge the negative pool. Partial accumulation groups are weighted by pair count and still
produce an update. `--steps`, the estimated total, metrics, and checkpoint
intervals all count optimizer updates.

The checkpoint must contain `config.json` and `model_and_optim`, including the
original tokenizer configuration. The trainer appends EOS after truncation and
pools its final hidden state after the language model head's normalization. It
normalizes the embedding, divides query-to-document cosine similarity by
`--temperature`, and trains with FlatNCE by default. FlatNCE
([Chen et al., 2021](https://arxiv.org/abs/2107.01152)) is InfoNCE with the
positive sample left out of the normalizing sum. InfoNCE's gradient shrinks toward
zero once its batch estimate saturates at `log K`, where `K` counts the positive
and its negatives; FlatNCE does not have that ceiling, so small batches keep
producing a useful gradient. Pass `--loss infonce` for the standard cross-entropy
objective. Both objectives score the same candidates, so nothing else about the
run changes. The saved native checkpoint retains the language model head; use the
same EOS pooling and normalization for embedding inference. This trainer runs on
one device and saves model weights, not optimizer or data stream state. Use
`--help` for training options.

`--svr-weight W` adds singular value regularization
([Li et al., 2026](https://aclanthology.org/2026.emnlp-main.682/)) on top of either
contrastive objective. Each microbatch's embeddings, both sides of every pair and no
hard negatives, form a matrix with unit-norm rows, whose singular values are hinged
up to a floor: `m = sqrt(b (1 - a) / N)` for `b` rows and `N` regularized
directions. Because the rows are normalized the squared singular values sum to `b`,
so the spectrum can only be redistributed, never grown, and values already above the
floor are untouched. That makes it a floor against spectral concentration rather
than a pressure to enlarge the space. `--svr-leakage a` is the share of spectral
mass allowed to stay concentrated and `--svr-directions N` is how many directions
the floor covers, or the whole embedding width when left at zero. The paper's best
setting is `a = 0`, `N = 384`, `W = 80`, with a large weight on purpose: the
regularizer is meant to carry real optimization signal, not just nudge.

The regime matters. The paper computes the spectrum over an accumulated batch of
1,024 pairs against 768-dimensional embeddings, so `b > d` and the floor sits well
below the spectrum. With a microbatch smaller than your embedding width only
`min(b, d)` singular values exist, the whole-width margin lands below all of them and
the term does nothing; the trainer warns when that combination is configured. In
that regime use `--svr-directions` at most equal to the number of rows, in practice
a little less so the batch can still hold similarity structure, and `--svr-leakage`
above zero so dominant directions stay available for it. `train/effective
dimensionality` reports how many directions the batch spectrum actually spreads
over, which is the quantity the term is trying to raise, and `train/SVR loss` is the
weighted contribution. The term is off by default and costs nothing when off.

The learning rate is constant by default. `--lr-schedule cosine` instead warms up
linearly over `--warmup-steps` and decays to zero across the step budget passed to
`--steps`, which is why the cosine schedule requires it. The horizon is that
budget, not the estimated length of the dataset, so set `--steps` to the number of
optimizer updates you intend to run rather than the number the data could supply:
a few thousand steps decays within the run, a million does not. Stopping before
the budget, for instance because the data runs out, leaves the rate mid-schedule.
Each run starts a fresh optimizer, so a run resumed from a checkpoint restarts the
schedule.

Execution settings can be overridden using the same `--model.field=value` syntax
as Fizz. For example, `--model.block.sequence_mixer.backend=torch` changes the
attention backend (the exact path depends on the checkpoint's block layout).
Overrides are applied to the checkpoint configuration before model construction
and saved in the output config. Weight-incompatible architecture changes will fail
when loading the checkpoint.

Use `--compile-model` and optionally `--compile-mode`, `--autocast bfloat16`, or
`--activation-checkpointing full` to control execution. Activation checkpointing
also supports `selected_blocks` with `--checkpoint-block-interval`, `selected_ops`,
and `budget` with `--activation-memory-budget` and compilation. Kernel support
and compilation depend on the device and installed dependencies. Fizz's distributed
trainer, optimizer and scheduler options are not used by this single-device app.

Training logs use the Fizz console and W&B callbacks. Console metrics are reported
on step 1 and every 10 steps by default (`--log-interval` changes the interval).
Each report holds the selected objective's loss, `train/ESS`,
`train/mean cosine similarity`, and `optim/total grad norm`. ESS is the effective
sample size of the negative weights: 1 when a query's negatives share the gradient
evenly, falling toward `1 / K` when a single negative dominates it and the update
becomes high variance. The gradient norm is the other half of that picture. A
saturated batch keeps reporting a falling loss while its gradient norm collapses,
and that collapse is the real reason to stop trusting the loss. Mean cosine
similarity is the anisotropy measure, averaged over the batch's distinct
embeddings: values near zero mean unrelated texts land in unrelated directions,
and a climb toward one means the space is collapsing into a narrow cone. That
collapse preserves pairwise ordering, which is what STS-B scores, while hurting
retrieval across a corpus, so read it next to `eval/nanoBEIR` rather than alone.

Pass `--eval-interval 500` to score the current weights on the STS-B test split
every 500 optimizer steps. The score is the Spearman correlation between the
cosine similarity of each pair's embeddings and the human similarity labels,
logged as `eval/STS-B spearman` on the interval steps and at any other step that
happens to be logged. The 1,379 pairs are downloaded once per `--work-dir` (into
`sts/`) and require no separate evaluation data. `--eval-batch-size` sets the
encoding batch and defaults to 32. Each evaluation is one forward pass over 2,758
short sentences, which does not touch the optimizer or the data stream, but pick
an interval that still leaves you several points across a run.

For retrieval, pass `--retrieval-interval 1000` to score
[NanoBEIR](https://huggingface.co/collections/zeta-alpha-ai/nanobeir) every 1,000
steps. NanoBEIR tasks are small BEIR subsets that ship their own corpus, queries,
and relevance judgements, so no held-out data is needed. The score is nDCG@10,
logged as `eval/nanoBEIR mean nDCG@10` and per task as
`eval/nanoBEIR TASK nDCG@10`. `--retrieval-tasks` takes a comma-separated list or
`all`, which is the default and covers 13 tasks. Cost grows with the selected
corpora: all of them encode about 57,000 texts per evaluation, and the trainer
logs that count at startup. Use a shorter task list or a longer interval when
that is too slow, because each evaluation runs inline and blocks training. The
retrieval and STS-B intervals are independent, and both use `--eval-batch-size`.
Small corpora make these scores easier than full BEIR ones, so read them as a
relative signal across checkpoints rather than as a benchmark figure.
To enable W&B and log every step:

```sh
uv run --package embedding --extra wandb lobotomy-train-embeddings CHECKPOINT_DIR OUTPUT_DIR \
  --wandb --wandb-project PROJECT --wandb-name RUN_NAME
```

On CUDA, logged metrics also include current and peak allocated and reserved
memory, inactive split memory, and cumulative allocator retries and OOMs. Peak
values cover the period since the previous metrics report. The same diagnostics
are logged if a CUDA out-of-memory exception occurs.

The W&B callback requires `WANDB_API_KEY`; `--wandb-entity` and `--wandb-group`
are also available. W&B logging is disabled unless `--wandb` is passed.

To save periodic model checkpoints, set an interval and an optional local or
remote destination. For example, to save every 1,000 steps to an HF bucket:

```sh
uv run --package embedding lobotomy-train-embeddings CHECKPOINT_DIR OUTPUT_DIR \
  --checkpoint-interval 1000 --checkpoint-dir hf://buckets/ORG/BUCKET/embeddings
```

Checkpoints are written synchronously to `step1000`, `step2000`, and so on.
Without `--checkpoint-dir`, they go under `OUTPUT_DIR/checkpoints`. The final
model is still saved to `OUTPUT_DIR`. Existing checkpoints are not overwritten.
Each checkpoint includes model weights and configuration; loading one starts a
new run with a fresh optimizer and data stream, rather than resuming training.

### Export embeddings

Export a native embedding checkpoint to a local Sentence Transformers model:

```sh
uv run --package embedding --extra export lobotomy-export-embeddings CHECKPOINT_DIR OUTPUT_DIR --max-length 512
```

The export uses the checkpoint tokenizer and the native Hugging Face converter,
then adds last-token pooling and L2 normalization. It preserves tokenizer EOS
handling when it matches training; otherwise it configures a fast tokenizer to
append EOS after truncation. Slow tokenizers that do not already match this
behavior cannot be exported. Set `--max-length` to the training sequence length
(the default is 512). Conversion validates the native-to-Hugging Face model by
default; `--no-validate` skips that check. `--overwrite` replaces an existing
output directory. For exports with custom model code, load with:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("OUTPUT_DIR", trust_remote_code=True)
embeddings = model.encode(["example text"])
```

### Preference training

Optimize a native lobotomy checkpoint on paired preference data:

```sh
uv run --package preference lobotomy-train-preference CHECKPOINT_DIR OUTPUT_DIR \
  --dataset HuggingFaceH4/ultrafeedback_binarized
```

Rows are read from a streaming Hugging Face dataset and tokenized when their batch is
built, so no tokenized copy of the corpus is written. A local dataset directory works
wherever a dataset name does. `--dataset-config` selects a configuration and `--split`
restricts the run to one split; by default training reads the dataset's `train` split,
or every split when there is no `train` split, choosing among them uniformly so uneven
splits are consumed at the same rate. A run that would train on the split it also
evaluates is refused, since that reports memorization as progress.

Each row is either an explicit prompt beside two completions, or an implicit prompt,
where the prompt is the opening turns the two completions share:

```python
{"prompt": [{"role": "user", "content": "What color is the sky?"}],
 "chosen": [{"role": "assistant", "content": "It is blue."}],
 "rejected": [{"role": "assistant", "content": "It is green."}]}

{"chosen": [{"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "It is blue."}],
 "rejected": [{"role": "user", "content": "What color is the sky?"},
              {"role": "assistant", "content": "It is green."}]}
```

Plain strings work too, with `prompt`/`chosen`/`rejected` becoming single messages.
An implicit prompt requires message lists, because a string carries no boundary between
the prompt and the completion. Rows that cannot be read as a pair are dropped and
counted rather than ending the run.

Likelihoods are measured with the model in evaluation mode, including when the
checkpoint was trained with dropout. Every objective here is a function of log
probabilities, and a stochastic forward pass would make the objective partly a function
of the dropout mask, with the policy scored stochastically against a deterministic
reference.

The response span comes from the checkpoint tokenizer's own chat template: the prompt is
rendered with a generation prompt, the conversation is rendered whole, and only the
tokens beyond what the two renders share are supervised. That includes the completion's
terminator, and it never counts a prompt token as a response token. Conversations longer
than `--max-length` lose prompt tokens from the left first, keeping one prompt token of
context, and then the tail of the completion.

By default the objectives that use log probabilities compare their **sums**, as their
papers do. Sums grow with completion length, so on data whose two completions differ in
length the margin partly measures length: a short rejected reply beats a long chosen one
on total likelihood while losing on every token, and one long pair outweighs the rest of
its batch. `--average-log-prob` compares per-token means instead, which puts every pair
on the same scale. SimPO and ORPO already average and are unaffected.

Reported margins come in two forms. `train/logprob margin` sums log probabilities, so it
scales with completion length and a fifteen-pair batch is dominated by its longest pair;
`train/per-token margin` divides each completion by its own length first, and is the one
to read as a trend. With `--average-log-prob` the two are the same number.

`--objective` selects `dpo` (default), `ipo`, `simpo`, `orpo`, or `apo_zero`. DPO, IPO,
and APO-zero compare the policy against a frozen reference model; SimPO and ORPO do not.
DPO and IPO act on the difference between the two completions' implicit rewards, while
APO-zero weights each completion on its own, by how close its own reward is to zero: it
corrects whichever completion the policy has not yet moved away from the reference, and
stops correcting one it has moved far. Because its weight shrinks as a reward moves away
from zero, a run whose rewards have drifted far from zero and whose loss sits at zero has
stopped rather than converged, and restarting with a lower learning rate is the fix.
SimPO and ORPO average over completion tokens, so
a longer completion does not earn a larger margin on its own. APO-zero's per-completion
weight is at most a quarter of DPO's, so it moves a policy more gently at the same
`--beta`. `--beta` sets the preference strength, `--simpo-margin` SimPO's target margin,
and `--orpo-weight` the weight of ORPO's odds-ratio term against its supervised term.

Every objective here pushes towards a margin and decays as it approaches one, so `--beta`
is a choice of where the run stops rather than only of how hard it starts. DPO, IPO, and
SimPO push until the margin reaches roughly `2 / beta`, `1 / (2 * beta)`, and
`simpo-margin / beta` respectively, in whatever units the objective works in. Where the
margin is measured per token those targets need a beta around 1; the default of 0.1 was
chosen for summed log probabilities of fifty-token completions, and per token it targets
20 nats, which nothing reaches. Nothing reaching the target is not neutral: the fastest
way to raise log probability per token is to repeat one token, so a run that never
approaches its target keeps going until the policy is doing that. Set `--beta` for the
margin the model can hold together on your data, not for the scale of the loss.

The reference model is a frozen copy of the starting checkpoint, kept on the same device,
so a run needs roughly twice the weight memory and one extra forward pass per
completion. `--reference-checkpoint` points the reference at a different checkpoint
instead. Scoring uses the language model's own per-token loss, so selecting the fused
linear loss implementation (`--model.lm_head.loss_implementation=fused_linear`, with
`liger-kernel` installed) avoids materializing vocabulary-sized logits.

By default a run makes one pass over the data. `--epochs N` makes N passes and reshuffles
between them, so a later pass is not an earlier one replayed. `--steps` still caps the run
at a maximum number of optimizer steps.

`--lr-schedule cosine` decays over the number of steps the run expects to take: `--steps`
when it is given, otherwise the dataset's published row counts times `--epochs`. That
estimate counts rows that collation will drop, so the data can run out before the decay
finishes; the run logs a warning when it does, and raising `--epochs` or lowering
`--steps` fixes the horizon.

`--eval-split` scores a fixed held-out sample every `--eval-interval` steps and reports
how often, and by how much, the policy prefers the chosen completion. `--checkpoint-interval`
writes periodic checkpoints under `OUTPUT_DIR/checkpoints`, or under `--checkpoint-dir`
when given; the final model is always written to `OUTPUT_DIR`.

Runs are single-device: no sharding, no data-parallel split, and no mid-run resumption.
Use `--activation-checkpointing`, `--compile-model`, a smaller `--max-length`, or a
smaller `--batch-size` to fit a run in device memory.
