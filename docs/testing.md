# Testing and code quality

## Running tests

Run the fast test lane across the entire workspace:

```bash
uv run python tools/run_tests.py
```

By default, this starts one pytest process per package and excludes `gpu`,
`slow`, and `network` tests, so it requires no accelerator, no credentials, and
no optional extras.

Common options:

```bash
uv run python tools/run_tests.py --list                 # list suites to run
uv run python tools/run_tests.py --suite modeling       # filter suites by path
uv run python tools/run_tests.py -m "not slow"          # include GPU and network tests
uv run python tools/run_tests.py -n 4 --empty-cache     # 4 xdist workers per suite
uv run python tools/run_tests.py -x                     # stop after first failing suite
uv run python tools/run_tests.py -- --lf                # forward extra args to pytest
```

Running one process per package is required because most suites contain a
`tests/__init__.py` and claim the top-level module name `tests`, so they cannot
be collected in a single pytest session. Separate processes also free memory
between suites and isolate native kernel crashes.

To run a single package directly:

```bash
uv run pytest libs/modeling/tests -m "not gpu and not slow and not network"
```

### Test markers

| Marker | Meaning |
| --- | --- |
| `gpu` | Requires a GPU (CUDA or Apple MPS). `-m "not gpu"` is CPU-only on all machines. |
| `npu` | Requires an Ascend NPU (also marked `gpu`, so skipped by CPU-only runs). |
| `slow` | Full evaluation metric integration tests. |
| `network` | Accesses S3, GCS, or Hugging Face and requires credentials. Applied automatically to cloud-fixture tests; mark URL fetches manually. |
| `cpu_intensive` | Heavy CPU work: Inductor/Triton compilation or autotuning, package builds, or multi-process distributed tests. |
| `gpu_intensive` | Heavy device work: kernel autotuning, CUDA graph capture, or full-size model training. |
| `memory_intensive` | Peak memory near 1 GiB or more (full-size models, large logits, multiple torch processes). |
| `storage_intensive` | Writes hundreds of megabytes or more to temp storage (checkpoints, downloads, package builds). |

Intensity markers are planning estimates and are orthogonal to capability
markers. For a lightweight CPU lane that skips heavy CPU, memory, and disk
tests:

```bash
uv run python tools/run_tests.py -m "not gpu and not slow and not network and not cpu_intensive and not memory_intensive and not storage_intensive"
```

Tests for uninstalled attention backends skip themselves via `skipif`
independently of markers, so a base install still runs all `torch`-backend
tests.

### Memory and disk usage

`libs/modeling/tests` collects ~2,500 parametrized cases. Running them in one
long-lived process can exhaust laptop RAM; `tools/run_tests.py` isolates suites
into separate processes, and `--empty-cache` releases cached allocator blocks
after each test.

Checkpoint and conversion suites write real model files under `tmp_path`, and
pytest retains the three most recent runs, so a full run requires several
gigabytes of free disk space (`tools/run_tests.py` checks this before starting).
To clear pytest scratch space:

```bash
rm -rf "${TMPDIR:-/tmp}/pytest-of-$USER"
```

## Linting and type checking

Run formatting, linting, and type checking with one command:

```bash
uv run python tools/lint.py          # check only
uv run python tools/lint.py --fix    # format and apply safe ruff fixes
```

Or run the tools directly:

```bash
uv run ruff format --check .
uv run ruff check .
uv run pyrefly check
```

Tool configuration notes:

- **Ruff**: enables all rule families (`select = ["ALL"]`), with explicit,
  commented ignores in `[tool.ruff.lint].ignore` for conventions this repo does
  not use (mandatory docstrings, annotations on every argument, copyright
  headers) and formatter/layout conflicts. Per-file ignores cover test fixtures,
  standalone scripts, and Triton kernels.
- **Pyrefly**: configured in `pyrefly.toml` at the repository root. Optional
  extras (`triton`, `fla`, `torchao`, `wandb`, `comet_ml`, `swanlab`) are listed in
  `ignore-missing-imports` so type checking works on a base install.
- **Import style**: place imports of workspace packages (`lobotomy.*`) at the
  top of a module. Keep imports of optional or slow third-party packages
  (`datasets`, `transformers`, GPU kernels) local to the functions that use them
  so importing a package does not require every extra (`PLC0415` is disabled for
  this reason).
