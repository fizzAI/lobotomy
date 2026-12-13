# Testing and code quality

## Running tests

Run the whole workspace with one command:

```bash
uv run python tools/run_tests.py
```

The default fast lane starts a separate pytest process per package and excludes
the `gpu`, `slow`, and `network` markers, so it needs no device, no credentials,
and no optional dependencies beyond the base install.

```bash
uv run python tools/run_tests.py --list                 # show the suites it would run
uv run python tools/run_tests.py --suite modeling       # only suites whose path matches
uv run python tools/run_tests.py -m "not slow"          # include GPU and network tests
uv run python tools/run_tests.py -n 4 --empty-cache     # 4 xdist workers per suite
uv run python tools/run_tests.py -x                     # stop at the first failing suite
uv run python tools/run_tests.py -- --lf                # after '--', args go to pytest
```

A process per package is required, not a preference: most suites declare a
`tests/__init__.py`, so they all claim the Python module name `tests` and cannot
be collected into one session. Fresh processes also release the memory these
tests consume and keep a fault in one native kernel from ending the whole run.

For a single package, run its suite directly:

```bash
uv run pytest libs/modeling/tests -m "not gpu and not slow and not network"
```

### Markers

| Marker | Meaning |
| --- | --- |
| `gpu` | Requires a GPU device. Covers Apple MPS as well as CUDA, so `-m "not gpu"` is a CPU-only lane on any machine. |
| `npu` | Requires an Ascend NPU. Also marked `gpu`, so the CPU lane skips it. |
| `slow` | Full evaluation metric integration tests. |
| `network` | Reaches S3, GCS, or Hugging Face and needs credentials. Applied automatically to cloud-fixture tests; mark URL fetches by hand. |
| `cpu_intensive` | Sustained CPU work: Inductor/Triton code generation or autotuning, package builds, or one spawned torch process per distributed rank. |
| `gpu_intensive` | Substantial device work: kernel autotuning, CUDA graph capture, or training a full-size model on device. Distinct from `gpu`, which only says a device is required. |
| `memory_intensive` | Peak allocations near a gigabyte or more: full-size model builds, large logits tensors, or several concurrent torch processes. |
| `storage_intensive` | Writes hundreds of megabytes or more to temporary storage: model checkpoints, dataset or checkpoint downloads, or package builds. |

The four intensity markers are estimates for planning runs, not measurements,
and are orthogonal to the capability markers. A light lane that also skips heavy
CPU, memory, and disk work:

```bash
uv run python tools/run_tests.py -m "not gpu and not slow and not network and not cpu_intensive and not memory_intensive and not storage_intensive"
```

Tests for an attention backend that is not installed skip themselves through
their own `skipif` condition, independently of markers, so a base install still
runs every torch-backend test.

### Memory and disk

`libs/modeling/tests` collects about 2,500 cases, most parametrized over device,
dtype, backend, and model features. The cases are small, but one long-lived
process never returns the memory, which is what exhausts a laptop;
`tools/run_tests.py` avoids that with one process per suite, and `--empty-cache`
asks the caching allocator to return freed blocks after each test.

Disk is the harder limit: checkpoint and conversion suites write real model
files under `tmp_path`, and pytest keeps the three most recent runs, so a full
run wants several gigabytes free. `tools/run_tests.py` refuses to start
otherwise. To reclaim scratch:

```bash
rm -rf "${TMPDIR:-/tmp}/pytest-of-$USER"
```

## Linting and type checking

One entry point runs the formatter, the linter, and the type checker:

```bash
uv run python tools/lint.py          # report
uv run python tools/lint.py --fix    # apply the formatter and ruff's safe fixes
```

`ruff` selects every rule family (`select = ["ALL"]`). The exceptions in
`[tool.ruff.lint].ignore` are conventions this workspace does not adopt
(docstrings on every symbol, annotations on every argument, copyright headers)
or rules that conflict with the formatter or package layout; each is commented
where it is declared. Per-file ignores cover test fixtures, standalone scripts,
and Triton kernel signatures.

Pyrefly reads `pyrefly.toml` at the repository root and checks the same files.
Optional extras (`triton`, `fla`, `torchao`, `wandb`, `comet_ml`) are listed
under `ignore-missing-imports`, because a base install does not contain them.

The tools can also run directly:

```bash
uv run ruff format --check .
uv run ruff check .
uv run pyrefly check
```

Imports of other workspace packages (`lobotomy.*`) belong at the top of a
module. Imports of optional or slow third-party packages (`datasets`,
`transformers`, GPU kernels) stay local to the function that needs them, so
importing a package does not require every extra; `PLC0415` is disabled for
that reason.
