# Installation

Lobotomy is managed as a `uv` workspace and requires Python 3.12 or newer.

## Standard setup

From the repository root:

```bash
uv sync
```

This installs every workspace package in editable mode along with the
development dependencies.

The base installation does not include every optional backend or logging
integration. Install extras per package as needed:

```bash
uv sync --package pretrain --extra hf --extra wandb
```

| Package | Available extras |
| --- | --- |
| `cli`, `pretrain` | `eval`, `comet`, `hf`, `wandb` |
| `experiments`, `rl` | `hf`, `wandb` |
| `preference` | `wandb` |
| `embedding` | `wandb`, `export` (Sentence Transformers export) |
| `modeling` | `fa4`, `fla`, `torchao`, `testing` |
| `runtime` | `ascend` |
| `train` | `testing` |

For Ascend NPU environments (which require a specific CPU PyTorch build and
`torch-npu`), see [docs/accelerators.md](docs/accelerators.md#ascend-npus).

## Upgrading an older environment

Older versions of this repository used `hatch-una` to bundle internal
dependencies into several packages. Updating a checkout from that era can leave
stale copies of workspace code in `site-packages` alongside an editable install.
Packages now declare normal dependencies and ship only their own namespace
directory.

If you are upgrading an older environment:

1. Stop any running training or tokenization processes.
2. From the repository root, uninstall all workspace packages together and
   resync (include any `--extra` flags you normally use):

   ```bash
   uv pip uninstall cli tokenize config data eval io modeling runtime train utils experiments pretrain
   uv sync --locked --inexact
   ```

3. Remove any old `PYTHONPATH` workarounds and restart Python processes or
   notebook kernels so stale modules are not kept in memory.

Uninstalling the packages in one command prevents their file records from
deleting or shadowing each other. `--inexact` preserves extra third-party
packages you installed while keeping locked dependency versions. Checkpoints
and datasets are not affected.

## Building wheels

To build wheels for all workspace packages:

```bash
uv build --all-packages --wheel
```

Each wheel contains only its own `lobotomy.<package>` files and declares its
internal dependencies in package metadata. When deploying outside the workspace,
install the required workspace wheels together (for example,
`uv pip install dist/*.whl`), because application wheels do not bundle internal
libraries. Source distributions build outside the workspace with standard
Hatchling.
