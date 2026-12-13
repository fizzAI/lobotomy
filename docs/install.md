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
