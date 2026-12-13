# Installation

Lobotomy is managed as a `uv` workspace and requires Python 3.12 or newer.

For Ascend NPUs, follow the [Ascend setup](#ascend-npus) instead of running `uv sync`.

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

## Ascend NPUs

Start with a host that has the Ascend driver and CANN toolkit installed. Check
that `npu-smi info` lists your device. In each new shell, load the CANN environment
unless your host already does so (adjust the path for your installation):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

Use the **CPU build of PyTorch** and a matching `torch-npu` release compatible
with your CANN version. If your image already provides both, you can reuse them
in a virtual environment created with `uv venv --system-site-packages`. Otherwise,
create a fresh environment with `uv venv` and install the pair first.

Activate the environment with `source .venv/bin/activate`, then follow the
[Ascend installation commands](accelerators.md#ascend-npus) for any missing
dependencies and the workspace packages. Use `uv pip` rather than `uv sync` to
avoid replacing the CPU build with the default PyTorch build from the lockfile.

Verify that Python can access the NPU:

```bash
python -c 'import torch, torch_npu; print(torch.npu.get_device_name(0))'
```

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
