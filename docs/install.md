# Installation

Lobotomy is a `uv` workspace. It requires Python 3.12 or newer.

## Setup

From the repository root:

```bash
uv sync
```

This installs every workspace package in editable mode along with the
development dependencies. Optional integrations are per-package extras:

```bash
uv sync --package pretrain --extra hf --extra wandb
```

| Package | Extras |
| --- | --- |
| `cli`, `pretrain` | `eval`, `comet`, `hf`, `wandb` |
| `experiments`, `rl` | `hf`, `wandb` |
| `preference` | `wandb` |
| `embedding` | `wandb`, `export` (Sentence Transformers export) |
| `modeling` | `fa4`, `fla`, `torchao`, `testing` |
| `runtime` | `ascend` |
| `train` | `testing` |

Install the extras required by your attention backend and training
configuration. The base installation does not include every backend.

## Upgrading an existing environment

Older builds used `hatch-una` to bundle internal dependencies into several
packages, which could leave a stale copy of workspace code in `site-packages`
next to an editable install. Packages now declare normal dependencies and ship
only their own namespace directory. After updating such a checkout, stop any
running training or tokenization and run once from the repository root:

```bash
uv pip uninstall cli tokenize config data eval io modeling runtime train utils experiments pretrain
uv sync --locked --inexact
```

Uninstall the workspace packages together before reinstalling, so their file
records cannot delete or shadow one another. `--inexact` keeps extra installed
packages while sync still enforces locked dependency versions. Checkpoints and
datasets are unaffected. Keep any extras you normally pass to `uv sync`. Remove
earlier `PYTHONPATH` workarounds and restart Python processes and notebook
kernels, since already-imported modules stay in memory.

## Building packages

```bash
uv build --all-packages --wheel
```

Each wheel contains only its own `lobotomy.<package>` files and lists its
internal dependencies in package metadata. For deployment outside the workspace,
install the required workspace wheels together, for example
`uv pip install dist/*.whl`; a single application wheel does not bundle the
internal libraries. Source distributions build outside the workspace with
standard Hatchling.
