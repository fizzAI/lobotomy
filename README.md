# lobotomy

Lobotomy is a PyTorch library for language-model training and experimentation,
derived from OLMo-core. All packages live under the `lobotomy` Python namespace.

## What's included

- **Pretraining (`lobotomy-fizz-pretrain`)**: Configurable transformer
  pretraining with single-device, DDP, and FSDP execution, multiple optimizers
  and schedules, and document-aware data loading.
- **Architecture experiments**: Looped transformers, attention residuals,
  virtual head attention, hyperconnections, multi-token prediction, learned
  attention sinks, Engram memory, and patch pretraining.
- **Data pipeline (`lobotomy-fizz-tokenize`)**: Streaming Hugging Face dataset
  tokenization (plain text and chat with tool calls), shard publication, and
  document-aware packing.
- **Post-training and embeddings**: RL fine-tuning (GRPO, GSPO, DAPO), offline
  preference optimization (DPO, IPO, SimPO, ORPO, APO-zero), and embedding
  training with Sentence Transformers export.
- **In-loop evaluation (`lobotomy.eval`)**: Corpus cross-entropy/BPB and
  long-context retrieval tasks.
- **Checkpoint tools (`lobotomy.hf`)**: Hugging Face export and import,
  checkpoint merging, and Hub upload.
- **Accelerator abstraction (`lobotomy.runtime.accelerator`)**: Capability-based
  device support for CPU, Apple MPS, CUDA, and Ascend NPUs.

## Setup

Lobotomy requires Python 3.12+ and `uv`. From the repository root:

```bash
uv sync
```

This installs all workspace packages in editable mode along with development
dependencies. Optional integrations are installed per package:

```bash
uv sync --package pretrain --extra hf --extra wandb
```

See [docs/install.md](docs/install.md) for the full list of extras, upgrading
older environments, and building wheels.

## Quick start

Verify a pretraining configuration without loading data or allocating a model:

```bash
uv run lobotomy-fizz-pretrain \
  --recipe.model_shape=10m-v3 \
  --trainer.save_folder=./checkpoints \
  --dry-run
```

`--dry-run` prints the resolved configuration and parameter counts. All settings
use `--section.field=value`. For a full training run, see
[docs/pretraining.md](docs/pretraining.md).

## Repository layout

| Directory | Namespace | Purpose |
| --- | --- | --- |
| [`libs/utils`](libs/utils) | `lobotomy.utils` | Base exceptions and environment errors |
| [`libs/io`](libs/io) | `lobotomy.io` | Local and remote file I/O, storage backends, caching |
| [`libs/config`](libs/config) | `lobotomy.config` | Config dataclasses, enums, registries, CLI overrides |
| [`libs/runtime`](libs/runtime) | `lobotomy.runtime` | Accelerators, devices, tensors, distributed helpers, RNG, logging |
| [`libs/modeling`](libs/modeling) | `lobotomy.modeling` | Model layers, attention backends, kernels, generation, tokenizers |
| [`libs/data`](libs/data) | `lobotomy.data` | Datasets, data loaders, packing, data mixtures |
| [`libs/eval`](libs/eval) | `lobotomy.eval` | In-loop evaluation tasks, metrics, bundled datasets |
| [`libs/train`](libs/train) | `lobotomy.train` | Training modules, optimizers, learning-rate schedules |
| [`libs/cli`](libs/cli) | `lobotomy.cli` | Trainer, callbacks, evaluation, checkpoint tools |
| [`libs/experiments`](libs/experiments) | `lobotomy.experiments` | Experimental architectures and trainers, RL/OPD, benchmarks |
| [`apps/pretrain`](apps/pretrain) | `lobotomy.pretrain` | Fizz pretraining CLI |
| [`apps/tokenize`](apps/tokenize) | `lobotomy.tokenize` | Streaming Hugging Face dataset tokenization CLI |
| [`apps/rl`](apps/rl) | `lobotomy.rl` | RL fine-tuning CLI |
| [`apps/preference`](apps/preference) | `lobotomy.preference` | Offline preference optimization CLI |
| [`apps/embedding`](apps/embedding) | `lobotomy.embedding` | Embedding training and export CLI |
| [`apps/hf`](apps/hf) | `lobotomy.hf` | Hugging Face checkpoint import/export CLI |
| [`tools/`](tools) | (scripts) | `run_tests.py`, `lint.py` |

Dependency order flows downward through the table: `utils`, `io`, and `config`
form the base; `runtime` builds on `config`; `modeling` depends on all four;
`data` depends on `modeling`; `train` depends on `modeling` and `data`; `cli`
and `experiments` layer on top; and `apps/*` assemble the libraries into
executables.

## Documentation

| Guide | Topic |
| --- | --- |
| [Installation](docs/install.md) | Setup, extras, upgrading environments, building wheels |
| [Pretraining](docs/pretraining.md) | Fizz configuration, recipes, data, optimizers, schedules, checkpoints |
| [Model features](docs/model-features.md) | MTP, looped transformers, hyperconnections, attention residuals, sinks, Engram |
| [Accelerators](docs/accelerators.md) | Accelerator API, attention backends, Ascend NPUs, graph replay |
| [Tokenization](docs/tokenization.md) | Streaming tokenization, chat templates, tool calls, shard format |
| [Evaluation](docs/evaluation.md) | In-loop evaluation tasks and metrics |
| [RL fine-tuning](docs/rl.md) | GRPO, GSPO, and DAPO on inline environments |
| [Preference optimization](docs/preference.md) | DPO, IPO, SimPO, ORPO, APO-zero |
| [Embeddings](docs/embeddings.md) | Embedding training and Sentence Transformers export |
| [Hugging Face checkpoints](docs/hf.md) | Export, import, merge, upload |
| [Testing](docs/testing.md) | Test suites, markers, linting, type checking |
| [Kernel notes](docs/kernels.md) | Hyperconnection kernel implementations and benchmarks |
| [Migrations](docs/migrations.md) | Import path changes and `olmo_core` deprecation |

## Development

```bash
uv run python tools/run_tests.py     # run all fast test suites
uv run python tools/lint.py --fix    # format, lint, and type check
```

See [docs/testing.md](docs/testing.md) for test markers, heavy suites, and tool
configuration.
