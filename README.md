# lobotomy

A PyTorch library for language-model training and experimentation, derived from
OLMo-core. Transformer models, data pipelines, distributed training, evaluation,
and checkpoint tools live under the `lobotomy` Python namespace.

## Features

- **Fizz pretrainer** (`lobotomy-fizz-pretrain`): end-to-end pretraining with
  configurable model shapes, optimizers, data mixtures, and single-device, DDP,
  or FSDP execution.
- **Model experiments**: looped transformers, attention residuals, virtual head
  attention, hyperconnections, multi-token prediction, learned attention sinks,
  Engram memory, and patch pretraining.
- **Data pipeline**: streaming Hugging Face dataset tokenization (plain text or
  chat), shard publication, and document-aware packing with per-document
  attention.
- **Training apps**: RL fine-tuning (GRPO, GSPO, DAPO), offline preference
  optimization (DPO, IPO, SimPO, ORPO, APO-zero), and embedding training.
- **In-loop evaluation**: cross-entropy/BPB and long-context retrieval tasks in
  `lobotomy.eval`.
- **Checkpoint tools**: Hugging Face export and import, checkpoint merging, Hub
  upload.
- **Accelerator abstraction**: capability queries instead of device-type checks,
  with CPU, MPS, CUDA, and Ascend NPU implementations.

## Setup

Requires Python 3.12 or newer and `uv`. From the repository root:

```bash
uv sync
```

This installs every workspace package in editable mode along with the development
dependencies. Optional integrations are per-package extras, for example:

```bash
uv sync --package pretrain --extra hf --extra wandb
```

See [docs/install.md](docs/install.md) for all extras, upgrading an old
environment, and building wheels.

## Quick start

```bash
uv run lobotomy-fizz-pretrain \
  --recipe.model_shape=10m-v3 \
  --trainer.save_folder=./checkpoints \
  --dry-run
```

`--dry-run` prints the resolved configuration and parameter counts without
loading data, allocating the model, or initializing distributed training. All
settings use `--section.field=value`. Before a real run, set the tokenized data
source, attention backend, batch sizes, and evaluation options; see
[docs/pretraining.md](docs/pretraining.md).

## Repository layout

| Directory | Namespace | Contents |
| --- | --- | --- |
| [`libs/utils`](libs/utils) | `lobotomy.utils` | Shared primitives: base exceptions and environment errors |
| [`libs/io`](libs/io) | `lobotomy.io` | Local and remote file operations, storage backends, filesystem caching |
| [`libs/config`](libs/config) | `lobotomy.config` | Configuration dataclasses, enums, registries, dotted CLI overrides |
| [`libs/runtime`](libs/runtime) | `lobotomy.runtime` | Accelerators, devices, tensors, distributed helpers, RNG, logging |
| [`libs/modeling`](libs/modeling) | `lobotomy.modeling` | Model layers, attention backends, kernels, generation, tokenizers |
| [`libs/data`](libs/data) | `lobotomy.data` | Datasets, data loaders, packing, data mixtures |
| [`libs/eval`](libs/eval) | `lobotomy.eval` | In-loop evaluation tasks, metrics, and bundled datasets |
| [`libs/train`](libs/train) | `lobotomy.train` | Training modules, optimizers, learning-rate schedules |
| [`libs/cli`](libs/cli) | `lobotomy.cli` | Trainer, callbacks, evaluation, checkpoint tools |
| [`libs/experiments`](libs/experiments) | `lobotomy.experiments` | Experimental architectures and trainers, RL/OPD, benchmarks |
| [`apps/pretrain`](apps/pretrain) | `lobotomy.pretrain` | The Fizz pretraining application |
| [`apps/tokenize`](apps/tokenize) | `lobotomy.tokenize` | Streaming Hugging Face dataset tokenization |
| [`apps/rl`](apps/rl) | `lobotomy.rl` | RL fine-tuning on inline environments |
| [`apps/preference`](apps/preference) | `lobotomy.preference` | Offline preference optimization |
| [`apps/embedding`](apps/embedding) | `lobotomy.embedding` | Embedding training and export |
| [`apps/hf`](apps/hf) | `lobotomy.hf` | Hugging Face checkpoint import/export |
| [`tools/`](tools) | not a package | Repository scripts: `run_tests.py`, `lint.py` |

`utils`, `io`, and `config` form the dependency base; `runtime` adds
execution-time primitives on top of `config`; `modeling` depends on all four.
`data` depends on `modeling`, `train` on both, `cli` adds the trainer and
callbacks, `experiments` on `cli`, and the applications assemble these into
programs.

## Documentation

| Guide | Contents |
| --- | --- |
| [install](docs/install.md) | Setup, extras, upgrading an environment, building packages |
| [pretraining](docs/pretraining.md) | Fizz configuration, recipes, data, optimizers, schedules, checkpoints |
| [model features](docs/model-features.md) | MTP, looped transformers, hyperconnections, attention residuals, sinks, Engram |
| [accelerators](docs/accelerators.md) | The accelerator API, attention backends, Ascend NPUs, graph replay |
| [tokenization](docs/tokenization.md) | Streaming tokenization, chat templates, tool calls, shard format |
| [evaluation](docs/evaluation.md) | In-loop evaluation tasks and metrics |
| [RL fine-tuning](docs/rl.md) | GRPO, GSPO, and DAPO on inline environments |
| [preference optimization](docs/preference.md) | DPO, IPO, SimPO, ORPO, APO-zero |
| [embeddings](docs/embeddings.md) | Embedding training and Sentence Transformers export |
| [Hugging Face checkpoints](docs/hf.md) | Export, import, merge, upload |
| [testing](docs/testing.md) | Test suites, markers, linting, type checking |
| [kernel notes](docs/kernels.md) | Hyperconnection kernel implementations and benchmarks |
| [migrations](docs/migrations.md) | Import path changes and `olmo_core` compatibility |

## Development

```bash
uv run python tools/run_tests.py     # run every test suite
uv run python tools/lint.py --fix    # format, lint, type check
```

See [docs/testing.md](docs/testing.md) for markers, heavy suites, and tool
configuration.
