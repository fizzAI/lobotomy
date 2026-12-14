# lobotomy

Lobotomy is a PyTorch library for language model training and research across
multiple accelerator backends. It started as a fork of OLMo-core.

## Features

- **Pretraining**: Configurable transformer training on single devices or with
  DDP/FSDP, with various optimizers, learning rate schedules, and document-aware
  data loading.
- **Model architecture**: Looped transformers, attention residuals, virtual head
  attention, hyperconnections, multi-token prediction, learned attention sinks,
  Engram memory, and patch pretraining.
- **Tokenization**: Streaming tokenization of Hugging Face datasets, including
  text and chat data with tool calls, shard upload, and document-aware packing.
- **Post-training**: RL (GRPO, GSPO, DAPO), off-policy KL distillation from a frozen
  teacher, and offline preference optimization (DPO, IPO, SimPO, ORPO, APO-zero).
- **Embeddings**: Embedding model training and Sentence Transformers export.
- **Evaluation**: In-loop evaluation of cross-entropy, bits per byte, and
  long-context retrieval.
- **Checkpoint utilities**: Hugging Face import/export, checkpoint merging,
  and Hub upload.
- **Hardware support**: CPU, Apple MPS, NVIDIA CUDA, and Ascend NPUs through
  a common accelerator API.

## Installation

Lobotomy requires Python 3.12+ and `uv`.

```bash
uv sync
```

This installs the workspace packages in editable mode, including development
dependencies. Optional dependencies can be installed per package:

```bash
uv sync --package pretrain --extra hf --extra wandb
```

See [docs/install.md](docs/install.md) for available extras and instructions
for building wheels.

## Pretraining

To check a training configuration without loading data or allocating a model:

```bash
uv run lobotomy-fizz-pretrain \
  --recipe.model_shape=10m-v3 \
  --trainer.save_folder=./checkpoints \
  --dry-run
```

This prints the resolved configuration and parameter counts. Configuration
values can be overridden on the command line using `--section.field=value`.

See [docs/pretraining.md](docs/pretraining.md) for training instructions.

## Repository layout

Lobotomy is split into libraries under `libs/` and CLI applications under
`apps/`. All packages share the `lobotomy` namespace.

| Directory | Namespace | Description |
| --- | --- | --- |
| [`libs/utils`](libs/utils) | `lobotomy.utils` | Exceptions and environment utilities |
| [`libs/io`](libs/io) | `lobotomy.io` | File I/O, storage backends, caching |
| [`libs/config`](libs/config) | `lobotomy.config` | Configuration, registries, CLI overrides |
| [`libs/runtime`](libs/runtime) | `lobotomy.runtime` | Devices, distributed execution, RNG, logging |
| [`libs/modeling`](libs/modeling) | `lobotomy.modeling` | Model layers, attention, kernels, generation, tokenizers |
| [`libs/data`](libs/data) | `lobotomy.data` | Datasets, data loaders, packing, mixtures |
| [`libs/eval`](libs/eval) | `lobotomy.eval` | Evaluation tasks, metrics, datasets |
| [`libs/train`](libs/train) | `lobotomy.train` | Training modules, optimizers, LR schedules |
| [`libs/cli`](libs/cli) | `lobotomy.cli` | Trainer, callbacks, evaluation, checkpointing |
| [`libs/experiments`](libs/experiments) | `lobotomy.experiments` | Experimental models, trainers, RL/OPD, benchmarks |
| [`apps/pretrain`](apps/pretrain) | `lobotomy.pretrain` | Fizz pretraining CLI |
| [`apps/tokenize`](apps/tokenize) | `lobotomy.tokenize` | Dataset tokenization CLI |
| [`apps/rl`](apps/rl) | `lobotomy.rl` | RL training CLI |
| [`apps/preference`](apps/preference) | `lobotomy.preference` | Preference optimization CLI |
| [`apps/embedding`](apps/embedding) | `lobotomy.embedding` | Embedding training and export CLI |
| [`apps/hf`](apps/hf) | `lobotomy.hf` | Hugging Face checkpoint utilities |
| [`tools/`](tools) | | Testing and linting scripts |

The libraries are listed roughly in dependency order. Applications combine
these libraries into their respective training and utility CLIs.

## Documentation

| Guide | Contents |
| --- | --- |
| [Installation](docs/install.md) | Dependencies, extras, building wheels |
| [Pretraining](docs/pretraining.md) | Fizz configuration, recipes, data, optimizers, schedules |
| [Model features](docs/model-features.md) | MTP, recurrence, hyperconnections, attention residuals, sinks, Engram |
| [Accelerators](docs/accelerators.md) | Accelerator API, attention backends, Ascend, graph replay |
| [Tokenization](docs/tokenization.md) | Streaming tokenization, chat templates, tool calls, shard format |
| [Evaluation](docs/evaluation.md) | In-loop evaluation tasks and metrics |
| [RL](docs/rl.md) | GRPO, GSPO, DAPO, inline environments |
| [Preference optimization](docs/preference.md) | DPO, IPO, SimPO, ORPO, APO-zero |
| [Embeddings](docs/embeddings.md) | Training and Sentence Transformers export |
| [Hugging Face checkpoints](docs/hf.md) | Import, export, merging, upload |
| [Testing](docs/testing.md) | Test suites, markers, linting, type checking |
| [Kernels](docs/kernels.md) | Ascend and CUDA Triton kernels |

## Development

```bash
uv run python tools/run_tests.py     # run fast tests
uv run python tools/lint.py --fix    # format, lint, and type check
```

See [docs/testing.md](docs/testing.md) for additional test suites and tool
configuration.