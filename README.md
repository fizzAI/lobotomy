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
packages. For example, install Hugging Face dataset tooling and W&B support with:

```bash
uv sync --package cli --extra hf --extra wandb
```

Other extras include `eval` and `comet` on `cli`, and `fa4`, `fla`, and `torchao`
on `modeling`. Install the dependencies required by your chosen attention backend
and training configuration; the base installation does not include every backend.

## Training

Inspect the available options and resolve a configuration before training:

```bash
uv run lobotomy-fizz-pretrain --help
uv run lobotomy-fizz-pretrain \
  --recipe.model_shape=10m \
  --trainer.save_folder=./checkpoints \
  --dry-run
```

`--dry-run` prints the resolved configuration and parameter counts without
loading data, allocating the model, or initializing distributed training.
Settings use `--section.field=value`, with explicit `true` and `false` values
for booleans.

Before starting a run, configure the tokenized data source, attention backend,
batch sizes, and evaluation settings for your environment. The
[training guide](apps/cli/lobotomy/cli/scripts/fizz/fizz_training/README.md)
covers data preparation, model presets, optimizers, distributed launches,
checkpoint loading, and experimental features.

For streaming tokenization of Hugging Face datasets:

```bash
uv run lobotomy-fizz-tokenize --help
```

See the [tokenization guide](apps/cli/lobotomy/cli/scripts/fizz/fizz_training/README.md#streaming-tokenizer)
for a complete example. Both commands are also available as Python modules:
`lobotomy.cli.scripts.fizz.fizz_training.pretrain` and
`lobotomy.tokenize.tokenize_hf_stream`.

## Repository layout

| Directory | Python namespace | Contents |
| --- | --- | --- |
| [`libs/modeling`](libs/modeling) | `lobotomy.modeling` | Model layers, attention backends, generation, distributed primitives, tokenizers, and shared utilities |
| [`libs/data`](libs/data) | `lobotomy.data` | Datasets, data loaders, packing, and data mixtures |
| [`libs/train`](libs/train) | `lobotomy.train` | Training modules, optimizers, and learning-rate schedules |
| [`apps/tokenize`](apps/tokenize) | `lobotomy.tokenize` | Streaming Hugging Face dataset tokenization and shard publication |
| [`apps/cli`](apps/cli) | `lobotomy.cli` | Trainer, callbacks, evaluation, RL, checkpoint tools, and training scripts |

`modeling` is independent of the other workspace packages. `data` depends on
`modeling`; `train` depends on both; `cli` brings all three together.

## Tests

Run each package's suite separately from the repository root. The suites share
module names and should not be collected in a single pytest session.

```bash
uv run pytest libs/modeling/tests
uv run pytest libs/data/tests
uv run pytest libs/train/tests
uv run pytest apps/cli/tests
```

Use `-m "not gpu"` to exclude GPU-marked tests. Depending on the suite, tests may
also require optional dependencies, distributed execution, or authenticated
access to S3, GCS, or Hugging Face. Some cloud fixtures create and delete remote
objects; excluding GPU tests does not exclude those fixtures.
