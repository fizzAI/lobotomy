# lobotomy

Core language-model training library, split into four workspace packages under a shared
`lobotomy` namespace. The code is migrated from `old-olmo-core/` (kept as a reference
submodule); the import namespace changes from `olmo_core` to `lobotomy`.

## Packages

| Package | Import root | Contents |
| --- | --- | --- |
| `libs/modeling` | `lobotomy.modeling` | `nn`, `distributed`, `ops`, `kernels`, `float8`, `generate`, shared configuration/infrastructure, tokenizer, and batch helpers |
| `libs/data` | `lobotomy.data` | datasets, data loaders, mixes, and source mixtures |
| `libs/train` | `lobotomy.train` | optimizers, schedulers, train modules, and `TrainerProtocol` |
| `apps/cli` | `lobotomy.cli` | trainer, callbacks, checkpointing, RL, evaluation, model ladder, and training scripts |

Dependency direction: `cli -> train -> data -> modeling`, and `train -> modeling`,
`data -> modeling`. `modeling` depends on no other workspace package.

## Install

Requires Python 3.12 or newer. Install the workspace in editable mode:

```bash
uv sync
```

This installs all four packages plus the dev tools. Optional backends (flash attention,
torchao, HF tooling, W&B, Comet, eval) are declared as extras on the relevant packages,
for example `uv sync --extra hf` where supported, or install the extra dependencies
directly.

## Test

The test suites live in each package's `tests/` directory. Run each suite separately
(the suites share module names and should not be collected in a single session):

```bash
uv run pytest libs/modeling/tests
uv run pytest libs/data/tests
uv run pytest libs/train/tests
uv run pytest apps/cli/tests
```

Add `-m "not gpu"` to skip GPU-marked tests. Note that many tests require a GPU,
distributed process groups, optional backends, or cloud credentials (S3/GCS/HF); those
are skipped or fail without the corresponding environment. Cloud fixtures create and
delete remote objects and should not be run casually.

## Supported training command

The Fizz pretrainer is the supported end-to-end training command. With the workspace
installed:

```bash
uv run python -m lobotomy.cli.scripts.fizz.fizz_training.pretrain --help
uv run python -m lobotomy.cli.scripts.fizz.fizz_training.pretrain \
    --trainer.save_folder=./checkpoints --dry-run
```

Console entry points `lobotomy-fizz-pretrain` and `lobotomy-fizz-tokenize` are also
installed. See `apps/cli/lobotomy/cli/scripts/fizz/fizz_training/README.md` for the full
configuration guide.

## Resource loading

Packaged resources are shipped in the wheels and loaded from their new locations:
data mixes (`lobotomy/data/mixes/*.txt`) via `importlib_resources`, the modeling C++
source (`nn/_csrc/share_storage.cpp`) and the attention-residual kernel license.
