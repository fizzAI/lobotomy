# Migrations

## Import path changes

- In-loop evaluation moved to `libs/eval`: replace `olmo_eval` imports with
  `lobotomy.eval`.
- `lobotomy.config` and `lobotomy.runtime` were extracted from
  `lobotomy.modeling`. The old paths were removed without re-exports, so update
  existing imports as follows:

| Old path | New path |
| --- | --- |
| `lobotomy.modeling.config.Config` | `lobotomy.config.Config` |
| `lobotomy.modeling.config.StrEnum` | `lobotomy.config.StrEnum` |
| `lobotomy.modeling.config.Registrable` | `lobotomy.config.Registrable` |
| `lobotomy.modeling.config.UNSET` | `lobotomy.config.UNSET` |
| `lobotomy.modeling.config.DType` | `lobotomy.runtime.dtypes.DType` |
| `lobotomy.modeling.exceptions.OLMoConfigurationError` | `lobotomy.config.exceptions.OLMoConfigurationError` |
| `lobotomy.modeling.exceptions.OLMoCLIError` | `lobotomy.runtime.exceptions.OLMoCLIError` |
| `lobotomy.modeling.exceptions.OLMoThreadError` | `lobotomy.runtime.exceptions.OLMoThreadError` |
| `lobotomy.modeling.distributed.utils.*` | `lobotomy.runtime.distributed.*` |
| `lobotomy.modeling.utils.apply_to_tensors`, `move_to_device`, `mark_dynamic`, `get_element_size` | `lobotomy.runtime.tensor.*` |
| `lobotomy.modeling.utils.get_default_device`, `has_compute_capability` | `lobotomy.runtime.device.*` |
| `lobotomy.modeling.utils.gc_cuda` | `lobotomy.runtime.device.release_memory` |
| `lobotomy.modeling.utils.cuda_sync_debug_mode` | `lobotomy.runtime.device.sync_debug_mode` |
| `lobotomy.modeling.utils.get_default_thread_count`, `wait_for`, `threaded_generator` | `lobotomy.runtime.concurrency.*` |
| `lobotomy.modeling.utils.set_env_var`, `set_env_variables`, `filter_warnings`, `prepare_cli_environment` | `lobotomy.runtime.environment.*` |
| `lobotomy.modeling.utils.LogFilterType`, `setup_logging`, `log_extra_field`, `excepthook`, `install_excepthook`, `log_or_print`, `log_once`, `warn_once`, `format_float`, `format_int`, `format_timedelta` | `lobotomy.runtime.logging.*` |
| `lobotomy.modeling.utils.seed_all`, `EnvRngStates` | `lobotomy.runtime.random.*` |

These modeling-specific helpers remain in `lobotomy.modeling.utils`:
`generate_uuid`, `roundrobin`, `powers_of_2`, `capped_powers_of_2`,
`flatten_dict`, `ensure_multiple_of`, `record_flops`.

This is an intentional compatibility break. Saved configs referencing old class
paths via `_CLASS_` and pickled objects referencing moved symbols are not
guaranteed to load. Newly written configs and state use the new canonical paths
with no fallback resolution.

## Deprecation of upstream `olmo_core` compatibility

Checkpoints and configs written by upstream `olmo_core` have best-effort support
only:

- `lobotomy.cli.scripts.migrate_core_checkpoint` applies known field renames
  (`attention` to `sequence_mixer`, `use_flash` to `backend`, scheduler field
  names) and emits a `DeprecationWarning` if a config still references
  `olmo_core.*` via `_CLASS_`.
- Those class paths are not rewritten automatically: either the named classes
  must be importable, or the config must be migrated explicitly with
  `lobotomy.cli.standalone.migrate_checkpoint_config` (used by the fine-tuning
  trainers).
- New upstream layouts will not be supported. Migrate existing checkpoints now.

## Environment upgrade

Older versions of this repository used `hatch-una` to bundle internal
dependencies into `site-packages`, which can leave stale copies alongside an
editable install. To upgrade an older environment:

1. Stop any running training or tokenization processes.
2. From the repository root, uninstall all workspace packages together and
   resync (include any `--extra` flags you normally use):

   ```bash
   uv pip uninstall cli tokenize config data eval io modeling runtime train utils experiments pretrain
   uv sync --locked --inexact
   ```

3. Remove any old `PYTHONPATH` workarounds and restart Python processes or
   notebook kernels.
