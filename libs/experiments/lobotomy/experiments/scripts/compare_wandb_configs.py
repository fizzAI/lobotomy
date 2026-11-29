import logging
import re

import click

from lobotomy.modeling.utils import flatten_dict
from lobotomy.runtime.environment import prepare_cli_environment

log = logging.getLogger(__name__)
run_path_re = re.compile(r"^[^/]+/[^/]+/[^/]+$")
run_path_url = re.compile(r"^https?://wandb.ai/([^/]+)/([^/]+)/runs/([^/]+)")


def parse_run_path(run_path: str) -> str:
    """For convenience, we allow run paths as well as URLs."""
    run_path = run_path.strip("/")
    if run_path_re.match(run_path):
        return run_path

    m = run_path_url.match(run_path)
    if m is not None:
        entity, project, run_id = m.groups()
        return f"{entity}/{project}/{run_id}"

    raise ValueError(f"Could not parse '{run_path}'")


@click.command()
@click.argument(
    "left_run_path",
    type=str,
)
@click.argument(
    "right_run_path",
    type=str,
)
def main(
    left_run_path: str,
    right_run_path: str,
):
    import wandb

    api = wandb.Api()
    left_run = api.run(parse_run_path(left_run_path))
    right_run = api.run(parse_run_path(right_run_path))

    # wandb exposes the run's raw config only through its private attribute bag; the public
    # ``config`` object resolves values but does not keep the keys that were never set.
    left_config = flatten_dict(left_run._attrs["rawconfig"])  # noqa: SLF001
    right_config = flatten_dict(right_run._attrs["rawconfig"])  # noqa: SLF001

    left_only_keys = sorted(left_config.keys() - right_config.keys())
    right_only_keys = sorted(right_config.keys() - left_config.keys())
    keys_with_differences = sorted(
        k for k in left_config.keys() & right_config.keys() if left_config[k] != right_config[k]
    )

    print(f"only in {left_run_path}: {left_only_keys}")
    print(f"only in {right_run_path}: {right_only_keys}")
    for key in keys_with_differences:
        print(f"{key}: {left_config[key]!r} -> {right_config[key]!r}")


if __name__ == "__main__":
    prepare_cli_environment()
    main()
