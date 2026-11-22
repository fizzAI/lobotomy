"""Shared helpers for tools that publish model exports (native or HF format)."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import click


@contextmanager
def staged_output(output_path: Path, overwrite: bool) -> Iterator[Path]:
    """Publish a completed export, restoring the previous output if publication fails."""

    def check_destination() -> None:
        if output_path.is_symlink():
            raise click.ClickException(f"Output directory must not be a symlink: {output_path}")
        if output_path.exists():
            if not output_path.is_dir():
                raise click.ClickException(f"Output path is not a directory: {output_path}")
            if not overwrite and any(output_path.iterdir()):
                raise click.ClickException(
                    f"Output directory is not empty: {output_path}. Use --overwrite to replace it."
                )

    check_destination()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep staging and backup on the destination filesystem so publication uses renames.
    with TemporaryDirectory(prefix=f".{output_path.name}-export-", dir=output_path.parent) as tmp:
        work_dir = Path(tmp)
        staged = work_dir / "model"
        staged.mkdir()
        yield staged
        check_destination()
        backup = work_dir / "previous"
        if output_path.exists():
            output_path.rename(backup)
        try:
            staged.rename(output_path)
        except BaseException:
            if backup.exists():
                backup.rename(output_path)
            raise
