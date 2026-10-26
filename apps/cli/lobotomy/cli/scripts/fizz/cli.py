"""Shared dotted configuration parsing for Fizz tools."""

import argparse
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from lobotomy.modeling.config import Config


@dataclass
class CliArgs:
    """Procedural CLI options and configuration assignments."""

    overrides: list[str]
    dry_run: bool = False


def assignments(overrides: list[str]) -> dict[str, str]:
    """Normalize dotted assignments, rejecting old flags and ambiguous duplicates."""
    result = {}
    for item in overrides:
        key, sep, value = item.removeprefix("--").partition("=")
        if not sep or "." not in key or "-" in key:
            raise ValueError(f"Expected --section.field=value, got {item!r}")
        if key in result:
            raise ValueError(f"Duplicate configuration field: {key}")
        result[key] = value
    for key in result:
        if any(other.startswith(key + ".") for other in result):
            raise ValueError(f"Conflicting parent and child overrides: {key}")
    return result


def merge(config: Any, values: dict[str, str]) -> Any:
    """Merge native overrides while rejecting unknown fields before decoding."""
    for key in values:
        obj = config
        for part in key.split("."):
            if is_dataclass(obj):
                if part not in {f.name for f in fields(obj) if f.init}:
                    raise ValueError(f"Unknown configuration field: {key}")
                obj = getattr(obj, part)
            elif isinstance(obj, dict) and part in obj:
                obj = obj[part]
            elif isinstance(obj, (list, tuple)) and part.isdigit() and int(part) < len(obj):
                obj = obj[int(part)]
            else:
                raise ValueError(f"Cannot override {key}: parent is absent or field is unknown")
    return config.merge([f"{key}={value}" for key, value in values.items()])


class DottedParser:
    """Parser exposing only help, dry-run, and dotted assignments."""

    def __init__(self, description: str, epilog: str | None = None):
        self._parser = argparse.ArgumentParser(
            description=description,
            epilog=epilog,
            allow_abbrev=False,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        self._parser.add_argument(
            "--dry-run", action="store_true", help="Print resolved config and exit."
        )

    def parse_args(self, args=None, namespace=None) -> CliArgs:
        """Parse procedural flags and validate assignment syntax."""
        opts, overrides = self._parser.parse_known_args(args, namespace)
        try:
            assignments(overrides)
        except ValueError as exc:
            self._parser.error(str(exc))
        return CliArgs(overrides, opts.dry_run)


def config_help(config: Config, prefix: str) -> str:
    """Describe typed defaults using their dotted paths."""
    lines = []
    for f in fields(config):
        if not f.init:
            continue
        value = getattr(config, f.name)
        path = f"{prefix}.{f.name}"
        if isinstance(value, Config):
            lines.append(config_help(value, path))
        else:
            lines.append(f"--{path}={value!r}")
    return "\n".join(lines)
