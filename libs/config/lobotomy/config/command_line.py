"""Command-line entry points for resolving dotted ``--section.field=value`` overrides.

Shared by the Fizz pretraining app, the streaming tokenizer, the embedding trainer, and
the experiment drivers, so it lives with :class:`~lobotomy.config.Config` rather than in
any one of them. It depends only on the standard library.
"""

import argparse
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Callable, Iterable, Optional

from .config import Config

__all__ = [
    "CliArgs",
    "DottedParser",
    "Overrides",
    "assignments",
    "config_help",
    "float_above",
    "float_at_least",
    "float_below",
    "int_at_least",
    "merge",
]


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


def _is_under(key: str, prefix: str) -> bool:
    return key == prefix or key.startswith(prefix + ".")


class Overrides(Mapping[str, str]):
    """Dotted assignments plus the prefix questions the config resolvers ask.

    Three different prefix relations are needed, and confusing them is how a derived
    value silently stops being checked. They are named here instead of being spelled
    out as string comparisons at each call site:

    * :meth:`at` -- this exact field was set by the caller.
    * :meth:`under` -- this field, or a field nested beneath it, was set.
    * :meth:`related` -- either of those, or an ancestor of this field was set.
    """

    def __init__(self, values: Optional[Mapping[str, str]] = None):
        self._values: dict[str, str] = dict(values or {})

    @classmethod
    def parse(cls, overrides: Iterable[str]) -> "Overrides":
        """Validate and decode ``--section.field=value`` items."""
        return cls(assignments(list(overrides)))

    def __getitem__(self, path: str) -> str:
        return self._values[path]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"Overrides({self._values!r})"

    def at(self, path: str) -> bool:
        """Whether the caller set exactly this field."""
        return path in self._values

    def under(self, prefix: str) -> bool:
        """Whether the caller set this field or anything nested beneath it."""
        prefix = prefix.rstrip(".")
        return any(_is_under(key, prefix) for key in self._values)

    def related(self, path: str) -> bool:
        """Whether the caller set this field, something beneath it, or an ancestor."""
        path = path.rstrip(".")
        return any(
            _is_under(key, path) or _is_under(path, key) for key in self._values
        )

    def outside(self, prefix: str) -> list[str]:
        """The keys that do not belong to ``prefix``, for a rejection message."""
        prefix = prefix.rstrip(".")
        return sorted(key for key in self._values if not _is_under(key, prefix))

    def only(self, *paths: str) -> "Overrides":
        """A copy holding just the named assignments."""
        return Overrides({path: self._values[path] for path in paths if path in self._values})

    def pop(self, path: str, default: Any = None) -> Any:
        """Remove and return one assignment."""
        return self._values.pop(path, default)

    def matching(self, prefix: str) -> "Overrides":
        """A copy holding only the assignments under ``prefix``, keys unchanged."""
        prefix = prefix.rstrip(".")
        return Overrides({k: v for k, v in self._values.items() if _is_under(k, prefix)})

    def drop(self, prefix: str) -> "Overrides":
        """A copy with every assignment under ``prefix`` removed."""
        prefix = prefix.rstrip(".")
        return Overrides({k: v for k, v in self._values.items() if not _is_under(k, prefix)})

    def select(self, prefix: str) -> "Overrides":
        """A copy holding only the assignments under ``prefix``, with it stripped."""
        head = prefix.rstrip(".") + "."
        return Overrides(
            {
                key[len(head) :]: value
                for key, value in self._values.items()
                if key.startswith(head)
            }
        )


def merge(config: Any, values: Mapping[str, str]) -> Any:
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


def int_at_least(minimum: int, message: str) -> Callable[[str], int]:
    """An ``argparse`` type for an integer no smaller than ``minimum``."""

    def parse(value: str) -> int:
        number = int(value)
        if number < minimum:
            raise argparse.ArgumentTypeError(message)
        return number

    parse.__name__ = "integer"
    return parse


def float_at_least(minimum: float, message: str) -> Callable[[str], float]:
    """An ``argparse`` type for a number no smaller than ``minimum``."""

    def parse(value: str) -> float:
        number = float(value)
        if number < minimum:
            raise argparse.ArgumentTypeError(message)
        return number

    parse.__name__ = "number"
    return parse


def float_above(minimum: float, message: str) -> Callable[[str], float]:
    """An ``argparse`` type for a number greater than ``minimum``."""

    def parse(value: str) -> float:
        number = float(value)
        if number <= minimum:
            raise argparse.ArgumentTypeError(message)
        return number

    parse.__name__ = "number"
    return parse


def float_below(minimum: float, maximum: float, message: str) -> Callable[[str], float]:
    """An ``argparse`` type for a number in ``[minimum, maximum)``."""

    def parse(value: str) -> float:
        number = float(value)
        if not minimum <= number < maximum:
            raise argparse.ArgumentTypeError(message)
        return number

    parse.__name__ = "number"
    return parse