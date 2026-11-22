"""Names that checkpoints written before the residual connection consolidation use.

A block used to carry a hyperconnection in its own attribute (``attention_hc``) with a
``read`` gate submodule, next to an unrelated plain residual stream. The hyperconnection
now occupies the residual stream attribute itself, and its two gates are named
``read_gate`` and ``write_gate``. The final stream read is a separate module again, named
``final_stream_read`` instead of the write-less ``final_hyper_connection``.

Loading is name-based in every path that reads a checkpoint, so each of those paths has to
translate between the two spellings. Everything about the translation lives here.
"""

from collections.abc import Iterable
from typing import Any

_LEGACY_TO_CURRENT = {
    "attention_hc": "attention_residual_stream",
    "feed_forward_hc": "feed_forward_residual_stream",
    "final_hyper_connection": "final_stream_read",
}
_CURRENT_TO_LEGACY = {current: legacy for legacy, current in _LEGACY_TO_CURRENT.items()}

_LEGACY_READ_GATE = "read"
_CURRENT_READ_GATE = "read_gate"


def legacy_key(key: str) -> str:
    """Return the name an older checkpoint uses for the current ``key``."""
    return _rename_key(key, _CURRENT_TO_LEGACY, _CURRENT_READ_GATE, _LEGACY_READ_GATE)


def current_key(key: str) -> str:
    """Return the name this version uses for ``key`` as an older checkpoint spells it."""
    return _rename_key(key, _LEGACY_TO_CURRENT, _LEGACY_READ_GATE, _CURRENT_READ_GATE)


def legacy_key_mapping(keys: Iterable[str]) -> dict[str, str]:
    """Map each current key that an older checkpoint spells differently to that spelling."""
    mapping = {}
    for key in keys:
        legacy = legacy_key(key)
        if legacy != key:
            mapping[key] = legacy
    return mapping


def migrate_state_dict(state_dict: dict[str, Any]) -> None:
    """Rename the keys of ``state_dict`` to the current spelling, in place."""
    for key in [key for key in state_dict if current_key(key) != key]:
        state_dict[current_key(key)] = state_dict.pop(key)


def _rename_key(
    key: str, connection_names: dict[str, str], gate_name: str, renamed_gate: str
) -> str:
    components = key.split(".")
    for position, component in enumerate(components):
        # A renamed connection renames the read gate that sits under it, because the
        # attribute holding that gate changed from ``read`` to ``read_gate``.
        if component in connection_names:
            components[position] = connection_names[component]
            if components[position + 1 : position + 2] == [gate_name]:
                components[position + 1] = renamed_gate
    return ".".join(components)
