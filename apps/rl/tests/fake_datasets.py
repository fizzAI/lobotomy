"""A streaming dataset stand-in for source-loading tests; no network access."""

import sys
import types


class FakeStream:
    def __init__(self, rows):
        self.rows = rows

    def take(self, n):
        return iter(self.rows[:n])


def install_fake_datasets(monkeypatch, rows, calls):
    """Replace ``datasets.load_dataset`` with a recorder that returns ``rows``."""

    def load_dataset(dataset, *, name, split, streaming):
        calls.append((dataset, name, split, streaming))
        return FakeStream(rows)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
