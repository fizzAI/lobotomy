from unittest.mock import Mock

import datasets
import pytest


@pytest.fixture
def babilong_loader(monkeypatch):
    def load(path, name):
        count = 20 if name == "0k" else 5 if name == "10M" else 10
        return datasets.DatasetDict(
            {
                f"qa{i}": datasets.Dataset.from_list(
                    [{"input": f"Context {name} qa{i}.", "question": "Where?", "target": "café"}]
                )
                for i in range(count, 0, -1)
            }
        )

    loader = Mock(side_effect=load)
    monkeypatch.setattr("lobotomy.eval.tasks.datasets.load_dataset", loader)
    return loader
