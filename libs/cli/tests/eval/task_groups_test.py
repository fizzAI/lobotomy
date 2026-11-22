"""Pin the named task groups to the labels the eval registry actually provides.

`TASK_GROUPS` and the Fizz downstream list are hand-written label lists. A renamed
task label fails at trainer construction with a `KeyError`, which is late enough to
waste a job submission, and the check only runs when the `eval` extra is installed.
This test makes the coupling explicit and runs it in the same optional lane.
"""

import pytest

from lobotomy.cli.eval.task_groups import TASK_GROUPS
from lobotomy.pretrain.evaluation import DOWNSTREAM_TASKS

pytest.importorskip("lobotomy.eval")


def registry() -> set[str]:
    from lobotomy.eval import list_tasks

    return set(list_tasks())


@pytest.mark.parametrize("group", sorted(TASK_GROUPS))
def test_task_group_labels_resolve(group: str):
    unknown = sorted(set(TASK_GROUPS[group]) - registry())
    assert not unknown, f"{group} names tasks the eval registry does not provide: {unknown}"


def test_fizz_downstream_labels_resolve():
    unknown = sorted(set(DOWNSTREAM_TASKS) - registry())
    assert not unknown, f"DOWNSTREAM_TASKS names unknown tasks: {unknown}"


def test_task_groups_have_no_duplicates():
    for group, labels in TASK_GROUPS.items():
        assert len(labels) == len(set(labels)), f"{group} repeats a label"