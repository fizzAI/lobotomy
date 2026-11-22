import logging
import warnings

import pytest

from lobotomy.runtime.logging import (
    LogFilterType,
    log_extra_field,
    log_once,
    setup_logging,
    warn_once,
)


class _CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def test_log_extra_fields_are_attached_to_records():
    setup_logging(force=True)
    handler = _CaptureHandler()
    logger = logging.getLogger("lobotomy.runtime.tests.extra_fields")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    log_extra_field("experiment", "abc")
    try:
        logger.info("hello")
    finally:
        log_extra_field("experiment", None)
        logger.removeHandler(handler)

    assert len(handler.records) == 1
    assert getattr(handler.records[0], "experiment", None) == "abc"


def _installed_filters():
    root = logging.getLogger()
    return [f for h in root.handlers for f in h.filters]


@pytest.mark.parametrize(
    ("log_filter_type", "rank", "local_rank", "level", "expected"),
    [
        (LogFilterType.rank0_only, 0, 1, logging.INFO, 1),
        (LogFilterType.rank0_only, 1, 1, logging.INFO, 0),
        (LogFilterType.rank0_only, 1, 1, logging.WARNING, 1),
        (LogFilterType.local_rank0_only, 1, 0, logging.INFO, 1),
        (LogFilterType.local_rank0_only, 1, 1, logging.INFO, 0),
        (LogFilterType.local_rank0_only, 1, 1, logging.ERROR, 1),
        (LogFilterType.all_ranks, 3, 3, logging.INFO, 1),
    ],
)
def test_rank_filters(log_filter_type, rank, local_rank, level, expected):
    setup_logging(log_filter_type=log_filter_type, force=True)
    filters = _installed_filters()

    logger = logging.getLogger("lobotomy.runtime.tests.rank_filter")
    record = logger.makeRecord(logger.name, level, "f.py", 1, "msg", (), None)
    record.global_rank = rank
    record.local_rank = local_rank

    results = [f(record) for f in filters]

    if log_filter_type == LogFilterType.all_ranks:
        assert results == []
    else:
        assert results == [expected]


def test_log_once_only_emits_first_message():
    handler = _CaptureHandler()
    logger = logging.getLogger("lobotomy.runtime.tests.once")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    msg = "only-once-message"
    for _ in range(3):
        log_once(logger, msg)

    logger.removeHandler(handler)
    assert [r.msg for r in handler.records] == [msg]


def test_warn_once_only_warns_first_time():
    message = "only-once-warning"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            warn_once(message)

    assert [str(w.message) for w in caught] == [message]
