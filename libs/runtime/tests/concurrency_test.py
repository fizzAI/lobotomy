import pytest

from lobotomy.runtime.concurrency import threaded_generator
from lobotomy.runtime.exceptions import OLMoThreadError


def test_threaded_generator_preserves_order():
    assert list(threaded_generator(iter(range(50)))) == list(range(50))


def test_threaded_generator_propagates_exception_from_worker():
    def failing():
        yield 1
        raise ValueError("boom")

    it = threaded_generator(failing())
    assert next(it) == 1
    with pytest.raises(OLMoThreadError) as exc_info:
        list(it)
    assert isinstance(exc_info.value.__cause__, ValueError)
