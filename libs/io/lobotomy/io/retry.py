"""Retry policy and small formatting helpers shared by the backends."""

import logging
import os
import time
from collections.abc import Callable
from functools import wraps

import requests

from lobotomy.utils.exceptions import OLMoEnvironmentError

from .exceptions import OLMoNetworkError

__all__ = ["default_thread_count", "format_bytes", "retriable"]

log = logging.getLogger(__name__)


def default_thread_count() -> int:
    """
    Get the default maximum number of threads allowed.
    """
    env_val = os.environ.get("OLMO_NUM_THREADS")
    if env_val is not None:
        try:
            return int(env_val)
        except ValueError as exc:
            raise OLMoEnvironmentError(
                f"Invalid value for OLMO_NUM_THREADS environment variable ('{env_val}')"
            ) from exc
    else:
        return max(1, (os.cpu_count() or 1) * 5)


def _wait_before_retry(attempt: int):
    time.sleep(min(0.5 * 2**attempt, 3.0))


def format_bytes(num: float, suffix="B") -> str:
    for unit in ("", "Ki", "Mi", "Gi", "Ti", "Pi", "Ei", "Zi"):
        if abs(num) < 1024.0:
            return f"{num:3.1f}{unit}{suffix}"
        num /= 1024.0
    return f"{num:.1f}Yi{suffix}"


def retriable(
    max_attempts: int = 3,
    retriable_errors: tuple[type[Exception], ...] = (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError,
    ),
    retry_condition: Callable[[Exception], bool] | None = None,
):
    def decorator(func):
        @wraps(func)
        def new_func(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    if isinstance(exc, retriable_errors) or (
                        retry_condition is not None and retry_condition(exc)
                    ):
                        if attempt >= max_attempts:
                            # When torch's DataLoader intercepts exceptions, it may try to
                            # re-raise them by recalling their constructor with a single message
                            # arg. Torch has some logic to deal with the absence of a
                            # single-parameter constructor, but it doesn't gracefully handle
                            # other possible failures in calling such a constructor. This can
                            # cause an irrelevant exception (e.g. KeyError: 'error'), resulting
                            # in us losing the true exception info. To avoid this, we change
                            # the exception to a type that has a single-parameter constructor.
                            raise OLMoNetworkError(
                                f"'{func.__name__}' failed {max_attempts} attempts with: {exc}"
                            ) from exc
                        log.warning(
                            "'%s' failed attempt %d with retriable error: %s",
                            func.__name__,
                            attempt,
                            exc,
                        )
                        _wait_before_retry(attempt)
                    else:
                        raise
            return None

        return new_func

    return decorator
