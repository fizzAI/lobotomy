"""HTTP(S) range requests and metadata."""

from functools import cache

import requests
from requests.adapters import HTTPAdapter

from .exceptions import OLMoNetworkError
from .retry import retriable

__all__ = ["file_exists", "file_size", "get_bytes_range"]

# Timeouts applied to all HTTP requests. Without these a stalled or rate-limited
# request (e.g. a server that accepts the connection but never responds) would block
# indefinitely, hanging data loading. The :func:`retriable` decorator turns these
# timeouts into a bounded retry-then-fail instead of a hang.
_HTTP_CONNECT_TIMEOUT = 10.0
_HTTP_READ_TIMEOUT = 60.0


@cache
def _get_http_session() -> requests.Session:
    """
    Get a shared HTTP session with connection pooling.
    This prevents resource exhaustion when making many HTTP requests.
    """
    session = requests.Session()
    # Configure connection pooling to reuse connections
    adapter = HTTPAdapter(pool_maxsize=50)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


@retriable()
def file_size(url: str) -> int:
    session = _get_http_session()
    response = session.head(
        url, allow_redirects=True, timeout=(_HTTP_CONNECT_TIMEOUT, _HTTP_READ_TIMEOUT)
    )
    content_length = response.headers.get("content-length")
    if content_length is None:
        raise OLMoNetworkError(
            f"No content-length header found for {url}. "
            "This can happen when the server is rate-limiting requests or when DDoS "
            "protection flags this request. "
            f"Headers: {dict(response.headers)}"
        )
    return int(content_length)


@retriable(
    retry_condition=lambda exc: (
        isinstance(exc, requests.exceptions.HTTPError)
        and exc.response is not None
        and exc.response.status_code == 502
    ),
)
def get_bytes_range(url: str, bytes_start: int, num_bytes: int) -> bytes:
    session = _get_http_session()
    response = session.get(
        url,
        headers={"Range": f"bytes={bytes_start}-{bytes_start + num_bytes - 1}"},
        timeout=(_HTTP_CONNECT_TIMEOUT, _HTTP_READ_TIMEOUT),
    )

    if response.status_code == 404:
        raise FileNotFoundError(url)

    response.raise_for_status()

    result = response.content
    # Some web servers silently ignore range requests and send everything
    assert len(result) == num_bytes, f"expected {num_bytes} bytes, got {len(result)}"

    return result


@retriable()
def file_exists(url: str) -> bool:
    session = _get_http_session()
    response = session.head(url, timeout=(_HTTP_CONNECT_TIMEOUT, _HTTP_READ_TIMEOUT))
    if response.status_code == 404:
        return False

    response.raise_for_status()
    return True
