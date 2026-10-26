import pytest

from lobotomy.io.exceptions import (
    OLMoInvalidRangeRequestError,
    OLMoNetworkError,
    OLMoUploadError,
)
from lobotomy.utils.exceptions import OLMoEnvironmentError, OLMoError


def test_io_errors_share_the_olmo_error_hierarchy():
    for error in (OLMoInvalidRangeRequestError, OLMoNetworkError, OLMoUploadError):
        assert issubclass(error, OLMoError)
        with pytest.raises(OLMoError):
            raise error("boom")


def test_environment_error_is_catchable_as_olmo_error():
    with pytest.raises(OLMoError):
        raise OLMoEnvironmentError("boom")
