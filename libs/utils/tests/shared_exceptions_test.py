import pytest

from lobotomy.utils.exceptions import OLMoEnvironmentError, OLMoError


def test_environment_error_is_catchable_as_olmo_error():
    with pytest.raises(OLMoError):
        raise OLMoEnvironmentError("boom")
