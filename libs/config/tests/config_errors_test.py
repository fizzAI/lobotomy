import pytest

from lobotomy.config import Config, StrEnum
from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.utils.exceptions import OLMoError


def test_configuration_error_is_catchable_as_olmo_error():
    with pytest.raises(OLMoError):
        raise OLMoConfigurationError("boom")


def test_invalid_enum_value_reports_path_and_choices():
    from dataclasses import dataclass

    class Color(StrEnum):
        red = "red"
        green = "green"

    @dataclass
    class Sub(Config):
        color: Color = Color.red

    @dataclass
    class Top(Config):
        sub: Sub = None

    with pytest.raises(OLMoConfigurationError) as exc_info:
        Top.from_dict({"sub": {"color": "blue"}})

    message = str(exc_info.value)
    assert "sub.color" in message
    assert "'red'" in message
    assert "'green'" in message


def test_invalid_enum_value_suggests_close_match():
    from dataclasses import dataclass

    class Color(StrEnum):
        red = "red"
        green = "green"

    @dataclass
    class Top(Config):
        color: Color = Color.red

    with pytest.raises(OLMoConfigurationError) as exc_info:
        Top.from_dict({"color": "grean"})

    assert "Did you mean 'green'?" in str(exc_info.value)
