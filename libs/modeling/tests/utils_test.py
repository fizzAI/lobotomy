from lobotomy.modeling.utils import flatten_dict


def test_flatten_dict():
    assert flatten_dict(
        {
            "a": {"foo": 1, "bar": {"baz": 2}},
            "b": 2,
        }
    ) == {
        "a.foo": 1,
        "a.bar.baz": 2,
        "b": 2,
    }
