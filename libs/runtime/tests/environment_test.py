from lobotomy.runtime.environment import set_env_var, set_env_variables


def test_set_env_var_sets_missing_value(monkeypatch):
    monkeypatch.delenv("LOBOTOMY_TEST_VAR", raising=False)
    set_env_var("LOBOTOMY_TEST_VAR", "value")
    import os

    assert os.environ["LOBOTOMY_TEST_VAR"] == "value"


def test_set_env_var_keeps_existing_value_without_override(monkeypatch):
    import os

    monkeypatch.setenv("LOBOTOMY_TEST_VAR", "original")
    set_env_var("LOBOTOMY_TEST_VAR", "replacement")
    assert os.environ["LOBOTOMY_TEST_VAR"] == "original"


def test_set_env_var_overrides_when_requested(monkeypatch):
    import os

    monkeypatch.setenv("LOBOTOMY_TEST_VAR", "original")
    set_env_var("LOBOTOMY_TEST_VAR", "replacement", override=True)
    assert os.environ["LOBOTOMY_TEST_VAR"] == "replacement"


def test_set_env_variables_sets_expected_defaults(monkeypatch):
    import os

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)

    set_env_variables()

    assert os.environ["OMP_NUM_THREADS"] == "8"
    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
