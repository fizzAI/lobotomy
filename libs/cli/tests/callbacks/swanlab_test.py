from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import lobotomy.cli.callbacks.swanlab as swanlab_module
from lobotomy.cli.callbacks.swanlab import SwanLabCallback
from lobotomy.utils.exceptions import OLMoEnvironmentError


@pytest.fixture(autouse=True)
def rank_zero(monkeypatch):
    monkeypatch.setattr(swanlab_module, "get_rank", lambda: 0)


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv(swanlab_module.SWANLAB_API_KEY_ENV_VAR, "test-key")


def test_pre_train_falls_back_when_initialization_fails(tmp_path):
    fake = SimpleNamespace(init=Mock(side_effect=TimeoutError("timed out")))
    callback = SwanLabCallback()
    callback._swanlab = fake
    callback._trainer = SimpleNamespace(work_dir=tmp_path)

    callback.pre_train()
    callback.log_metrics(1, {"loss": 1.0})
    callback.close()

    fake.init.assert_called_once()
    assert not callback._initialized
    assert not callback.finalized


def test_pre_train_offline_run_has_no_online_path(tmp_path):
    run = SimpleNamespace(mode="offline")
    fake = SimpleNamespace(
        init=Mock(return_value=run),
        log=Mock(),
        Api=Mock(side_effect=AssertionError("cancel check should be skipped offline")),
    )
    callback = SwanLabCallback()
    callback._swanlab = fake
    callback._trainer = SimpleNamespace(work_dir=tmp_path)

    callback.pre_train()
    callback.log_metrics(1, {"loss": 1.0})
    callback.check_if_canceled()

    assert callback.run_path is None
    assert callback._initialized
    fake.log.assert_called_once_with({"loss": 1.0}, step=1)
    fake.Api.assert_not_called()


def test_pre_train_still_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv(swanlab_module.SWANLAB_API_KEY_ENV_VAR)
    callback = SwanLabCallback()
    callback._trainer = SimpleNamespace(work_dir=tmp_path)

    with pytest.raises(OLMoEnvironmentError):
        callback.pre_train()


def test_log_metrics_and_table_errors_do_not_escape():
    fake = SimpleNamespace(
        log=Mock(side_effect=ConnectionError("network down")),
        echarts=SimpleNamespace(Table=Mock(side_effect=TimeoutError("timed out"))),
    )
    callback = SwanLabCallback()
    callback._swanlab = fake
    callback._initialized = True

    callback.log_metrics(1, {"loss": 1.0})
    callback.log_table(1, "samples", ["text"], [["hello"]])

    fake.log.assert_called_once()
    assert 1 not in callback._pending_tables


@pytest.mark.parametrize(
    "error",
    [ConnectionError("dns failure"), TimeoutError("timed out"), RuntimeError("bad response")],
)
def test_cancel_check_failure_is_retried_on_next_call(error):
    fake = SimpleNamespace(Api=Mock(side_effect=error))
    trainer = SimpleNamespace(cancel_run=Mock())
    callback = SwanLabCallback()
    callback._swanlab = fake
    callback._run_path = "/user/project/run"
    callback._trainer = trainer

    callback.check_if_canceled()
    callback.check_if_canceled()

    assert fake.Api.call_count == 2
    trainer.cancel_run.assert_not_called()


def test_cancel_check_cancels_on_matching_tag():
    run = SimpleNamespace(labels=[{"name": "Cancel"}])
    api = SimpleNamespace(run=Mock(return_value=run))
    fake = SimpleNamespace(Api=Mock(return_value=api))
    trainer = SimpleNamespace(cancel_run=Mock())
    callback = SwanLabCallback()
    callback._swanlab = fake
    callback._run_path = "/user/project/run"
    callback._trainer = trainer

    callback.check_if_canceled()

    trainer.cancel_run.assert_called_once_with("canceled from SwanLab tag")


def test_finalize_error_does_not_escape_or_retry():
    fake = SimpleNamespace(finish=Mock(side_effect=ConnectionError("network down")))
    callback = SwanLabCallback()
    callback._swanlab = fake
    callback._initialized = True

    callback.finalize()
    callback.finalize()

    assert callback.finalized
    fake.finish.assert_called_once()
