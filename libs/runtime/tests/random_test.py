import random

import numpy as np
import pytest
import torch

from lobotomy.runtime.accelerator import resolve
from lobotomy.runtime.random import EnvRngStates, LibRngState, seed_all


def test_seed_all_reproduces_sequences():
    seed_all(1234)
    py = [random.random() for _ in range(3)]
    np_out = np.random.rand(3).tolist()
    torch_out = torch.rand(3).tolist()

    seed_all(1234)
    assert [random.random() for _ in range(3)] == py
    assert np.random.rand(3).tolist() == np_out
    assert torch.rand(3).tolist() == torch_out


def test_rng_state_capture_and_restore_reproduces_sequences():
    seed_all(7)
    state = EnvRngStates.current_state()

    expected_py = [random.random() for _ in range(2)]
    expected_np = np.random.rand(2).tolist()
    expected_torch = torch.rand(2).tolist()

    seed_all(99)
    assert state.restore() is True

    assert [random.random() for _ in range(2)] == expected_py
    assert np.random.rand(2).tolist() == expected_np
    assert torch.rand(2).tolist() == expected_torch


def test_capture_includes_the_accelerator_state_when_the_device_keeps_one():
    seed_all(5)
    accelerator = resolve()
    state = EnvRngStates.current_state()

    if accelerator.get_rng_state() is None:
        assert state.accelerator is None
    else:
        assert state.accelerator is not None
        assert state.accelerator.version == accelerator.rng_version()


def test_a_version_mismatch_drops_the_accelerator_state_without_failing_the_restore():
    seed_all(5)
    accelerator = resolve()
    if accelerator.get_rng_state() is None:
        pytest.skip("the default accelerator keeps no RNG state")

    state = EnvRngStates.current_state()
    assert state.accelerator is not None
    state.accelerator = LibRngState(version=(-1, -1), state=state.accelerator.state)

    assert state.restore() is False


def test_restore_reports_version_mismatch_without_restoring():
    seed_all(3)
    state = EnvRngStates.current_state()
    corrupted = EnvRngStates(
        python=LibRngState(version=(-1, -1), state=state.python.state),
        numpy=state.numpy,
        torch=state.torch,
        accelerator=state.accelerator,
    )

    expected = [random.random() for _ in range(2)]
    assert corrupted.restore() is False
    assert [random.random() for _ in range(2)] != expected


def test_env_rng_states_round_trip_through_dict():
    seed_all(11)
    state = EnvRngStates.current_state()
    rebuilt = EnvRngStates.from_dict(
        {
            "python": {"version": list(state.python.version), "state": state.python.state},
            "numpy": {"version": list(state.numpy.version), "state": state.numpy.state},
            "torch": {"version": list(state.torch.version), "state": state.torch.state},
            "accelerator": None
            if state.accelerator is None
            else {
                "version": None
                if state.accelerator.version is None
                else list(state.accelerator.version),
                "state": state.accelerator.state,
            },
        }
    )
    assert tuple(rebuilt.python.version) == state.python.version
    assert tuple(rebuilt.numpy.version) == state.numpy.version
    assert tuple(rebuilt.torch.version) == state.torch.version
    assert rebuilt.accelerator == state.accelerator


def test_env_rng_states_still_read_the_pre_accelerator_cuda_key():
    """Checkpoints written before the accelerator layer keyed this state "cuda"."""
    rebuilt = EnvRngStates.from_dict(
        {
            "python": {"version": [3, 12], "state": None},
            "numpy": {"version": [1, 26], "state": None},
            "torch": {"version": [2, 14], "state": None},
            "cuda": {"version": [12, 4], "state": None},
        }
    )

    assert rebuilt.accelerator == LibRngState(version=(12, 4), state=None)
