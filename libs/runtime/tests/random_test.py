import random

import numpy as np
import torch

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


def test_restore_reports_version_mismatch_without_restoring():
    seed_all(3)
    state = EnvRngStates.current_state()
    corrupted = EnvRngStates(
        python=LibRngState(version=(-1, -1), state=state.python.state),
        numpy=state.numpy,
        torch=state.torch,
        cuda=state.cuda,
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
            "cuda": None
            if state.cuda is None
            else {
                "version": list(state.cuda.version),
                "state": state.cuda.state,
            },
        }
    )
    assert tuple(rebuilt.python.version) == state.python.version
    assert tuple(rebuilt.numpy.version) == state.numpy.version
    assert tuple(rebuilt.torch.version) == state.torch.version
