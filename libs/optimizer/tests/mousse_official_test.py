"""Parity against the authors' actual optimizer, loaded from a pinned checkout.

Run:
    git clone https://github.com/Anti-Entrophic/Mousse /tmp/mousse-official
    git -C /tmp/mousse-official checkout d00c1bf17790fbe56424ee5567cce80d8e75f4b2
    MOUSSE_REFERENCE_ROOT=/tmp/mousse-official torchrun --standalone --nproc-per-node=2 -m pytest tests/mousse_official_test.py

The unused Triton import is stubbed on CPU/macOS, and torch.compile decorators
run eagerly. The optimizer, covariance, whitening, grafting and NS code remain
unmodified by the loader. Set MOUSSE_REFERENCE_PATCHED=1 to also test the
bug-fixed upstream checkout using patches/mousse-upstream-fixes.patch.
No upstream dependency becomes a runtime dependency of lobotomy.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from lobotomy.optimizer import Mousse
from lobotomy.optimizer.algorithms.mousse import mousse_newton_schulz
from lobotomy.optimizer.algorithms.newton_schulz import zeropower_via_newtonschulz5

REFERENCE_COMMIT = "d00c1bf17790fbe56424ee5567cce80d8e75f4b2"


@pytest.fixture(scope="module")
def official():
    root = os.environ.get("MOUSSE_REFERENCE_ROOT")
    if root is None:
        pytest.skip("Set MOUSSE_REFERENCE_ROOT to the pinned authors' checkout.")
    root = Path(root)
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    assert revision == REFERENCE_COMMIT, (
        "Official parity requires the documented reference revision."
    )
    package = types.ModuleType("_mousse_official")
    package.__path__ = [str(root / "dion" / "dion")]
    triton_module = types.ModuleType("_mousse_official.newton_schulz_triton")

    def unused_triton(*args, **kwargs):
        raise AssertionError("The CPU reference test must not call Triton.")

    triton_module.newton_schulz_triton = unused_triton

    def eager_compile(fn=None, **kwargs):
        return fn if fn is not None else lambda fn: fn

    with patch.dict(
        sys.modules, {package.__name__: package, triton_module.__name__: triton_module}
    ):
        with patch.object(torch, "compile", eager_compile):
            module = importlib.import_module("_mousse_official.mousse")
        yield module


@pytest.mark.parametrize("shape", [(4, 7), (7, 4), (5, 5)])
def test_reference_ns_matches_authors_kernel(official, shape):
    torch.manual_seed(11)
    source = torch.randn(shape)
    actual = mousse_newton_schulz(source, steps=5, eps=1e-8)
    expected = official.zeropower_via_newtonschulz5(source, epsilon=1e-8)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("side, upstream_side", [("both", 0), ("left", 1), ("right", 2)])
@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("shape", [(4, 7), (7, 4)])
@pytest.mark.parametrize("backend", ["reference", "gram"])
def test_multistep_matches_actual_official_optimizer(
    official, reference_ddp, side, upstream_side, nesterov, shape, backend
):
    torch.manual_seed(17)
    model = torch.nn.ParameterList(
        [torch.nn.Parameter(torch.randn(shape)) for _ in range(dist.get_world_size() + 1)]
    )
    expected_params = list(model.parameters())
    actual_params = [torch.nn.Parameter(p.detach().clone()) for p in expected_params]
    owned = dist.get_rank()
    expected = expected_params[owned]
    actual = actual_params[owned]
    ns_hook = None
    if backend == "gram":

        def ns_hook(x, epsilon):
            return zeropower_via_newtonschulz5(x, steps=5, eps=epsilon, method="gram")

    reference = official.Mousse(
        expected_params,
        model=model,
        distributed_mesh=dist.group.WORLD,
        lr=0.03,
        mu=0.8,
        nesterov=nesterov,
        weight_decay=0.02,
        adjust_lr="rms_norm",
        shampoo_epsilon=1e-5,
        shampoo_beta=0.9,
        shampoo_update_freq=3,
        shampoo_alpha=0.125,
        apply_norm=True,
        use_LorR=upstream_side,
        newton_schulz_func=ns_hook,
    )
    optimizer = Mousse(
        actual_params,
        factor_method="eigh",
        preconditioner_precision="float32",
        lr=0.03,
        mu=0.8,
        nesterov=nesterov,
        weight_decay=0.02,
        adjust_lr="rms_norm",
        preconditioner_epsilon=1e-5,
        preconditioner_beta=0.9,
        precondition_frequency=3,
        curvature_exponent=0.125,
        precondition_side=side,
        ns_method=backend,
    )
    for step in range(8):
        for p, q in zip(expected_params, actual_params):
            gradient = torch.randn(shape) * (0.3 + step * 0.1)
            p.grad = gradient.clone()
            q.grad = gradient.clone()
        if side == "right" and os.environ.get("MOUSSE_REFERENCE_PATCHED") != "1":
            # Upstream indexes state['L'] even though right-only never allocates it.
            with pytest.raises(KeyError, match="L"):
                reference.step()
            pytest.xfail("Upstream right-only mode raises KeyError('L') before its update.")
        reference.step()
        optimizer.step()
        # BF16 rounding is upstream behavior; equivalent floating operations
        # can land on opposite sides of a rounding boundary.
        for p, q in zip(actual_params, expected_params):
            torch.testing.assert_close(p, q, rtol=3e-4, atol=1e-5)
        ref_state = reference.state[expected]
        state = optimizer.state[actual]
        torch.testing.assert_close(state["momentum_buffer"], ref_state["momentum"])
        for axis, short in (("left", "L"), ("right", "R")):
            if side in ("both", axis):
                torch.testing.assert_close(state[f"{axis}_covariance"], ref_state[short])
                eigenvalues, _ = ref_state[f"eig_{short}"]
                torch.testing.assert_close(
                    state[f"{axis}_scale"],
                    eigenvalues.pow(-0.125),
                    rtol=3e-5,
                    atol=1e-6,
                )


@pytest.mark.parametrize("side, upstream_side", [("both", 0), ("left", 1), ("right", 2)])
@pytest.mark.parametrize("zero_first", [False, True])
def test_patched_single_process_parity(official, side, upstream_side, zero_first):
    if os.environ.get("MOUSSE_REFERENCE_PATCHED") != "1":
        pytest.skip("Single-process parity requires the upstream bug-fix patch.")
    torch.manual_seed(34)
    model = torch.nn.Linear(5, 3, bias=False)
    p = model.weight
    q = torch.nn.Parameter(p.detach().clone())
    reference = official.Mousse(
        [p],
        model=model,
        lr=0.03,
        shampoo_epsilon=1e-5,
        adjust_lr="rms_norm",
        use_LorR=upstream_side,
        shampoo_update_freq=2,
    )
    optimizer = Mousse(
        [q],
        factor_method="eigh",
        preconditioner_precision="float32",
        lr=0.03,
        precondition_side=side,
        precondition_frequency=2,
    )
    for step in range(5):
        gradient = torch.zeros_like(p) if step == 0 and zero_first else torch.randn_like(p)
        p.grad = gradient.clone()
        q.grad = gradient.clone()
        reference.step()
        optimizer.step()
        assert torch.isfinite(p).all()
        torch.testing.assert_close(p, q, rtol=3e-4, atol=1e-5)


@pytest.fixture(scope="module")
def reference_ddp():
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        pytest.skip("Run official optimizer parity with torchrun --nproc-per-node=2 -m pytest.")
    dist.init_process_group("gloo")
    try:
        yield
    finally:
        dist.destroy_process_group()
