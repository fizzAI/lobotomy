"""Compare the optimizers to their PyTorch equivalents where available.

``SkipStepAdamW`` (with ``weight_decay_mode="adamw"`` and no step skipping)
should be bit-identical to ``torch.optim.AdamW`` via the functional path, and
within float32 rounding (~1e-7) via the full optimizer.

``Muon`` shares the same algorithmic structure as ``torch.optim.Muon`` but uses
different Newton-Schulz coefficients (Polar Express vs quintic) and a different
momentum EMA convention (unnormalized vs normalized). The LR adjustment
strategies map 1:1 (``rms_norm`` == ``match_rms_adamw``, ``spectral_norm`` ==
``spectral_unclamped``). We verify structural equivalence rather than
bit-identity.

Lion has no built-in PyTorch counterpart.
"""

import pytest
import torch
from torch import nn

from lobotomy.optimizer import Muon, SkipStepAdamW, adamw_step
from lobotomy.optimizer.algorithms.adam import init_adam_state
from lobotomy.optimizer.algorithms.muon import MuonAdjustLRStrategy

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_adamw_loop(
    make_optim,
    *,
    steps: int = 20,
    lr: float = 1e-3,
    betas=(0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    seed: int = 42,
    input_size: int = 8,
    output_size: int = 4,
    bias: bool = True,
):
    """Run a short training loop and return final weight + bias tensors.

    ``make_optim`` receives ``(params, lr, betas, eps, weight_decay)`` and
    must return an optimizer with a ``.step()`` method.  For these optimizers
    it should also set ``latest_loss`` / ``latest_grad_norm`` when needed.
    """
    torch.manual_seed(seed)
    w_init = torch.randn(output_size, input_size)
    b_init = torch.randn(output_size) if bias else None

    model = nn.Linear(input_size, output_size, bias=bias)
    model.weight.data.copy_(w_init)
    if bias:
        model.bias.data.copy_(b_init)

    optim = make_optim(model.parameters(), lr, betas, eps, weight_decay)

    for i in range(steps):
        torch.manual_seed(seed + i)
        x = torch.randn(4, input_size)
        loss = model(x).sum()

        if hasattr(optim, "latest_loss"):
            optim.latest_loss = loss.detach()
        if hasattr(optim, "latest_grad_norm"):
            optim.latest_grad_norm = torch.tensor(1.0)

        loss.backward()
        optim.step()
        optim.zero_grad()

    result = {"weight": model.weight.data.clone()}
    if bias:
        result["bias"] = model.bias.data.clone()
    return result


# The step_factor tensor path in SkipStepAdamW introduces ~float32-epsilon
# rounding compared to torch.optim.AdamW's pure-Python-float path.  We use
# allclose with a tight bound to distinguish algorithmic bugs from rounding.
_ADAMW_ATOL = 1e-7


# ---------------------------------------------------------------------------
# SkipStepAdamW vs torch.optim.AdamW (full optimizer)
# ---------------------------------------------------------------------------


class TestAdamWEquivalence:
    """SkipStepAdamW (no skipping, weight_decay_mode='adamw') == torch.optim.AdamW."""

    @staticmethod
    def _make_torch_adamw(params, lr, betas, eps, weight_decay):
        return torch.optim.AdamW(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    @staticmethod
    def _make_prejac_adamw(params, lr, betas, eps, weight_decay):
        return SkipStepAdamW(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            weight_decay_mode="adamw",
        )

    def test_default_hyperparams(self):
        """Default AdamW hyperparameters: lr=1e-3, betas=(0.9,0.999), wd=1e-2."""
        torch_result = _run_adamw_loop(self._make_torch_adamw)
        prejac_result = _run_adamw_loop(self._make_prejac_adamw)
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)
        assert torch.allclose(torch_result["bias"], prejac_result["bias"], atol=_ADAMW_ATOL)

    def test_zero_weight_decay(self):
        """Weight decay = 0 should still match."""
        torch_result = _run_adamw_loop(self._make_torch_adamw, weight_decay=0.0)
        prejac_result = _run_adamw_loop(self._make_prejac_adamw, weight_decay=0.0)
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)
        assert torch.allclose(torch_result["bias"], prejac_result["bias"], atol=_ADAMW_ATOL)

    def test_high_weight_decay(self):
        """Aggressive weight decay."""
        torch_result = _run_adamw_loop(self._make_torch_adamw, weight_decay=0.1)
        prejac_result = _run_adamw_loop(self._make_prejac_adamw, weight_decay=0.1)
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)
        assert torch.allclose(torch_result["bias"], prejac_result["bias"], atol=_ADAMW_ATOL)

    def test_high_lr(self):
        """Larger learning rate."""
        torch_result = _run_adamw_loop(self._make_torch_adamw, lr=0.01)
        prejac_result = _run_adamw_loop(self._make_prejac_adamw, lr=0.01)
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)
        assert torch.allclose(torch_result["bias"], prejac_result["bias"], atol=_ADAMW_ATOL)

    def test_custom_betas(self):
        """Non-default beta values."""
        torch_result = _run_adamw_loop(self._make_torch_adamw, betas=(0.95, 0.99))
        prejac_result = _run_adamw_loop(self._make_prejac_adamw, betas=(0.95, 0.99))
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)
        assert torch.allclose(torch_result["bias"], prejac_result["bias"], atol=_ADAMW_ATOL)

    def test_no_bias(self):
        """Model without bias."""
        torch_result = _run_adamw_loop(self._make_torch_adamw, bias=False)
        prejac_result = _run_adamw_loop(self._make_prejac_adamw, bias=False)
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)

    def test_large_model(self):
        """Larger parameter count."""
        torch_result = _run_adamw_loop(
            self._make_torch_adamw,
            input_size=128,
            output_size=256,
            steps=10,
        )
        prejac_result = _run_adamw_loop(
            self._make_prejac_adamw,
            input_size=128,
            output_size=256,
            steps=10,
        )
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)
        assert torch.allclose(torch_result["bias"], prejac_result["bias"], atol=_ADAMW_ATOL)

    def test_many_steps(self):
        """Run for 100 steps to accumulate bias correction state."""
        torch_result = _run_adamw_loop(self._make_torch_adamw, steps=100)
        prejac_result = _run_adamw_loop(self._make_prejac_adamw, steps=100)
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)
        assert torch.allclose(torch_result["bias"], prejac_result["bias"], atol=_ADAMW_ATOL)

    def test_single_step(self):
        """Just one step."""
        torch_result = _run_adamw_loop(self._make_torch_adamw, steps=1)
        prejac_result = _run_adamw_loop(self._make_prejac_adamw, steps=1)
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)
        assert torch.allclose(torch_result["bias"], prejac_result["bias"], atol=_ADAMW_ATOL)

    def test_high_epsilon(self):
        """Larger epsilon value."""
        torch_result = _run_adamw_loop(self._make_torch_adamw, eps=1e-4)
        prejac_result = _run_adamw_loop(self._make_prejac_adamw, eps=1e-4)
        assert torch.allclose(torch_result["weight"], prejac_result["weight"], atol=_ADAMW_ATOL)
        assert torch.allclose(torch_result["bias"], prejac_result["bias"], atol=_ADAMW_ATOL)


# ---------------------------------------------------------------------------
# adamw_step functional equivalence (bit-identical)
# ---------------------------------------------------------------------------


class TestAdamWStepFunctional:
    """Test the ``adamw_step`` helper function directly against torch AdamW state.

    These use the pure-Python-float path (no step_factor tensor), so results
    are expected to be bit-identical.
    """

    def test_functional_step_matches(self):
        """One call to adamw_step produces the same result as one torch AdamW step."""
        torch.manual_seed(0)
        w = torch.randn(4, 8)
        grad = torch.randn(4, 8)

        lr, beta1, beta2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 1e-2

        # --- torch reference ---
        p_torch = w.clone().requires_grad_(True)
        p_torch.grad = grad.clone()
        opt_torch = torch.optim.AdamW(
            [p_torch], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=wd
        )
        opt_torch.step()

        # --- prejac functional ---
        p_prejac = w.clone()
        state = {}
        init_adam_state(state, p_prejac, step_key="step")
        step_factor = torch.tensor(1.0)
        adamw_step(
            p_prejac,
            grad,
            lr=lr,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=wd,
            moment1_ema=state["moment1_ema"],
            moment2_ema=state["moment2_ema"],
            step=state["step"],
            step_factor=step_factor,
            weight_decay_mode="adamw",
        )

        assert torch.equal(p_torch.data, p_prejac), (
            f"Functional adamw_step differs from torch AdamW: "
            f"max diff = {(p_torch.data - p_prejac).abs().max().item()}"
        )

    def test_functional_multi_step(self):
        """Run 20 functional steps and compare against torch AdamW."""
        torch.manual_seed(42)
        w = torch.randn(4, 8)

        lr, beta1, beta2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 1e-2

        # torch reference
        p_torch = w.clone().requires_grad_(True)
        opt_torch = torch.optim.AdamW(
            [p_torch], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=wd
        )

        # prejac functional
        p_prejac = w.clone()
        state = {}
        init_adam_state(state, p_prejac, step_key="step")
        step_factor = torch.tensor(1.0)

        for i in range(20):
            torch.manual_seed(i)
            grad = torch.randn_like(w)

            # torch step
            p_torch.grad = grad.clone()
            opt_torch.step()
            opt_torch.zero_grad()

            # prejac functional step
            adamw_step(
                p_prejac,
                grad,
                lr=lr,
                betas=(beta1, beta2),
                eps=eps,
                weight_decay=wd,
                moment1_ema=state["moment1_ema"],
                moment2_ema=state["moment2_ema"],
                step=state["step"],
                step_factor=step_factor,
                weight_decay_mode="adamw",
            )
            state["step"] += 1

        assert torch.equal(p_torch.data, p_prejac), (
            f"After 20 steps, max diff = {(p_torch.data - p_prejac).abs().max().item()}"
        )

    def test_functional_zero_weight_decay(self):
        """Functional step with weight_decay=0."""
        torch.manual_seed(7)
        w = torch.randn(4, 8)
        grad = torch.randn(4, 8)

        p_torch = w.clone().requires_grad_(True)
        p_torch.grad = grad.clone()
        opt_torch = torch.optim.AdamW(
            [p_torch], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0
        )
        opt_torch.step()

        p_prejac = w.clone()
        state = {}
        init_adam_state(state, p_prejac, step_key="step")
        adamw_step(
            p_prejac,
            grad,
            lr=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
            moment1_ema=state["moment1_ema"],
            moment2_ema=state["moment2_ema"],
            step=state["step"],
            step_factor=torch.tensor(1.0),
            weight_decay_mode="adamw",
        )

        assert torch.equal(p_torch.data, p_prejac)


# ---------------------------------------------------------------------------
# Multiple parameter groups
# ---------------------------------------------------------------------------


class TestMultiParamGroup:
    """Test equivalence with multiple parameter groups (different hyperparams)."""

    def test_two_groups_different_lr(self):
        """Two param groups with different learning rates."""
        torch.manual_seed(42)
        w1 = torch.randn(4, 8)
        w2 = torch.randn(2, 4)

        # torch
        p1_t = w1.clone().requires_grad_(True)
        p2_t = w2.clone().requires_grad_(True)
        opt_t = torch.optim.AdamW(
            [
                {"params": [p1_t], "lr": 1e-3, "weight_decay": 0.01},
                {"params": [p2_t], "lr": 5e-4, "weight_decay": 0.02},
            ],
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        # prejac
        p1_p = w1.clone().requires_grad_(True)
        p2_p = w2.clone().requires_grad_(True)
        opt_p = SkipStepAdamW(
            [
                {"params": [p1_p], "lr": 1e-3, "weight_decay": 0.01},
                {"params": [p2_p], "lr": 5e-4, "weight_decay": 0.02},
            ],
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay_mode="adamw",
        )

        for i in range(10):
            torch.manual_seed(i)
            x = torch.randn(3, 8)
            loss_t = (x @ p1_t.T @ p2_t.T).sum()
            loss_t.backward()
            opt_t.step()
            opt_t.zero_grad()

            torch.manual_seed(i)
            x = torch.randn(3, 8)
            loss_p = (x @ p1_p.T @ p2_p.T).sum()
            opt_p.latest_loss = loss_p.detach()
            opt_p.latest_grad_norm = torch.tensor(1.0)
            loss_p.backward()
            opt_p.step()
            opt_p.zero_grad()

        assert torch.allclose(p1_t.data, p1_p.data, atol=_ADAMW_ATOL)
        assert torch.allclose(p2_t.data, p2_p.data, atol=_ADAMW_ATOL)


# ---------------------------------------------------------------------------
# Skip-step behavior
# ---------------------------------------------------------------------------


class TestSkipStepBehavior:
    """Verify the skip-step mechanism works correctly."""

    def test_no_skip_with_stable_loss(self):
        """With stable loss values, no steps should be skipped."""
        torch.manual_seed(42)
        model = nn.Linear(8, 4)
        opt = SkipStepAdamW(
            model.parameters(),
            lr=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=1e-2,
            weight_decay_mode="adamw",
        )

        skipped_count = 0
        for i in range(30):
            torch.manual_seed(i)
            x = torch.randn(4, 8)
            loss = model(x).sum()
            loss.backward()
            opt.latest_loss = loss.detach()
            opt.latest_grad_norm = torch.tensor(1.0)
            opt.step()
            opt.zero_grad()
            if opt.step_skipped.item() > 0.5:
                skipped_count += 1

        # With stable loss, no steps should be skipped after the warmup period.
        assert skipped_count == 0, f"Expected 0 skipped steps, got {skipped_count}"

    def test_skip_on_loss_spike(self):
        """A massive loss spike should trigger a skip."""
        torch.manual_seed(42)
        model = nn.Linear(8, 4)
        opt = SkipStepAdamW(
            model.parameters(),
            lr=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=1e-2,
            weight_decay_mode="adamw",
            rolling_interval_length=8,
            sigma_factor=3,
        )

        # Phase 1: build up rolling stats with stable loss values
        for i in range(15):
            torch.manual_seed(i)
            x = torch.randn(4, 8)
            loss = model(x).sum()
            loss.backward()
            opt.latest_loss = loss.detach()
            opt.latest_grad_norm = torch.tensor(1.0)
            opt.step()
            opt.zero_grad()

        # Phase 2: inject a huge spike
        torch.manual_seed(99)
        x = torch.randn(4, 8)
        w_before = model.weight.data.clone()
        loss = model(x).sum()
        loss.backward()
        opt.latest_loss = loss.detach() * 1000  # spike
        opt.latest_grad_norm = torch.tensor(1000.0)
        opt.step()
        opt.zero_grad()

        assert opt.step_skipped.item() > 0.5, "Expected the spike to be skipped"
        assert torch.equal(w_before, model.weight.data), "Skipped step should not change params"

    def test_params_unchanged_after_skip(self):
        """After a skip, parameters must be exactly the same as before."""
        torch.manual_seed(42)
        model = nn.Linear(8, 4)
        opt = SkipStepAdamW(
            model.parameters(),
            lr=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=1e-2,
            weight_decay_mode="adamw",
            rolling_interval_length=8,
            sigma_factor=3,
        )

        # Build stats
        for i in range(15):
            torch.manual_seed(i)
            x = torch.randn(4, 8)
            loss = model(x).sum()
            loss.backward()
            opt.latest_loss = loss.detach()
            opt.latest_grad_norm = torch.tensor(1.0)
            opt.step()
            opt.zero_grad()

        w_before = model.weight.data.clone()
        b_before = model.bias.data.clone()

        # Spike
        torch.manual_seed(99)
        x = torch.randn(4, 8)
        loss = model(x).sum()
        loss.backward()
        opt.latest_loss = loss.detach() * 1000
        opt.latest_grad_norm = torch.tensor(1000.0)
        opt.step()
        opt.zero_grad()

        assert torch.equal(w_before, model.weight.data)
        assert torch.equal(b_before, model.bias.data)


# ---------------------------------------------------------------------------
# Miscellaneous edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and corner conditions."""

    def test_tiny_model(self):
        """Single scalar parameter."""
        torch.manual_seed(0)
        w = torch.tensor([3.0])

        # torch
        p_t = w.clone().requires_grad_(True)
        opt_t = torch.optim.AdamW([p_t], lr=1e-3, weight_decay=0.01)

        # prejac
        p_p = w.clone().requires_grad_(True)
        opt_p = SkipStepAdamW([p_p], lr=1e-3, weight_decay=0.01, weight_decay_mode="adamw")

        for i in range(10):
            loss_t = (p_t * 2.0).sum()
            loss_t.backward()
            opt_t.step()
            opt_t.zero_grad()

            loss_p = (p_p * 2.0).sum()
            opt_p.latest_loss = loss_p.detach()
            opt_p.latest_grad_norm = torch.tensor(1.0)
            loss_p.backward()
            opt_p.step()
            opt_p.zero_grad()

        assert torch.allclose(p_t.data, p_p.data, atol=_ADAMW_ATOL)

    def test_frozen_parameters(self):
        """Parameters with requires_grad=False should be skipped."""
        torch.manual_seed(42)
        model = nn.Linear(8, 4)
        model.weight.requires_grad_(False)  # freeze weight

        opt = SkipStepAdamW(
            model.parameters(), lr=1e-3, weight_decay=0.01, weight_decay_mode="adamw"
        )
        w_before = model.weight.data.clone()

        for i in range(5):
            torch.manual_seed(i)
            x = torch.randn(4, 8)
            loss = model(x).sum()
            opt.latest_loss = loss.detach()
            opt.latest_grad_norm = torch.tensor(1.0)
            loss.backward()
            opt.step()
            opt.zero_grad()

        assert torch.equal(model.weight.data, w_before), "Frozen weight should not change"

    def test_state_dict_preserves_adam_state(self):
        """After state_dict roundtrip, the Adam moments should be preserved."""
        torch.manual_seed(42)
        model = nn.Linear(8, 4)
        opt = SkipStepAdamW(
            model.parameters(),
            lr=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=1e-2,
            weight_decay_mode="adamw",
        )

        # Build up some state
        for i in range(5):
            torch.manual_seed(i)
            x = torch.randn(4, 8)
            loss = model(x).sum()
            opt.latest_loss = loss.detach()
            opt.latest_grad_norm = torch.tensor(1.0)
            loss.backward()
            opt.step()
            opt.zero_grad()

        sd = opt.state_dict()

        # Capture live state
        params = list(opt.param_groups[0]["params"])
        saved_moment1 = [opt.state[p]["moment1_ema"].clone() for p in params]
        saved_moment2 = [opt.state[p]["moment2_ema"].clone() for p in params]
        saved_step = [opt.state[p]["step"] for p in params]

        # Restore into fresh model
        model2 = nn.Linear(8, 4)
        model2.weight.data.copy_(model.weight.data.clone())
        model2.bias.data.copy_(model.bias.data.clone())
        opt2 = SkipStepAdamW(
            model2.parameters(),
            lr=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=1e-2,
            weight_decay_mode="adamw",
        )
        opt2.load_state_dict(sd)

        params2 = list(opt2.param_groups[0]["params"])
        for i, p in enumerate(params2):
            assert torch.equal(saved_moment1[i], opt2.state[p]["moment1_ema"]), (
                f"moment1_ema not preserved for param {i}"
            )
            assert torch.equal(saved_moment2[i], opt2.state[p]["moment2_ema"]), (
                f"moment2_ema not preserved for param {i}"
            )
            assert saved_step[i] == opt2.state[p]["step"], (
                f"step counter not preserved for param {i}"
            )


# ---------------------------------------------------------------------------
# Muon vs torch.optim.Muon
# ---------------------------------------------------------------------------
# prejac Muon and torch.optim.Muon share the same algorithmic structure but
# differ in two ways:
#   1. Newton-Schulz coefficients: prejac uses Polar Express (per-iteration
#      coefficients), torch uses the original quintic (same coefficients for
#      all iterations). Both converge to the orthogonal polar factor.
#   2. Momentum EMA: prejac uses unnormalized buf = mu*buf + grad, torch uses
#      normalized buf = mu*buf + (1-mu)*grad.
#
# The LR adjustment strategies map 1:1:
#   prejac rms_norm       == torch match_rms_adamw   (0.2 * sqrt(max(A, B)))
#   prejac spectral_norm  == torch spectral_unclamped (sqrt(A / B))
#
# We verify structural properties rather than bit-identity.


class TestMuonEquivalence:
    """Structural comparison between prejac Muon and torch.optim.Muon."""

    def test_weight_decay_is_decoupled(self):
        """Both should apply p *= 1 - lr * wd before the update."""
        torch.manual_seed(42)
        w = torch.randn(4, 8)
        lr, wd = 0.02, 0.1

        # With zero gradient, only weight decay should apply
        # p_after = p * (1 - lr * wd)
        expected = w * (1 - lr * wd)

        # torch
        p_t = w.clone().requires_grad_(True)
        p_t.grad = torch.zeros_like(w)
        opt_t = torch.optim.Muon(
            [p_t],
            lr=lr,
            weight_decay=wd,
            momentum=0.0,
            nesterov=False,
            adjust_lr_fn="match_rms_adamw",
        )
        opt_t.step()

        # prejac
        p_p = w.clone().requires_grad_(True)
        p_p.grad = torch.zeros_like(w)
        opt_p = Muon(
            [{"params": [p_p], "algorithm": "muon"}],
            lr=lr,
            weight_decay=wd,
            mu=0.0,
            nesterov=False,
            adjust_lr="rms_norm",
        )
        opt_p.step()

        # Both should match the expected decay exactly
        assert torch.allclose(p_t.data, expected, atol=1e-6), (
            f"torch weight decay: max diff = {(p_t.data - expected).abs().max().item()}"
        )
        assert torch.allclose(p_p.data, expected, atol=1e-6), (
            f"prejac weight decay: max diff = {(p_p.data - expected).abs().max().item()}"
        )

    @pytest.mark.parametrize("shape", [(4, 8), (8, 4), (16, 16)])
    def test_lr_adjustment_matches(self, shape):
        """prejac rms_norm == torch match_rms_adamw, spectral_norm == spectral_unclamped."""
        import math

        from torch.optim._muon import _adjust_lr as _torch_adjust_lr

        from lobotomy.optimizer.algorithms.muon import muon_lr_adjust_ratio as _prejac_lr_ratio

        A, B = shape

        # match_rms_adamw / rms_norm: 0.2 * sqrt(max(A, B))
        expected_rms = 0.2 * math.sqrt(max(A, B))
        # spectral_unclamped / spectral_norm: sqrt(A / B)
        expected_spectral = math.sqrt(A / B)

        # torch
        torch_rms = _torch_adjust_lr(1.0, "match_rms_adamw", shape)
        torch_spectral = _torch_adjust_lr(1.0, "spectral_unclamped", shape)

        # prejac
        p = torch.empty(*shape)
        prejac_rms = _prejac_lr_ratio(p, MuonAdjustLRStrategy.rms_norm)
        prejac_spectral = _prejac_lr_ratio(p, MuonAdjustLRStrategy.spectral_norm)

        assert abs(torch_rms - expected_rms) < 1e-6
        assert abs(torch_spectral - expected_spectral) < 1e-6
        assert abs(prejac_rms - expected_rms) < 1e-6
        assert abs(prejac_spectral - expected_spectral) < 1e-6

    def test_nesterov_updates_differ_from_plain(self):
        """Nesterov and plain momentum should produce different updates with varying gradients."""
        torch.manual_seed(42)
        w = torch.randn(8, 16)

        # prejac: plain vs nesterov (use varying gradients so momentum matters)
        p_plain = w.clone().requires_grad_(True)
        p_nest = w.clone().requires_grad_(True)
        opt_plain = Muon(
            [{"params": [p_plain], "algorithm": "muon"}],
            lr=0.02,
            weight_decay=0.0,
            mu=0.95,
            nesterov=False,
            adjust_lr="rms_norm",
        )
        opt_nest = Muon(
            [{"params": [p_nest], "algorithm": "muon"}],
            lr=0.02,
            weight_decay=0.0,
            mu=0.95,
            nesterov=True,
            adjust_lr="rms_norm",
        )
        for _ in range(5):
            # Varying gradients so momentum buffer has a different history
            grad = torch.randn_like(w) * (1 + torch.randn(1).item())
            p_plain.grad = grad.clone()
            p_nest.grad = grad.clone()
            opt_plain.step()
            opt_nest.step()
        assert not torch.allclose(p_plain.data, p_nest.data, atol=1e-6), (
            "prejac: nesterov and plain momentum should differ with varying gradients"
        )

        # torch: same test
        p_plain2 = w.clone().requires_grad_(True)
        p_nest2 = w.clone().requires_grad_(True)
        opt_plain2 = torch.optim.Muon(
            [p_plain2],
            lr=0.02,
            weight_decay=0.0,
            momentum=0.95,
            nesterov=False,
            adjust_lr_fn="match_rms_adamw",
        )
        opt_nest2 = torch.optim.Muon(
            [p_nest2],
            lr=0.02,
            weight_decay=0.0,
            momentum=0.95,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw",
        )
        torch.manual_seed(42)
        for _ in range(5):
            grad = torch.randn_like(w) * (1 + torch.randn(1).item())
            p_plain2.grad = grad.clone()
            p_nest2.grad = grad.clone()
            opt_plain2.step()
            opt_nest2.step()
        assert not torch.allclose(p_plain2.data, p_nest2.data, atol=1e-6), (
            "torch: nesterov and plain momentum should differ with varying gradients"
        )

    def test_convergence_on_quadratic(self):
        """Both optimizers should converge on a simple quadratic loss."""
        torch.manual_seed(42)
        target = torch.randn(4, 8)

        for name, make_optim in [
            (
                "torch",
                lambda p: torch.optim.Muon(
                    [p],
                    lr=0.02,
                    weight_decay=0.0,
                    momentum=0.95,
                    nesterov=True,
                    adjust_lr_fn="match_rms_adamw",
                ),
            ),
            (
                "prejac",
                lambda p: Muon(
                    [{"params": [p], "algorithm": "muon"}],
                    lr=0.02,
                    weight_decay=0.0,
                    mu=0.95,
                    nesterov=True,
                    adjust_lr="rms_norm",
                ),
            ),
        ]:
            p = torch.randn(4, 8, requires_grad=True)
            opt = make_optim(p)

            initial_loss = 0.5 * (p - target).square().sum().item()
            for _ in range(500):
                loss = 0.5 * (p - target).square().sum()
                loss.backward()
                opt.step()
                opt.zero_grad()

            final_loss = 0.5 * (p - target).square().sum().item()
            assert final_loss < initial_loss, (
                f"{name}: Muon should reduce loss on quadratic (initial={initial_loss:.4f}, final={final_loss:.4f})"
            )

    def test_momentum_accumulates_gradient_history(self):
        """A persistent Muon buffer must retain earlier gradients."""
        torch.manual_seed(42)
        initial = torch.randn(4, 8)
        p_no_momentum = initial.clone().requires_grad_(True)
        p_momentum = initial.clone().requires_grad_(True)
        no_momentum = Muon(
            [p_no_momentum], lr=0.02, weight_decay=0.0, mu=0.0, nesterov=False, adjust_lr=None
        )
        momentum = Muon(
            [p_momentum], lr=0.02, weight_decay=0.0, mu=0.95, nesterov=False, adjust_lr=None
        )
        first_grad = torch.randn_like(initial)
        second_grad = torch.randn_like(initial)

        for grad in (first_grad, second_grad):
            p_no_momentum.grad = grad.clone()
            p_momentum.grad = grad.clone()
            no_momentum.step()
            momentum.step()

        torch.testing.assert_close(no_momentum.state[p_no_momentum]["momentum_buffer"], second_grad)
        torch.testing.assert_close(
            momentum.state[p_momentum]["momentum_buffer"],
            0.95 * first_grad + second_grad,
        )
        assert not torch.allclose(p_no_momentum, p_momentum)

    def test_adamw_fallback_for_non_matrix_params(self):
        """prejac Muon routes non-matrix params to AdamW; torch raises an error."""
        torch.manual_seed(42)

        # torch Muon should reject 1D params
        with pytest.raises(ValueError, match="2D"):
            torch.optim.Muon([torch.nn.Parameter(torch.randn(4))], lr=0.02)

        # prejac Muon should handle them via AdamW routing
        model = nn.Linear(8, 4, bias=True)
        groups = [
            {"params": [model.weight], "algorithm": "muon"},
            {"params": [model.bias], "algorithm": "adamw"},
        ]
        opt = Muon(groups, lr=0.02, weight_decay=0.1)
        torch.manual_seed(0)
        x = torch.randn(4, 8)
        model(x).sum().backward()
        opt.step()
        opt.zero_grad()
        # Should complete without error
