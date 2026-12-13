from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lobotomy.modeling.nn.hf import validation


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        attention = torch.nn.Identity()
        attention.window_size = (3, 0)
        block = torch.nn.Module()
        block.attention = attention
        self.blocks = torch.nn.ModuleDict({"0": block})
        self.config = SimpleNamespace(torch_dtype=torch.float32)
        self.residual_dtype = None

    def forward(self, input_ids):
        return self.blocks["0"].attention(input_ids.float().unsqueeze(-1))


@pytest.mark.parametrize(("revision", "trust"), [(None, True), ("pinned-revision", False)])
def test_shared_validation_loading_and_hook_cleanup(monkeypatch, revision, trust):
    core, hf = ToyModel(), ToyModel()
    hf_config = SimpleNamespace(auto_map={"AutoModelForCausalLM": "remote.Model"})
    hf_forward = hf.forward
    monkeypatch.setattr(
        hf, "forward", lambda input_ids: SimpleNamespace(logits=hf_forward(input_ids))
    )
    config_loader = Mock(return_value=hf_config)
    model_loader = Mock(return_value=hf)
    monkeypatch.setattr(validation.AutoConfig, "from_pretrained", config_loader)
    monkeypatch.setattr(validation.AutoModelForCausalLM, "from_pretrained", model_loader)
    _, hf_logits, logits, core_state, hf_state = validation.run_validation_forwards(
        "local-checkpoint",
        core,
        8,
        debug=True,
        dtype=torch.float32,
        hf_revision=revision,
        trust_remote_code=trust,
        sliding_window=8,
    )
    torch.testing.assert_close(logits, hf_logits)
    assert core_state
    assert hf_state
    assert config_loader.call_args.kwargs["trust_remote_code"] is trust
    assert model_loader.call_args.kwargs["trust_remote_code"] is trust
    assert config_loader.call_args.kwargs["sliding_window"] == 8
    if revision is not None:
        assert config_loader.call_args.kwargs["revision"] == revision
        assert model_loader.call_args.kwargs["revision"] == revision
    assert core.blocks["0"].attention.window_size == (7, 0)
    assert all(not module._forward_hooks for model in (core, hf) for module in model.modules())


def test_shared_validation_removes_hooks_on_failure(monkeypatch):
    core, hf = ToyModel(), ToyModel()
    monkeypatch.setattr(hf, "forward", Mock(side_effect=RuntimeError("forward failed")))
    monkeypatch.setattr(
        validation.AutoConfig, "from_pretrained", Mock(return_value=SimpleNamespace(auto_map={}))
    )
    monkeypatch.setattr(validation.AutoModelForCausalLM, "from_pretrained", Mock(return_value=hf))
    with pytest.raises(RuntimeError, match="forward failed"):
        validation.run_validation_forwards("local", core, 8, debug=True)
    assert all(not module._forward_hooks for model in (core, hf) for module in model.modules())
