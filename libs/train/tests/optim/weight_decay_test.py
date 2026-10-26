import copy

import pytest
import torch

from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.train.optim import (
    LionConfig,
    MousseConfig,
    MuonConfig,
    OptimConfig,
    SkipStepAdamWConfig,
    SkipStepLionConfig,
)


@pytest.mark.parametrize(
    "config_cls", [SkipStepAdamWConfig, LionConfig, SkipStepLionConfig, MuonConfig, MousseConfig]
)
def test_hyperball_config_and_checkpoint(config_cls):
    config = config_cls(weight_decay_mode="hyperball", lr=0.01)
    config = OptimConfig.from_dict(config.as_config_dict())
    assert config.merge(["weight_decay_mode=none"]).weight_decay_mode == "none"
    model = TransformerConfig.llama_like(
        d_model=16, vocab_size=32, n_layers=1, n_heads=2, hidden_size_multiple_of=8
    ).build()
    optim = config.build(model)
    radii = {name: p.detach().norm().clone() for name, p in model.named_parameters() if p.ndim == 2}

    def step(optimizer):
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        optimizer.step()

    step(optim)
    assert all(group["weight_decay_mode"] == "hyperball" for group in optim.param_groups)
    for name, p in model.named_parameters():
        if p.ndim == 2:
            torch.testing.assert_close(p.norm(), radii[name])
            assert optim.state[p]["hyperball_radius"] == pytest.approx(radii[name].item())

    saved_model = copy.deepcopy(model.state_dict())
    saved_optim = copy.deepcopy(optim.state_dict())
    step(optim)
    expected = copy.deepcopy(model.state_dict())
    model.load_state_dict(saved_model)
    restored = config.build(model)
    restored.load_state_dict(saved_optim)
    step(restored)
    for name, p in model.state_dict().items():
        torch.testing.assert_close(p, expected[name])
