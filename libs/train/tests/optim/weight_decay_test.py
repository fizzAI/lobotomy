import copy
from dataclasses import replace

import pytest
import torch
from torch import nn

from lobotomy.modeling.nn.attention import AttentionType
from lobotomy.modeling.nn.attention.dynamic_conv import DynamicConvConfig
from lobotomy.modeling.nn.param import mark_hyperball_exempt
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.train.optim import (
    LionConfig,
    MousseConfig,
    MuonConfig,
    OptimConfig,
    OptimGroupOverride,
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


def _build_vha_model():
    def add_virtual_heads(block):
        mixer = replace(
            block.sequence_mixer,
            name=AttentionType.virtual,
            virtual_expansion=2,
            postmix_rank=2,
            dynamic_conv=DynamicConvConfig(rank=4),
        )
        return replace(block, sequence_mixer=mixer)

    model = TransformerConfig.llama_like(
        d_model=32,
        vocab_size=64,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
        hidden_size_multiple_of=8,
        block_mods={0: add_virtual_heads},
    ).build()
    model.init_weights()
    return model


def test_hyperball_exempts_zero_initialized_matrices():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.regular = nn.Parameter(torch.randn(4, 4))
            self.grow = nn.Parameter(torch.zeros(4, 4))
            mark_hyperball_exempt(self, "grow")

    model = Model()
    config = MuonConfig(weight_decay_mode="hyperball")
    groups = config.build_groups_from_overrides(
        model,
        [OptimGroupOverride(["regular", "grow"], {"algorithm": "muon"})],
        strict=True,
    )

    assert [group["params"] for group in groups] == [[model.regular], [model.grow]]
    assert groups[0].get("weight_decay_mode", config.weight_decay_mode) == "hyperball"
    assert groups[1]["weight_decay_mode"] == "none"


def test_hyperball_exempt_ignore():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.regular = nn.Parameter(torch.randn(4, 4))
            self.grow = nn.Parameter(torch.zeros(4, 4))
            mark_hyperball_exempt(self, "grow")

    model = Model()
    config = MuonConfig(weight_decay_mode="hyperball", hyperball_exempt_ignore=["*grow"])
    groups = config.build_groups_from_overrides(
        model,
        [OptimGroupOverride(["regular", "grow"], {"algorithm": "muon"})],
        strict=True,
    )

    assert len(groups) == 1
    assert groups[0]["params"] == [model.regular, model.grow]
    assert groups[0].get("weight_decay_mode", config.weight_decay_mode) == "hyperball"


@pytest.mark.parametrize("ignore", [None, ["blocks.0.attention.postmix_b"]])
def test_hyperball_learns_zero_initialized_matrices(ignore):
    model = _build_vha_model()
    optim = MuonConfig(
        weight_decay_mode="hyperball", lr=0.02, hyperball_exempt_ignore=ignore
    ).build(model)
    params = dict(model.named_parameters())
    names = [
        "blocks.0.attention.postmix_b",
        "blocks.0.attention.dynamic_conv_q.proj_out",
    ]
    assert all(params[name].count_nonzero() == 0 for name in names)

    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optim.step()

    for name in names:
        parameter = params[name]
        group = next(
            group
            for group in optim.param_groups
            if any(candidate is parameter for candidate in group["params"])
        )
        if ignore is not None and name in ignore:
            assert parameter.count_nonzero() == 0
            assert group["weight_decay_mode"] == "hyperball"
        else:
            assert parameter.count_nonzero() > 0
            assert group["weight_decay_mode"] == "none"


def test_hyperball_exempt_ignore_applies_to_resumed_matrix():
    model = _build_vha_model()
    parameter = dict(model.named_parameters())["blocks.0.attention.postmix_b"]
    with torch.no_grad():
        parameter.normal_()
    before = parameter.detach().clone()

    optim = MuonConfig(
        weight_decay_mode="hyperball",
        lr=0.02,
        hyperball_exempt_ignore=["blocks.0.attention.postmix_b"],
    ).build(model)
    group = next(
        group for group in optim.param_groups if any(p is parameter for p in group["params"])
    )
    assert group["weight_decay_mode"] == "hyperball"

    for candidate in model.parameters():
        candidate.grad = torch.ones_like(candidate)
    optim.step()

    assert not torch.equal(parameter, before)
    assert optim.state[parameter]["hyperball_radius"] == pytest.approx(before.norm().item())
