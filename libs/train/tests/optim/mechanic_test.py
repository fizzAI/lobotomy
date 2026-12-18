import copy

import pytest
import torch

from lobotomy.modeling.distributed.checkpoint import (
    load_model_and_optim_state,
    save_model_and_optim_state,
)
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.optimizer import MechanicAdamW as PrejacMechanicAdamW
from lobotomy.optimizer import MechanicMuon as PrejacMechanicMuon
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import (
    MechanicAdamWConfig,
    MechanicMuonConfig,
    OptimConfig,
    OptimGroupOverride,
)


def _model(tied=False):
    return TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        hidden_size_multiple_of=8,
        tie_word_embeddings=tied,
    ).build()


def _config(variant, **kwargs):
    if variant == "mechanic_muon":
        return MechanicMuonConfig(ns_method="standard", **kwargs)
    return MechanicAdamWConfig(dtype=DType.float32, **kwargs)


def _step(model, optim):
    optim.zero_grad(set_to_none=True)
    model(torch.tensor([[1, 2, 3, 4]])).float().square().mean().backward()
    optim.step()


@pytest.mark.parametrize("variant", ["mechanic_adamw", "mechanic_muon"])
@pytest.mark.parametrize("tied", [False, True])
def test_mechanic_config_and_parameter_routing(variant, tied):
    config = _config(variant, mechanic_betas=(0.9, 0.99))
    config = OptimConfig.from_dict({"type": variant, **config.as_dict()})
    expected_class = MechanicMuonConfig if variant == "mechanic_muon" else MechanicAdamWConfig
    assert isinstance(config, expected_class)
    config = config.merge(["s_init=0.01", "mechanic_betas=[0.8,0.98]"])
    assert config.s_init == 0.01
    assert config.mechanic_betas == (0.8, 0.98)

    model = _model(tied)
    next(model.blocks.parameters()).requires_grad_(False)
    if variant == "mechanic_muon":
        config.aux_lr = 0.25
        config.adam_weight_decay_mode = "none"
    else:
        config.group_overrides = [
            OptimGroupOverride(params=["embeddings.weight"], opts={"weight_decay": 0.0})
        ]
    optim = config.build(model)
    upstream = PrejacMechanicMuon if variant == "mechanic_muon" else PrejacMechanicAdamW
    assert isinstance(optim, upstream)
    assert optim.param_groups is optim.base_optimizer.param_groups
    grouped = [p for group in optim.param_groups for p in group["params"]]
    assert len(grouped) == len({id(p) for p in grouped})
    assert {id(p) for p in grouped} == {id(p) for p in model.parameters() if p.requires_grad}
    names = {id(p): name for name, p in model.named_parameters()}
    for group in optim.param_groups:
        if variant == "mechanic_muon":
            matrix = group["algorithm"] == "muon"
            assert group["initial_lr"] == (1.0 if matrix else 0.25)
            for p in group["params"]:
                assert matrix == (names[id(p)].startswith("blocks.") and p.ndim == 2)
            if not matrix:
                assert group["weight_decay_mode"] == "none"
                assert group["weight_decay"] == 0.0
        else:
            assert optim.base_optimizer.dtype == torch.float32

    _step(model, optim)
    assert optim.step_count == 1
    assert optim.scale > 0
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("variant", ["mechanic_adamw", "mechanic_muon"])
@pytest.mark.parametrize("store_delta", [False, True])
@pytest.mark.parametrize("weight_decay_mode", ["adamw", "hyperball"])
@pytest.mark.parametrize("checkpoint", ["native", "dcp", "flat_dcp"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mechanic_checkpoint_continues_same_updates(
    variant, store_delta, weight_decay_mode, checkpoint, dtype, tmp_path
):
    torch.manual_seed(12)
    model = _model(tied=True).to(dtype=dtype)
    config = _config(
        variant,
        s_init=0.01,
        mechanic_betas=(0.9, 0.99),
        store_delta=store_delta,
        weight_decay_mode=weight_decay_mode,
    )
    optim = config.build(model)
    for _ in range(3):
        _step(model, optim)
    scale = optim.scale
    saved_model = copy.deepcopy(model.state_dict())
    saved_optim = copy.deepcopy(optim.state_dict())
    if checkpoint != "native":
        save_model_and_optim_state(
            tmp_path, model, optim, flatten_optimizer_state=checkpoint == "flat_dcp"
        )
    for _ in range(2):
        _step(model, optim)
    expected = copy.deepcopy(model.state_dict())

    restored_model = _model(tied=True).to(dtype=dtype)
    # Native loads can change state layout; DCP requires a matching buffer layout.
    restored_config = (
        _config(variant, s_init=0.03, store_delta=not store_delta)
        if checkpoint == "native"
        else copy.deepcopy(config)
    )
    restored_config.s_init = 0.03
    restored = restored_config.build(restored_model)
    if checkpoint == "native":
        restored_model.load_state_dict(saved_model)
        for group in saved_optim["param_groups"]:
            group["initial_lr"] = 1e-10
        restored.load_state_dict(saved_optim)
    else:
        load_model_and_optim_state(
            tmp_path,
            restored_model,
            restored,
            flatten_optimizer_state=checkpoint == "flat_dcp",
        )
    assert restored.step_count == 3
    assert restored.scale == scale
    assert restored.store_delta == store_delta
    assert restored.s_init == config.s_init
    assert restored.mechanic_betas == config.mechanic_betas
    assert restored.param_groups is restored.base_optimizer.param_groups
    assert all(g["initial_lr"] == restored_config.lr for g in restored.param_groups)
    for state in restored.state.values():
        assert state["reference"].dtype == torch.float32
        if store_delta:
            assert state["delta"].dtype == torch.float32
    for _ in range(2):
        _step(restored_model, restored)
    for name, param in restored_model.state_dict().items():
        torch.testing.assert_close(param, expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("variant", ["mechanic_adamw", "mechanic_muon"])
def test_mechanic_loads_upstream_state_and_scheduler_updates_shared_groups(variant):
    torch.manual_seed(1)
    model = _model()
    config = _config(variant, s_init=0.01)
    optim = config.build(model)
    upstream_class = PrejacMechanicMuon if variant == "mechanic_muon" else PrejacMechanicAdamW
    upstream = upstream_class(
        config.build_groups(model),
        **config._optimizer_kwargs(),
    )
    _step(model, upstream)
    optim.load_state_dict(copy.deepcopy(upstream.state_dict()))
    assert optim.scale == upstream.scale
    assert optim.step_count == upstream.step_count
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=0.5)
    _step(model, optim)
    scheduler.step()
    for group in optim.base_optimizer.param_groups:
        assert group["lr"] == config.lr * 0.5
