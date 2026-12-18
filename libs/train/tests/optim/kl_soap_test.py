import copy

import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.distributed.checkpoint import (
    load_model_and_optim_state,
    save_model_and_optim_state,
)
from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.modeling.testing import DEVICES
from lobotomy.optimizer import KLSOAP, SkipStepKLSOAP
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import (
    KLSOAPConfig,
    MuonConfig,
    OptimConfig,
    OptimGroupOverride,
    SkipStepKLSOAPConfig,
    kl_soap,
)

CONFIGS = [KLSOAPConfig, SkipStepKLSOAPConfig]


@pytest.mark.parametrize("config_cls", CONFIGS)
def test_kl_soap_execution_options_with_older_prejac(config_cls, monkeypatch):
    config = config_cls()
    current = kl_soap.signature(config.optimizer())
    execution = {"batch_size", "factor_workers", "cache_momentum"}
    legacy = current.replace(
        parameters=[value for name, value in current.parameters.items() if name not in execution]
    )
    monkeypatch.setattr(kl_soap, "signature", lambda _: legacy)
    assert not execution.intersection(config._optimizer_kwargs())
    config.batch_size = 4
    with pytest.raises(OLMoConfigurationError, match="updated prejac"):
        config._optimizer_kwargs()


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)
        self.scale = torch.nn.Parameter(torch.ones(()))


def _transformer(tied=False):
    return TransformerConfig.llama_like(
        d_model=8,
        vocab_size=16,
        n_layers=1,
        n_heads=2,
        hidden_size_multiple_of=8,
        tie_word_embeddings=tied,
    ).build()


def _step(model, optim):
    for p in model.parameters():
        p.grad = torch.arange(1, p.numel() + 1, device=p.device, dtype=p.dtype).reshape_as(p)
    optim.step()


@pytest.mark.parametrize("config_cls", CONFIGS)
@pytest.mark.parametrize("state_dtype", ["float32", "float64"])
def test_kl_soap_config_and_groups(config_cls, state_dtype):
    config = config_cls()
    config = OptimConfig.from_dict({"type": config.registered_name, **config.as_dict()}).merge(
        [
            "lr=0.01",
            "betas=[0.8,0.95]",
            "shampoo_beta=null",
            f"dtype={state_dtype}",
            "preconditioner_dtype=float64",
            "precondition_frequency=2",
            "init_factor=0.2",
            "max_clamp_value=null",
            "correct_bias=true",
            "batch_size=3",
            "factor_workers=2",
            "cache_momentum=false",
        ]
    )
    assert isinstance(config, config_cls)
    config.group_overrides = [
        OptimGroupOverride(params=["linear.weight"], opts={"lr": 0.02, "weight_decay_mode": "none"})
    ]
    model = Model()
    model.scale.requires_grad_(False)
    optim = config.build(model)
    expected_cls = KLSOAP if config_cls is KLSOAPConfig else SkipStepKLSOAP
    assert isinstance(optim, expected_cls)
    assert optim.dtype == getattr(torch, state_dtype)
    assert optim.preconditioner_dtype == torch.float64
    assert {id(p) for g in optim.param_groups for p in g["params"]} == {
        id(model.linear.weight),
        id(model.linear.bias),
    }
    for group in optim.param_groups:
        matrix = group["params"][0] is model.linear.weight
        assert group["lr"] == group["initial_lr"] == (0.02 if matrix else 0.01)
        assert group["weight_decay_mode"] == ("none" if matrix else "adamw")
        for key in (
            "betas",
            "shampoo_beta",
            "precondition_frequency",
            "init_factor",
            "max_clamp_value",
            "correct_bias",
            "batch_size",
            "factor_workers",
            "cache_momentum",
        ):
            assert group[key] == getattr(config, key)


@pytest.mark.parametrize("config_cls", CONFIGS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weight_decay_mode", ["adamw", "adamc", "hyperball", "none"])
def test_kl_soap_warmup_and_update(config_cls, device, weight_decay_mode):
    model = Model().to(device)
    optim = config_cls(weight_decay_mode=weight_decay_mode).build(model)
    upstream_cls = KLSOAP if config_cls is KLSOAPConfig else SkipStepKLSOAP
    defaults = upstream_cls(Model().parameters(), weight_decay_mode=weight_decay_mode).defaults
    for key, value in defaults.items():
        assert optim.defaults[key] == value
    before = copy.deepcopy(model.state_dict())
    _step(model, optim)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)
        assert optim.state[p]["_kl_soap_step"] == 0
    _step(model, optim)
    for name, p in model.named_parameters():
        assert not torch.equal(p, before[name])
        assert torch.isfinite(p).all()
        assert optim.state[p]["_kl_soap_step"] == 1
        if weight_decay_mode == "hyperball" and p.ndim == 2:
            torch.testing.assert_close(p.norm(), before[name].norm())


@pytest.mark.parametrize("config_cls", CONFIGS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("checkpoint", ["native", "dcp", "flat_dcp"])
@pytest.mark.parametrize("auxiliary", [False, True])
@pytest.mark.parametrize("factor_dtype", ["float32", "float64"])
def test_kl_soap_checkpoint_continues_same_updates(
    config_cls, dtype, checkpoint, auxiliary, factor_dtype, tmp_path
):
    torch.manual_seed(12)
    config = config_cls(
        dtype=DType.float32,
        preconditioner_dtype=factor_dtype,
        batch_size=3,
        factor_workers=1,
        precondition_frequency=2,
        weight_decay_mode="hyperball",
        aux_lr=0.002 if auxiliary else None,
        adam_weight_decay_mode="none" if auxiliary else None,
    )
    model = (_transformer(tied=True) if auxiliary else Model()).to(dtype=dtype)
    optim = config.build(model)
    for _ in range(3):
        _step(model, optim)
    saved_model = copy.deepcopy(model.state_dict())
    for group in optim.param_groups:
        group["initial_lr"] = 1e-10
    saved_optim = copy.deepcopy(optim.state_dict())
    if checkpoint != "native":
        save_model_and_optim_state(
            tmp_path, model, optim, flatten_optimizer_state=checkpoint == "flat_dcp"
        )
    for _ in range(2):
        _step(model, optim)
    expected = copy.deepcopy(model.state_dict())

    restored_model = (_transformer(tied=True) if auxiliary else Model()).to(dtype=dtype)
    restored = config.build(restored_model)
    if checkpoint == "native":
        restored_model.load_state_dict(saved_model)
        restored.load_state_dict(saved_optim)
    else:
        load_model_and_optim_state(
            tmp_path,
            restored_model,
            restored,
            flatten_optimizer_state=checkpoint == "flat_dcp",
        )
    assert all(
        g["initial_lr"] == (config.aux_lr if g["algorithm"] == "adamw" else config.lr)
        for g in restored.param_groups
    )
    for group in restored.param_groups:
        for p in group["params"]:
            state = restored.state[p]
            assert state["moment1_ema"].dtype == torch.float32
            assert state["moment2_ema"].dtype == torch.float32
            if group["algorithm"] == "kl_soap":
                assert state["_kl_soap_step"] == 2
                assert state["soap_left_covariance"].dtype == getattr(torch, factor_dtype)
                assert state["soap_left_orthogonal"].dtype == getattr(torch, factor_dtype)
            else:
                assert state["step"] == 3
                assert not any("soap" in key for key in state)
    for _ in range(2):
        _step(restored_model, restored)
    for name, p in restored_model.state_dict().items():
        torch.testing.assert_close(p, expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("metric", ["latest_loss", "latest_grad_norm"])
def test_skip_step_kl_soap_spike_leaves_state_unchanged(device, metric):
    model = Model().to(device)
    config = SkipStepKLSOAPConfig(rolling_interval_length=2, sigma_factor=1)
    config = OptimConfig.from_dict(config.as_config_dict())
    optim: SkipStepKLSOAP = config.build(model)
    setattr(optim, metric, torch.tensor(1.0, device=device))
    _step(model, optim)
    assert not optim.step_skipped.item()
    before_model = copy.deepcopy(model.state_dict())
    before_state = copy.deepcopy(optim.state_dict())
    setattr(optim, metric, torch.tensor(1e9, device=device))
    _step(model, optim)
    assert optim.step_skipped.item()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, before_model[name], rtol=0, atol=0)
    after_state = optim.state_dict()
    for param, state in before_state["state"].items():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(after_state["state"][param][key], value, rtol=0, atol=0)
            else:
                assert after_state["state"][param][key] == value
    setattr(optim, metric, torch.tensor(1.0, device=device))
    _step(model, optim)
    assert not optim.step_skipped.item()
    assert all(optim.state[p]["_kl_soap_step"] == 1 for p in model.parameters())


@pytest.mark.parametrize("config_cls", CONFIGS)
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("aux_lr", [0.002, 0.0, None])
def test_kl_soap_auxiliary_routing_matches_muon_and_adam(config_cls, tied, aux_lr):
    model = _transformer(tied)
    next(model.blocks.parameters()).requires_grad_(False)
    config = config_cls().merge(
        [
            "lr=0.02",
            f"aux_lr={aux_lr if aux_lr is not None else 'null'}",
            "weight_decay_mode=hyperball",
            "adam_weight_decay_mode=none",
            "betas=[0.9,0.95]",
            "dtype=float32",
        ]
    )
    config = OptimConfig.from_dict(config.as_config_dict())
    optim = config.build(model)
    muon_groups = MuonConfig(
        lr=0.02, aux_lr=aux_lr, weight_decay_mode="hyperball", adam_weight_decay_mode="none"
    ).build_groups(model)
    grouped = [p for group in optim.param_groups for p in group["params"]]
    assert len(grouped) == len({id(p) for p in grouped})
    assert {id(p) for p in grouped} == {id(p) for p in model.parameters() if p.requires_grad}
    references = []
    for group, muon_group in zip(optim.param_groups, muon_groups, strict=False):
        assert [id(p) for p in group["params"]] == [id(p) for p in muon_group["params"]]
        matrix = muon_group["algorithm"] == "muon"
        assert group["algorithm"] == ("kl_soap" if matrix else "adamw")
        assert group["lr"] == group["initial_lr"] == (0.02 if matrix or aux_lr is None else aux_lr)
        assert group["weight_decay_mode"] == ("hyperball" if matrix else "none")
        if not matrix:
            assert group["weight_decay"] == 0.0
            params = [torch.nn.Parameter(p.detach().clone()) for p in group["params"]]
            references.append(
                (
                    group,
                    params,
                    torch.optim.AdamW(params, lr=group["lr"], betas=(0.9, 0.95), weight_decay=0.0),
                )
            )
    before = {id(p): p.detach().clone() for p in grouped}
    for index in range(3):
        # Exercise independent scheduler changes on the live groups.
        for group in optim.param_groups:
            group["lr"] = group["initial_lr"] / (index + 1)
        _step(model, optim)
        for group in optim.param_groups:
            if group["algorithm"] == "kl_soap":
                for p in group["params"]:
                    assert optim.state[p]["_kl_soap_step"] == index
                    torch.testing.assert_close(p.norm(), before[id(p)].norm())
                    if index == 0:
                        torch.testing.assert_close(p, before[id(p)], rtol=0, atol=0)
        for group, params, reference in references:
            reference.param_groups[0]["lr"] = group["lr"]
            for p, ref in zip(group["params"], params, strict=False):
                ref.grad = p.grad.clone()
            reference.step()
            for p, ref in zip(group["params"], params, strict=False):
                torch.testing.assert_close(p, ref)
                assert not any("soap" in key for key in optim.state[p])


@pytest.mark.parametrize("metric", ["latest_loss", "latest_grad_norm"])
def test_kl_soap_auxiliary_spikes_and_closure(metric):
    model = _transformer()
    optim = SkipStepKLSOAPConfig(
        aux_lr=0.002, adam_weight_decay_mode="none", rolling_interval_length=2, sigma_factor=1
    ).build(model)
    _step(model, optim)
    setattr(optim, metric, torch.tensor(1.0))
    _step(model, optim)
    before_model = copy.deepcopy(model.state_dict())
    before_state = copy.deepcopy(optim.state_dict()["state"])
    setattr(optim, metric, torch.tensor(1e9))
    optim.step()
    assert optim.step_skipped.item()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, before_model[name], rtol=0, atol=0)
    for pid, state in optim.state_dict()["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(value, before_state[pid][key], rtol=0, atol=0)
    setattr(optim, metric, torch.tensor(1.0))
    loss = optim.step(lambda: torch.tensor(1.0))
    assert loss.item() == 1.0
    assert not optim.step_skipped.item()


@pytest.mark.parametrize("optim_cls", [kl_soap.KLSOAP, kl_soap.SkipStepKLSOAP])
def test_kl_soap_auxiliary_higher_rank_and_validation(optim_cls):
    p = torch.nn.Parameter(torch.ones(2, 3, 4))
    optim = optim_cls([{"params": [p], "algorithm": "adamw", "weight_decay_mode": "none"}])
    p.grad = torch.ones_like(p)
    optim.step()
    assert optim.state[p]["step"] == 1
    assert not torch.equal(p, torch.ones_like(p))
    with pytest.raises(ValueError, match="scalars, vectors, and matrices"):
        optim_cls([p])
    with pytest.raises(ValueError, match=r"Unsupported.*algorithm"):
        optim_cls([{"params": [p], "algorithm": "invalid"}])


@pytest.mark.parametrize("config_cls", CONFIGS)
def test_kl_soap_auxiliary_invalid_config(config_cls):
    model = _transformer()
    with pytest.raises(OLMoConfigurationError, match="Manual group_overrides"):
        config_cls(aux_lr=0.002, group_overrides=[]).build(model)
    with pytest.raises(OLMoConfigurationError, match="Compiling"):
        config_cls(aux_lr=0.002, compile=True).build(model)
    with pytest.raises(ValueError, match="lr must be"):
        config_cls(aux_lr=-0.002).build(model)
