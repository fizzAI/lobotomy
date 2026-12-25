import copy

import pytest
import torch

from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.train.optim import FOAM, FOAMConfig, OptimConfig


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("dtype", [None, "float32", "float64"])
@pytest.mark.parametrize("aux_lr", [None, 0.001, 0.0])
def test_foam_config_and_checkpoint(tied, dtype, aux_lr):
    config = FOAMConfig(
        dtype=dtype,
        aux_lr=aux_lr,
        precondition_frequency=2,
        tolerance=0.05,
        weight_decay_mode="adamw",
    )
    assert config.correct_trace_bias is True
    assert config.refresh_column_moments is True
    config = OptimConfig.from_dict({"type": "foam", **config.as_dict()})
    assert isinstance(config, FOAMConfig)
    assert config.merge(["lr=0.03"]).lr == 0.03

    model = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        hidden_size_multiple_of=8,
        tie_word_embeddings=tied,
    ).build()
    next(model.blocks.parameters()).requires_grad_(False)
    optim = config.build(model)
    assert isinstance(optim, FOAM)
    names = {id(param): name for name, param in model.named_parameters()}
    grouped = [param for group in optim.param_groups for param in group["params"]]
    assert len(grouped) == len({id(param) for param in grouped})
    assert {id(param) for param in grouped} == {
        id(param) for param in model.parameters() if param.requires_grad
    }
    for group in optim.param_groups:
        expected_lr = aux_lr if group["algorithm"] == "adamw" and aux_lr is not None else config.lr
        assert group["lr"] == expected_lr
        assert group["initial_lr"] == expected_lr
        for param in group["params"]:
            name = names[id(param)]
            expected = "foam" if name.startswith("blocks.") and param.ndim == 2 else "adamw"
            assert group["algorithm"] == expected
            if name == "embeddings.weight":
                assert group["weight_decay"] == 0.0

    def step(optimizer):
        optimizer.zero_grad(set_to_none=True)
        model(torch.tensor([[1, 2, 3, 4]])).sum().backward()
        optimizer.step()

    step(optim)
    saved_model = copy.deepcopy(model.state_dict())
    saved_optim = copy.deepcopy(optim.state_dict())
    for group in saved_optim["param_groups"]:
        group["initial_lr"] = 1e-8
    step(optim)
    expected = copy.deepcopy(model.state_dict())

    model.load_state_dict(saved_model)
    restored = config.build(model)
    restored.load_state_dict(saved_optim)
    for group in restored.param_groups:
        expected_lr = aux_lr if group["algorithm"] == "adamw" and aux_lr is not None else config.lr
        assert group["initial_lr"] == expected_lr
    step(restored)
    for name, param in model.state_dict().items():
        torch.testing.assert_close(param, expected[name])


@pytest.mark.parametrize("adam_mode", [None, "adamw", "adamc", "none"])
def test_foam_adam_decay_override(adam_mode):
    model = TransformerConfig.llama_like(d_model=16, n_layers=1, n_heads=2, vocab_size=32).build(
        init_device="cpu"
    )
    model.init_weights()
    config = FOAMConfig(
        weight_decay_mode="hyperball",
        weight_decay=0.1,
        aux_lr=0.001,
    ).merge([f"adam_weight_decay_mode={adam_mode if adam_mode is not None else 'null'}"])
    optim = config.build(model)
    for group in optim.param_groups:
        expected_mode = adam_mode if group["algorithm"] == "adamw" and adam_mode else "hyperball"
        assert group["weight_decay_mode"] == expected_mode
        if expected_mode == "none":
            assert group["weight_decay"] == 0.0


@pytest.mark.parametrize("mode", ["full_kl", "partial_kl"])
def test_kl_foam_config_and_checkpoint(mode):
    from lobotomy.train.optim import KLFOAMConfig, SkipStepKLFOAMConfig

    config = KLFOAMConfig(
        mode=mode,
        dtype="float32",
        preconditioner_dtype="float32",
        aux_lr=0.001,
        precondition_frequency=2,
        tolerance=0.0,
    )
    config = OptimConfig.from_dict({"type": "kl_foam", **config.as_dict()})
    assert isinstance(config, KLFOAMConfig)
    assert config.mode == mode

    model = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        hidden_size_multiple_of=8,
        tie_word_embeddings=True,
    ).build()
    optim = config.build(model)
    for group in optim.param_groups:
        assert group["mode"] == mode
        if group["algorithm"] == "adamw":
            assert group["lr"] == config.aux_lr
    step(optim, model)
    matrix = next(
        param
        for group in optim.param_groups
        if group["algorithm"] == "foam"
        for param in group["params"]
        if param.ndim == 2
    )
    assert ("foam_raw_trace" in optim.state[matrix]) == (mode == "partial_kl")

    saved_model = copy.deepcopy(model.state_dict())
    saved_optim = copy.deepcopy(optim.state_dict())
    step(optim, model)
    expected = copy.deepcopy(model.state_dict())
    model.load_state_dict(saved_model)
    restored = config.build(model)
    restored.load_state_dict(saved_optim)
    step(restored, model)
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, expected[name])

    skip_config = SkipStepKLFOAMConfig(mode=mode, precondition_frequency=2)
    skip_config = OptimConfig.from_dict({"type": "skip_step_kl_foam", **skip_config.as_dict()})
    assert isinstance(skip_config, SkipStepKLFOAMConfig)
    skip_optim = skip_config.build(model)
    assert type(skip_optim).__name__ == "SkipStepKLFOAM"
    assert skip_optim.rolling_interval_length == 128


def test_foam_config_trace_and_column_moment_options():
    from lobotomy.config.exceptions import OLMoConfigurationError
    from lobotomy.train.optim import KLFOAMConfig, SkipStepKLFOAMConfig

    config = FOAMConfig(correct_trace_bias=False, refresh_column_moments=False)
    assert config.correct_trace_bias is False
    assert config.refresh_column_moments is False
    assert config.merge(["correct_trace_bias=true"]).correct_trace_bias is True

    for config_cls in (KLFOAMConfig, SkipStepKLFOAMConfig):
        kl = config_cls()
        assert kl.correct_trace_bias is True
        assert kl.refresh_column_moments is False
        with pytest.raises(OLMoConfigurationError, match="refresh_column_moments"):
            config_cls(mode="partial_kl", refresh_column_moments=True)
        config_cls(mode="partial_kl", refresh_column_moments=False)


@pytest.mark.parametrize("mode", ["partial_kl", "full_kl"])
def test_foam_config_rejects_column_refresh_for_kl_mode(mode):
    from lobotomy.config.exceptions import OLMoConfigurationError

    with pytest.raises(OLMoConfigurationError, match="refresh_column_moments"):
        FOAMConfig(mode=mode, refresh_column_moments=True)
    FOAMConfig(mode=mode, refresh_column_moments=False)


def step(optimizer, model):
    optimizer.zero_grad(set_to_none=True)
    model(torch.tensor([[1, 2, 3, 4]])).sum().backward()
    optimizer.step()
