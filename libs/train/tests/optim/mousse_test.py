import copy

import pytest
import torch

from lobotomy.modeling.nn.transformer import TransformerConfig
from lobotomy.train.optim import Mousse, MousseConfig, OptimConfig


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("dtype", [None, "float32", "float64"])
@pytest.mark.parametrize("aux_lr", [None, 0.001, 0.0])
def test_mousse_config_and_checkpoint(tied, dtype, aux_lr):
    config = MousseConfig(dtype=dtype, aux_lr=aux_lr, precondition_frequency=2, factor_workers=1)
    config = OptimConfig.from_dict({"type": "mousse", **config.as_dict()})
    assert isinstance(config, MousseConfig)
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
    assert isinstance(optim, Mousse)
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
        assert group["dtype"] == (getattr(torch, dtype) if dtype else None)
        for param in group["params"]:
            name = names[id(param)]
            expected = "mousse" if name.startswith("blocks.") and param.ndim == 2 else "adamw"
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


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("adam_mode", [None, "adamw", "adamc", "none"])
def test_mousse_adam_decay_override(tied, adam_mode):
    """AdamW decay overrides must also control Hyperball projection during updates."""
    model = TransformerConfig.llama_like(
        d_model=16, n_layers=1, n_heads=2, vocab_size=32, tie_word_embeddings=tied
    ).build(init_device="cpu")
    model.init_weights()
    config = MousseConfig(
        weight_decay_mode="hyperball", weight_decay=0.1, aux_lr=0.001, factor_workers=1
    ).merge([f"adam_weight_decay_mode={adam_mode if adam_mode is not None else 'null'}"])
    optim = config.build(model)
    embedding_before = model.embeddings.weight.detach().clone()
    adam_before = {
        id(param): param.detach().clone()
        for group in optim.param_groups
        if group["algorithm"] == "adamw"
        for param in group["params"]
    }
    for group in optim.param_groups:
        expected_mode = adam_mode if group["algorithm"] == "adamw" and adam_mode else "hyperball"
        assert group["weight_decay_mode"] == expected_mode
        if expected_mode == "none":
            assert group["weight_decay"] == 0.0
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
    optim.step()
    torch.testing.assert_close(model.embeddings.weight, embedding_before)
    for group in optim.param_groups:
        for param in group["params"]:
            if group["algorithm"] == "adamw" and adam_mode == "none":
                torch.testing.assert_close(param, adam_before[id(param)])
            if param.ndim == 2:
                assert ("hyperball_radius" in optim.state[param]) == (
                    group["weight_decay_mode"] == "hyperball"
                )
