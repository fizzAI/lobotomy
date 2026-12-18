import dataclasses

import pytest
import torch

from lobotomy.modeling.distributed.checkpoint import (
    load_model_and_optim_state,
    save_model_and_optim_state,
)
from lobotomy.modeling.distributed.parallel import DataParallelType, build_world_mesh
from lobotomy.modeling.nn.feed_forward import FiLMConfig
from lobotomy.modeling.nn.transformer import (
    DynamicSigmoidResidualGateConfig,
    InfiLoopResidualGateConfig,
    LoopConfig,
    SigmoidResidualGateConfig,
    TransformerType,
)
from lobotomy.modeling.nn.transformer.config import TransformerConfig
from lobotomy.modeling.nn.transformer.model import Transformer
from lobotomy.modeling.nn.transformer.parallel import parallelize_model
from lobotomy.modeling.testing import DEVICES, requires_multi_gpu, run_distributed_test
from lobotomy.runtime.device import get_default_device
from lobotomy.runtime.random import seed_all
from lobotomy.train.optim import (
    KLSOAPConfig,
    MechanicMuonConfig,
    MousseConfig,
    SkipStepKLSOAPConfig,
)
from lobotomy.train.optim.muon import MuonConfig
from lobotomy.train.train_module.transformer.config import (
    TransformerDataParallelConfig,
)


def build_transformer_model() -> Transformer:
    config = TransformerConfig.olmo2_30M(vocab_size=1024, n_layers=2)
    return config.build()


@pytest.mark.parametrize("aux_lr", [None, 0.001, 0.0])
def test_muon_config_to_optim(aux_lr):
    from lobotomy.optimizer import Muon

    config = MuonConfig().merge([f"aux_lr={aux_lr if aux_lr is not None else 'null'}"])

    model = build_transformer_model()
    optim = config.build(model)

    assert isinstance(optim, Muon)
    assert len(optim.param_groups) == 4  # emb, matrix, vector, lm_head
    for group in optim.param_groups:
        expected_lr = aux_lr if group["algorithm"] == "adamw" and aux_lr is not None else config.lr
        assert group["lr"] == expected_lr
        assert group["initial_lr"] == expected_lr

    assert config.merge(["lr=1e-1"]).lr == 0.1


@pytest.mark.parametrize("device", DEVICES)
def test_muon(device: torch.device, tmp_path):
    config = MuonConfig()

    model = build_transformer_model().train().to(device)
    optim = config.build(model)

    for group in optim.param_groups:
        assert "initial_lr" in group

    optim.zero_grad(set_to_none=True)
    model(torch.randint(0, 1024, (2, 8), device=device).int()).sum().backward()
    optim.step()

    # Test that initial_lr is a "fixed field" that gets reset on checkpoint load.
    # Corrupt initial_lr, save, then load: it should be restored to the original value rather than
    # read back from the checkpoint.
    original_initial_lrs = [group["initial_lr"] for group in optim.param_groups]
    for group in optim.param_groups:
        group["initial_lr"] = 1e-8
    save_model_and_optim_state(tmp_path, model, optim)
    load_model_and_optim_state(tmp_path, model, optim)
    for group, original_lr in zip(optim.param_groups, original_initial_lrs, strict=False):
        assert group["initial_lr"] == original_lr


def _run_hsdp_muon(shard_degree: int, num_replicas: int):
    device = get_default_device()

    # HSDP Transformer
    dp_config = TransformerDataParallelConfig(
        name=DataParallelType.hsdp, shard_degree=shard_degree, num_replicas=num_replicas
    )
    world_mesh = build_world_mesh(dp=dp_config, device_type=device.type)
    config = TransformerConfig.olmo2_30M(vocab_size=1024)
    model = config.build(init_device=device.type)
    model.train()
    model = parallelize_model(model, world_mesh=world_mesh, device=device, dp_config=dp_config)

    # Create the Muon optimizer
    optim_config = MuonConfig()
    optim = optim_config.create_optimizer(model)

    # Fwd-bwd
    bs, seq_len = 2, 8
    input_ids = torch.randint(0, 1024, (bs, seq_len), device=device)
    logits = model(input_ids)
    logits.sum().backward()

    # Take optimizer step to test Muon with HSDP
    optim.step()


@requires_multi_gpu
@pytest.mark.parametrize(
    ("shard_degree", "num_replicas"),
    [
        pytest.param(2, 1, id="shard2_replica1"),
        pytest.param(1, 2, id="shard1_replica2"),
    ],
)
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_hsdp_muon(shard_degree: int, num_replicas: int):
    seed_all(0)
    run_distributed_test(
        _run_hsdp_muon,
        backend="nccl",
        start_method="spawn",
        world_size=2,
        func_args=(shard_degree, num_replicas),
    )


def _run_fsdp_muon():
    device = get_default_device()

    # FSDP Transformer
    dp_config = TransformerDataParallelConfig(name=DataParallelType.fsdp)
    world_mesh = build_world_mesh(dp=dp_config, device_type=device.type)
    config = TransformerConfig.olmo2_30M(vocab_size=1024)
    model = config.build(init_device=device.type)
    model.train()
    model = parallelize_model(model, world_mesh=world_mesh, device=device, dp_config=dp_config)

    # Create the Muon optimizer
    optim_config = MuonConfig()
    optim = optim_config.create_optimizer(model)

    # Fwd-bwd
    bs, seq_len = 2, 8
    input_ids = torch.randint(0, 1024, (bs, seq_len), device=device)
    logits = model(input_ids)
    logits.sum().backward()

    # Take optimizer step to test Muon with FSDP
    optim.step()


@requires_multi_gpu
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_fsdp_muon():
    seed_all(0)
    run_distributed_test(
        _run_fsdp_muon,
        backend="nccl",
        start_method="spawn",
        world_size=2,
    )


@pytest.mark.parametrize("tied", [False, True])
def test_categorize_parameters_with_tied_and_frozen_weights(tied):
    """Every trainable parameter is categorized once, including a tied output head."""
    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        hidden_size_multiple_of=8,
        tie_word_embeddings=tied,
    )
    model = config.build()
    next(model.blocks.parameters()).requires_grad_(False)
    categories = MuonConfig().categorize_parameters(model)
    names = [name for group in categories.values() for name in group]
    assert len(names) == len(set(names))
    assert set(names) == {name for name, param in model.named_parameters() if param.requires_grad}
    assert categories["embed"] == ["embeddings.weight"]
    assert bool(categories["lm_head"]) == (not tied)


@pytest.mark.parametrize(
    "gate_config",
    [SigmoidResidualGateConfig, InfiLoopResidualGateConfig, DynamicSigmoidResidualGateConfig],
)
@pytest.mark.parametrize(
    "optim_config",
    [MuonConfig, MousseConfig, MechanicMuonConfig, KLSOAPConfig, SkipStepKLSOAPConfig],
)
def test_loop_residual_gate_parameter_groups(gate_config, optim_config):
    model = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        name=TransformerType.looped,
        loop=LoopConfig(
            num_prelude_blocks=0,
            num_loop_blocks=1,
            num_coda_blocks=0,
            loop_counts=[2],
            residual_gate=gate_config(),
        ),
    ).build()
    model.init_weights()
    config = optim_config()
    if isinstance(config, MechanicMuonConfig):
        config.s_init = 0.01
    if isinstance(config, (KLSOAPConfig, SkipStepKLSOAPConfig)):
        config.aux_lr = 0.001
    categories = MuonConfig().categorize_parameters(model)
    gate = model.loop_residual_gate
    assert gate is not None
    gate_names = {f"loop_residual_gate.{name}" for name, _ in gate.named_parameters()}
    assert gate_names <= set(categories["vector"])
    names = [name for group in categories.values() for name in group]
    assert len(names) == len(set(names))
    assert set(names) == {name for name, param in model.named_parameters() if param.requires_grad}
    optim = config.build(model)
    grouped_params = [param for group in optim.param_groups for param in group["params"]]
    assert len(grouped_params) == len({id(param) for param in grouped_params})
    assert {id(param) for param in grouped_params} == {id(param) for param in model.parameters()}
    before = {name: param.detach().clone() for name, param in gate.named_parameters()}
    for param in gate.parameters():
        group = next(
            group for group in optim.param_groups if any(p is param for p in group["params"])
        )
        assert group["algorithm"] == "adamw"
        param.grad = torch.ones_like(param)
    optim.step()
    for name, param in gate.named_parameters():
        assert torch.isfinite(param).all()
        assert not torch.equal(param, before[name])


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("embedding_weight_decay", [0.0, 0.01])
@pytest.mark.parametrize("adam_mode", ["adamw", "none"])
def test_muon_embedding_weight_decay(tied, embedding_weight_decay, adam_mode):
    model = TransformerConfig.llama_like(
        d_model=16, n_layers=1, n_heads=2, vocab_size=32, tie_word_embeddings=tied
    ).build(init_device="cpu")
    model.init_weights()
    config = MuonConfig(weight_decay_mode="hyperball", weight_decay=0.01).merge(
        [
            f"embedding_weight_decay={embedding_weight_decay}",
            f"adam_weight_decay_mode={adam_mode}",
        ]
    )
    optim = config.build(model)
    weight = model.embeddings.weight
    before = weight.detach().clone()
    weight.grad = torch.zeros_like(weight)
    optim.step()
    decay = embedding_weight_decay if adam_mode == "adamw" else 0.0
    torch.testing.assert_close(weight, before * (1 - config.lr * decay))
    assert "hyperball_radius" not in optim.state[weight]


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("adam_mode", [None, "none"])
def test_muon_adam_decay_override(tied, adam_mode):
    model = TransformerConfig.llama_like(
        d_model=16, n_layers=1, n_heads=2, vocab_size=32, tie_word_embeddings=tied
    ).build(init_device="cpu")
    model.init_weights()
    config = MuonConfig(weight_decay_mode="hyperball", weight_decay=0.1)
    if adam_mode is not None:
        config = config.merge([f"adam_weight_decay_mode={adam_mode}"])
    optim = config.build(model)
    for group in optim.param_groups:
        expected = "none" if group["algorithm"] == "adamw" and adam_mode == "none" else "hyperball"
        assert group["weight_decay_mode"] == expected
        if expected == "none":
            assert group["weight_decay"] == 0.0
        for p in group["params"]:
            p.grad = torch.ones_like(p)
    optim.step()
    for group in optim.param_groups:
        for p in group["params"]:
            if p.ndim == 2:
                assert ("hyperball_radius" in optim.state[p]) == (
                    group["weight_decay_mode"] == "hyperball"
                )


@pytest.mark.parametrize("rank", [None, 4])
def test_film_parameter_groups(rank):
    """FiLM parameters follow the ordinary matrix/vector split of their block."""
    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        hidden_size_multiple_of=8,
    )
    block = dataclasses.replace(
        config.block,
        feed_forward=dataclasses.replace(config.block.feed_forward, film=FiLMConfig(rank=rank)),
    )
    model = dataclasses.replace(config, block=block).build()
    model.init_weights()

    categories = MuonConfig().categorize_parameters(model)
    names = [name for group in categories.values() for name in group]
    assert len(names) == len(set(names))
    assert set(names) == {name for name, param in model.named_parameters() if param.requires_grad}

    prefix = "blocks.0.feed_forward.film"
    assert f"{prefix}.up_weight" in categories["matrix"]
    assert f"{prefix}.bias" in categories["vector"]
    if rank is not None:
        assert f"{prefix}.down_weight" in categories["matrix"]
