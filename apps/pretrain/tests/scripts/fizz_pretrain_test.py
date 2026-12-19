"""Regression checks for the modular entry point's precision and configuration."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.modeling.nn.attention import AttentionBackendName
from lobotomy.modeling.nn.dropout import VariancePreservingDropout
from lobotomy.modeling.nn.feed_forward import ActivationFunction, FeedForwardType
from lobotomy.modeling.nn.rope import YaRNRoPEScalingConfig
from lobotomy.modeling.nn.transformer import (
    DynamicSigmoidResidualGate,
    DynamicSigmoidResidualGateConfig,
    InfiLoopResidualGate,
    InfiLoopResidualGateConfig,
    LoopConfig,
    LoopedTransformer,
    MTPConfig,
    SigmoidResidualGate,
    SigmoidResidualGateConfig,
    TransformerBlockType,
    TransformerConfig,
    TransformerType,
)
from lobotomy.pretrain.cli import get_parser
from lobotomy.pretrain.config import build_config, prepare_data
from lobotomy.pretrain.recipe import Recipe
from lobotomy.pretrain.reporting import RuntimeReportCallback
from lobotomy.runtime.dtypes import DType
from lobotomy.train.optim import AIR, FractionationScheduler, SchedulerUnits


def options(*args):
    defaults = {
        "--trainer.save_folder": "/tmp/fizz-test",
        "--trainer.work_dir": "/tmp/fizz-work",
        "--recipe.eval.ppl": "false",
        "--trainer.callbacks.wandb.enabled": "false",
    }
    defaults.update(dict(arg.split("=", 1) for arg in args))
    return get_parser().parse_args(["--dry-run", *(f"{k}={v}" for k, v in defaults.items())])


def build_train_module(args, sequence_length):
    return build_config(args, [f"dataset.sequence_length={sequence_length}"]).train_module


def test_air_scheduler_in_fizz():
    cfg = build_config(
        options(
            "--recipe.data.mix=dclm_edu_1b",
            "--train_module.optim.type=muon",
            "--train_module.scheduler.type=air",
            "--train_module.scheduler.warmup=20",
            "--train_module.scheduler.alpha_f=0.2",
            "--train_module.scheduler.units=tokens",
        )
    ).train_module
    assert isinstance(cfg.scheduler, AIR)
    assert type(cfg).from_dict(cfg.as_config_dict()).scheduler == cfg.scheduler
    trainer = Mock(global_train_tokens_seen=100, max_tokens=100)
    for peak in (0.02, 0.001):
        group = {"lr": peak}
        assert cfg.scheduler.set_lr(group, trainer) == pytest.approx(peak * 0.2)
    with pytest.raises(ValueError, match="Schedule-free optimizers"):
        build_config(options("--recipe.data.mix=dclm_edu_1b", "--train_module.scheduler.type=air"))


@pytest.mark.parametrize("precision", ["bf16-mixed", "fp32", "bf16-native"])
@pytest.mark.parametrize(
    "optimizer",
    [
        "skip_step_adamw",
        "schedule_free_adamw",
        "schedule_free_plus_adamw",
        "muon",
        "mousse",
        "mechanic_adamw",
        "mechanic_muon",
    ],
)
def test_mtp_fizz_training(precision, optimizer, monkeypatch):
    """Run MTP through the actual Fizz configuration and training module in each recipe."""
    monkeypatch.setenv("WORLD_SIZE", "1")
    config = build_config(
        options(
            *(["--train_module.optim.s_init=0.1"] if optimizer.startswith("mechanic") else []),
            f"--recipe.precision={precision}",
            "--recipe.parallelism=single",
            f"--train_module.optim.type={optimizer}",
            "--model.mtp.num_layers=2",
            "--model.mtp.loss_weight=0.1",
            "--model.block.sequence_mixer.backend=torch",
            "--model.block.sequence_mixer.head_dim=8",
            "--model.block.sequence_mixer.n_heads=2",
            "--model.block.sequence_mixer.n_kv_heads=1",
            "--model.d_model=16",
            "--model.n_layers=2",
            "--model.block.feed_forward.hidden_size=32",
            "--model.vocab_size=32",
            "--dataset.tokenizer.vocab_size=32",
            "--dataset.sequence_length=8",
            "--train_module.rank_microbatch_size=8",
        )
    )
    restored = TransformerConfig.from_dict(config.model.as_config_dict())
    assert restored.mtp == MTPConfig(num_layers=2, loss_weight=0.1)
    module = config.train_module.build(
        restored.build(init_device="meta"), device=torch.device("cpu")
    )
    trainer = Mock(max_steps=1000, global_step=100)
    module._trainer = trainer
    assert {p.dtype for p in module.model.parameters()} == {config.model.dtype.as_pt()}
    callback = RuntimeReportCallback(expected_parameter_dtype=str(config.model.dtype.as_pt()))
    callback.trainer = Mock(train_module=module, data_loader=config.data_loader)
    callback.pre_train()
    before = module.model.mtp_modules["0"].proj.weight.detach().clone()
    module.zero_grads()
    module.train_batch({"input_ids": torch.randint(0, 32, (2, 8))})
    for p in module.model.mtp_modules.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    metrics = {c.args[0]: c.args[1] for c in trainer.record_metric.call_args_list}
    assert metrics["MTP loss"] > 0
    assert "MTP depth 2 CE loss" in metrics
    if optimizer.startswith("schedule_free"):
        norm_ids = {
            id(p)
            for name, p in module.model.mtp_modules.named_parameters()
            if name.endswith(("hidden_norm.weight", "embedding_norm.weight"))
        }
        for group in module.optim.param_groups:
            if any(id(p) in norm_ids for p in group["params"]):
                assert group["weight_decay"] == 0
    module.optim_step()
    assert not torch.equal(before, module.model.mtp_modules["0"].proj.weight)
    eval_output = module.eval_batch(
        {"input_ids": torch.randint(0, 32, (1, 8))}, labels=torch.randint(0, 32, (1, 8))
    )
    torch.testing.assert_close(eval_output.loss, eval_output.ce_loss)


def test_mtp_preset_defaults_overrides_and_disable(monkeypatch):
    """Native MTP overrides preserve preset settings and can disable preset MTP."""
    from lobotomy.pretrain.models import MODEL_SHAPES

    monkeypatch.setitem(
        MODEL_SHAPES,
        "mtp_test",
        {
            **MODEL_SHAPES["10m-v3"],
            "mtp": MTPConfig(num_layers=2, loss_weight=0.1, norm_eps=1e-5),
        },
    )
    config = build_config(options("--recipe.model_shape=mtp_test", "--model.mtp.loss_weight=0.2"))
    assert config.model.mtp == MTPConfig(num_layers=2, loss_weight=0.2, norm_eps=1e-5)
    disabled = build_config(options("--recipe.model_shape=mtp_test", "--model.mtp=null"))
    assert disabled.model.mtp is None
    assert build_config(options()).model.mtp is None


@pytest.mark.parametrize("explicit_hope", [False, True])
def test_custom_mtp_block_inherits_resolved_backbone_and_hope(explicit_hope):
    config = build_config(
        options(
            *(
                ["--model.mtp.block.sequence_mixer.rope.hope.training_sequence_length=16"]
                if explicit_hope
                else []
            ),
            "--recipe.precision=bf16-native",
            "--model.d_model=32",
            "--model.block.sequence_mixer.n_heads=4",
            "--model.block.sequence_mixer.backend=torch",
            "--model.block.feed_forward.hidden_size=64",
            "--model.mtp.block.feed_forward.hidden_size=96",
            "--dataset.sequence_length=16",
        )
    )
    block = config.model.mtp.block
    assert block.sequence_mixer.n_heads == 4
    assert block.sequence_mixer.backend == AttentionBackendName.torch
    assert block.sequence_mixer.dtype == DType.bfloat16
    assert block.layer_norm.dtype == DType.bfloat16
    assert block.feed_forward.dtype == DType.bfloat16
    assert block.feed_forward.hidden_size == 96
    assert block.sequence_mixer.rope.hope.training_sequence_length == 16
    assert config.model.block.feed_forward.hidden_size == 64


def test_custom_mtp_block_runtime_validation():
    with pytest.raises(ValueError, match="FP32 computation requires"):
        build_config(
            options(
                "--recipe.precision=fp32",
                "--model.block.sequence_mixer.backend=torch",
                "--model.mtp.block.sequence_mixer.backend=flash_4",
            )
        )
    with pytest.raises(ValueError, match="HoPE training_sequence_length"):
        build_config(
            options(
                "--dataset.sequence_length=16",
                "--model.mtp.block.sequence_mixer.rope.hope.training_sequence_length=32",
            )
        )


@pytest.mark.parametrize("sequence_length", [8192, 16384])
@pytest.mark.parametrize("full_only", [False, True])
@pytest.mark.parametrize("custom_mtp", [False, True])
def test_hope_yarn_context_extension(sequence_length, full_only, custom_mtp):
    """Keep the 2K mask on every layer and derive 4x/8x YaRN for backbone and MTP."""
    config = build_config(
        options(
            "--recipe.model_shape=350m-v3",
            "--recipe.context.original_sequence_length=2048",
            "--recipe.context.scaling=yarn",
            f"--recipe.context.full_attn_layers_only={str(full_only).lower()}",
            f"--dataset.sequence_length={sequence_length}",
            "--model.mtp.num_layers=1",
            *(["--model.mtp.block.feed_forward.hidden_size=128"] if custom_mtp else []),
        )
    )
    assert config.train_module.max_sequence_length == sequence_length
    assert config.dataset.max_target_sequence_length == sequence_length
    assert config.model.block.sequence_mixer.rope.hope.training_sequence_length == 2048
    for idx, block in enumerate(config.model.resolved_block_configs):
        attention = block.sequence_mixer
        assert attention.rope.hope.training_sequence_length == 2048
        is_sliding = attention.sliding_window.should_use_swa(idx, config.model.n_layers)
        if full_only and is_sliding:
            assert attention.rope.scaling is None
        else:
            assert attention.rope.scaling == YaRNRoPEScalingConfig(
                factor=sequence_length / 2048, old_context_len=2048
            )
    mtp_block = config.model.mtp.block or config.model.resolved_block_configs[-1]
    assert mtp_block.sequence_mixer.rope.hope.training_sequence_length == 2048
    assert mtp_block.sequence_mixer.rope.scaling.factor == sequence_length / 2048
    # Scaling introduces no trainable parameters and survives serialized config round-trips.
    plain = build_config(
        options(
            "--recipe.model_shape=350m-v3",
            "--model.mtp.num_layers=1",
            *(["--model.mtp.block.feed_forward.hidden_size=128"] if custom_mtp else []),
        )
    )
    assert config.model.num_params == plain.model.num_params
    restored = TransformerConfig.from_dict(config.model.as_config_dict())
    assert restored == config.model


def test_fixed_hope_cutoff_without_scaling():
    config = build_config(
        options("--dataset.sequence_length=8192", "--recipe.context.original_sequence_length=2048")
    )
    assert config.model.block.sequence_mixer.rope.hope.training_sequence_length == 2048
    assert config.model.block.sequence_mixer.rope.scaling is None
    explicit = build_config(
        options(
            "--dataset.sequence_length=8192",
            "--model.block.sequence_mixer.rope.hope.training_sequence_length=2048",
        )
    )
    assert explicit.model.block.sequence_mixer.rope.hope.training_sequence_length == 2048


@pytest.mark.parametrize("sequence_length", [32, 64])
def test_hope_yarn_fizz_training(sequence_length, monkeypatch):
    """Run Muon updates through the extended-context recipe with gates, sinks, and MTP."""
    monkeypatch.setenv("WORLD_SIZE", "1")
    config = build_config(
        options(
            "--recipe.parallelism=single",
            "--recipe.context.original_sequence_length=8",
            "--recipe.context.scaling=yarn",
            f"--dataset.sequence_length={sequence_length}",
            f"--train_module.rank_microbatch_size={sequence_length}",
            "--train_module.optim.type=muon",
            "--train_module.compile_model=false",
            "--model.d_model=16",
            "--model.n_layers=2",
            "--model.vocab_size=32",
            "--dataset.tokenizer.vocab_size=32",
            "--model.block.sequence_mixer.backend=torch",
            "--model.block.sequence_mixer.head_dim=8",
            "--model.block.sequence_mixer.n_heads=2",
            "--model.block.sequence_mixer.n_kv_heads=1",
            "--model.block.sequence_mixer.gate={granularity: headwise, full_precision: true}",
            "--model.block.sequence_mixer.use_attention_sink=true",
            "--model.block.feed_forward.hidden_size=32",
            "--model.mtp.num_layers=1",
        )
    )
    module = config.train_module.build(
        config.model.build(init_device="meta"), device=torch.device("cpu")
    )
    module._trainer = Mock(max_steps=1000, global_step=100)
    before = module.model.mtp_modules["0"].proj.weight.detach().clone()
    module.train_batch({"input_ids": torch.randint(0, 32, (2, sequence_length))})
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in module.model.parameters()
    )
    module.optim_step()
    assert not torch.equal(before, module.model.mtp_modules["0"].proj.weight)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (["--recipe.context.scaling=yarn"], "requires recipe.context.original_sequence_length"),
        (["--recipe.context.original_sequence_length=0"], "positive"),
        (["--recipe.context.original_sequence_length=4096"], "no greater"),
        (
            [
                "--recipe.context.original_sequence_length=2048",
                "--dataset.sequence_length=8192",
                "--model.block.sequence_mixer.rope.hope.training_sequence_length=8192",
            ],
            "conflicts",
        ),
    ],
)
def test_context_extension_invalid_config(overrides, match):
    with pytest.raises(ValueError, match=match):
        build_config(options(*overrides))


def loop_options(*args):
    return options(
        "--recipe.data.mix=rambley_16k_pretrain_v1_1",
        "--recipe.loop.loop_counts=[2, 4]",
        "--recipe.loop.num_prelude_blocks=1",
        "--recipe.loop.num_loop_blocks=2",
        "--recipe.loop.num_coda_blocks=1",
        "--model.block.sequence_mixer.backend=torch",
        "--model.block.sequence_mixer.head_dim=8",
        "--model.block.sequence_mixer.n_heads=2",
        "--model.block.sequence_mixer.n_kv_heads=1",
        "--model.block.feed_forward.hidden_size=32",
        "--model.d_model=16",
        "--model.vocab_size=32",
        "--dataset.tokenizer.vocab_size=32",
        "--dataset.sequence_length=8",
        "--train_module.rank_microbatch_size=8",
        *args,
    )


def test_loop_recipe_builds_looped_model():
    config = build_config(loop_options())
    assert config.model.name == TransformerType.looped
    assert config.model.n_layers == 4
    assert config.model.loop == LoopConfig(
        loop_counts=[2, 4], num_prelude_blocks=1, num_loop_blocks=2, num_coda_blocks=1
    )
    assert config.model.loop.residual_gate is None
    restored = TransformerConfig.from_dict(config.model.as_config_dict())
    assert restored == config.model
    model = config.model.build()
    assert isinstance(model, LoopedTransformer)
    assert model.loop_residual_gate is None
    assert config.model.num_params == model.num_params


def test_loop_recipe_disabled():
    config = build_config(
        options("--recipe.data.mix=rambley_16k_pretrain_v1_1", "--recipe.loop=null")
    )
    assert config.model.loop is None
    assert config.model.name == TransformerType.default


def test_loop_num_loop_blocks_defaults_to_shape():
    from lobotomy.pretrain.models import MODEL_SHAPES

    config = build_config(
        options(
            "--recipe.data.mix=rambley_16k_pretrain_v1_1",
            "--recipe.loop.loop_counts=[2]",
            "--recipe.model_shape=10m-v3",
        )
    )
    layers = MODEL_SHAPES["10m-v3"]["n_layers"]
    assert config.model.loop is not None
    assert config.model.loop.num_loop_blocks == layers
    assert config.model.n_layers == layers


@pytest.mark.parametrize(
    ("residual_gate", "gate_type"),
    [
        ("infiloop", InfiLoopResidualGate),
        ("sigmoid", SigmoidResidualGate),
        ("dynamic_sigmoid", DynamicSigmoidResidualGate),
    ],
)
def test_loop_residual_gate_selection(residual_gate, gate_type):
    config = build_config(loop_options(f"--recipe.loop.residual_gate={residual_gate}"))
    assert config.model.loop is not None
    restored = TransformerConfig.from_dict(config.model.as_config_dict())
    assert restored == config.model
    model = config.model.build()
    assert isinstance(model.loop_residual_gate, gate_type)
    assert config.model.num_params == config.model.num_active_params == model.num_params


def test_loop_residual_gate_native_overrides():
    dynamic = build_config(
        loop_options(
            "--recipe.loop.residual_gate=dynamic_sigmoid",
            "--model.loop.residual_gate.rank=8",
            "--model.loop.residual_gate.init_value=0.25",
        )
    )
    assert dynamic.model.loop.residual_gate == DynamicSigmoidResidualGateConfig(
        rank=8, init_value=0.25
    )
    config = build_config(
        loop_options(
            "--model.loop.residual_gate.type=sigmoid",
            "--model.loop.residual_gate.init_value=0.5",
        )
    )
    assert config.model.loop is not None
    assert config.model.loop.residual_gate == SigmoidResidualGateConfig(init_value=0.5)
    config = build_config(
        loop_options(
            "--recipe.loop.residual_gate=infiloop",
            "--model.loop.residual_gate.beta_init=0.7",
        )
    )
    assert config.model.loop is not None
    assert config.model.loop.residual_gate == InfiLoopResidualGateConfig(beta_init=0.7)
    disabled = build_config(
        loop_options("--recipe.loop.residual_gate=sigmoid", "--model.loop.residual_gate.type=none")
    )
    assert disabled.model.loop is not None
    assert disabled.model.loop.residual_gate is None


def test_looped_fizz_training(monkeypatch):
    """Train a gated looped model through the actual Fizz training module."""
    monkeypatch.setenv("WORLD_SIZE", "1")
    config = build_config(
        loop_options("--recipe.loop.residual_gate=infiloop", "--recipe.parallelism=single")
    )
    module = config.train_module.build(
        config.model.build(init_device="meta"), device=torch.device("cpu")
    )
    trainer = Mock(max_steps=1000, global_step=100)
    module._trainer = trainer
    gate = module.model.loop_residual_gate
    gate_ids = {id(p) for p in gate.parameters()}
    for group in module.optim.param_groups:
        if any(id(p) in gate_ids for p in group["params"]):
            assert group["weight_decay"] == 0
    module.zero_grads()
    module.train_batch({"input_ids": torch.randint(0, 32, (2, 8))})
    for p in gate.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
    metrics = {c.args[0]: c.args[1] for c in trainer.record_metric.call_args_list}
    assert "num loops" in metrics
    assert any(name.startswith("CE loss (") for name in metrics)
    before = gate.score_weight.detach().clone()
    module.optim_step()
    assert not torch.equal(before, gate.score_weight)


def test_loop_model_overrides_require_the_recipe():
    mix = "--recipe.data.mix=rambley_16k_pretrain_v1_1"
    with pytest.raises(ValueError, match=r"requires recipe\.loop"):
        build_config(options(mix, "--model.loop.residual_gate.type=sigmoid"))
    with pytest.raises(ValueError, match=r"require recipe\.loop"):
        build_config(options(mix, "--model.loop.loop_counts=[3]"))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (["--recipe.engram.token_id_map_path=/tmp/token-ids.json"], "do not support Engram"),
        (["--model.engram.type=hashed"], "do not support Engram"),
        (["--model.attention_residual.block_size=1"], "attention residuals"),
        (
            ["--recipe.context.original_sequence_length=4", "--recipe.context.scaling=yarn"],
            "looped transformers",
        ),
        (["--model.loop.residual_gate.init_value=0.5"], "overriding residual gate parameters"),
    ],
)
def test_loop_incompatible_options(overrides, match):
    with pytest.raises(ValueError, match=match):
        build_config(loop_options(*overrides))


def test_mtp_fizz_ddp_training(tmp_path, monkeypatch):
    """Exercise the Fizz MTP model through real DDP and gradient accumulation."""
    from torch.distributed._composable.replicate import DDP

    from lobotomy.modeling.distributed import parallel
    from lobotomy.pretrain.models import MODEL_SHAPES

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(parallel._world_mesh, "mesh", None)
    monkeypatch.setitem(
        MODEL_SHAPES,
        "mtp_small",
        {
            "d_model": 16,
            "n_layers": 1,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 8,
            "hidden_size_multiple_of": 16,
        },
    )
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "mtp-rendezvous").as_uri(), rank=0, world_size=1
    )
    try:
        config = build_config(
            options(
                "--recipe.model_shape=mtp_small",
                "--recipe.parallelism=ddp",
                "--model.mtp.num_layers=1",
                "--model.block.sequence_mixer.backend=torch",
                "--model.vocab_size=32",
                "--dataset.tokenizer.vocab_size=32",
                "--dataset.sequence_length=8",
                "--train_module.rank_microbatch_size=8",
                "--train_module.compile_model=false",
            )
        )
        module = config.train_module.build(
            config.model.build(init_device="meta"), device=torch.device("cpu")
        )
        trainer = Mock(max_steps=1000, global_step=100)
        module._trainer = trainer
        assert isinstance(module.model, DDP)
        module.zero_grads()
        module.train_batch({"input_ids": torch.randint(0, 32, (2, 8))})
        for p in module.model.mtp_modules.parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
        module.optim_step()
        assert {p.dtype for p in module.model.parameters()} == {torch.float32}
        assert "MTP loss" in {c.args[0] for c in trainer.record_metric.call_args_list}
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("limit", ["10", "null"])
def test_swiglu_clamping_override(limit):
    cfg = build_config(options(f"--model.block.feed_forward.swiglu_limit={limit}"))
    restored = TransformerConfig.from_dict(cfg.model.as_config_dict())
    expected = 10.0 if limit == "10" else None
    assert restored.block.feed_forward.swiglu_limit == expected
    assert restored.block.feed_forward.build(restored.d_model).swiglu_limit == expected


def test_ungated_relu2_override():
    cfg = build_config(
        options(
            "--model.block.feed_forward.name=ungated",
            "--model.block.feed_forward.activation=relu2",
        )
    )
    restored = TransformerConfig.from_dict(cfg.model.as_config_dict())
    feed_forward_config = restored.block.feed_forward
    assert feed_forward_config.name == FeedForwardType.ungated
    assert feed_forward_config.activation == ActivationFunction.relu2

    feed_forward = feed_forward_config.build(restored.d_model)
    assert not feed_forward.gated
    assert not hasattr(feed_forward, "w3")

    # The reported size counts two projections instead of three.
    model = restored.build(init_device="meta")
    assert restored.num_params == sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("attention", ["default_swa", "default_noswa"])
@pytest.mark.parametrize("precision", ["bf16-mixed", "fp32", "bf16-native"])
@pytest.mark.parametrize("optimizer", ["schedule_free_plus_adamw", "muon", "mousse"])
def test_attention_sink_fizz_training(precision, attention, optimizer, monkeypatch):
    """Train sink biases through native Fizz overrides in every precision recipe."""
    monkeypatch.setenv("WORLD_SIZE", "1")
    cfg = build_config(
        options(
            f"--recipe.precision={precision}",
            f"--recipe.attention={attention}",
            "--recipe.parallelism=single",
            "--recipe.positional_encoding=rope",
            f"--train_module.optim.type={optimizer}",
            "--model.block.sequence_mixer.use_attention_sink=true",
            "--model.block.sequence_mixer.backend=torch",
            "--model.block.sequence_mixer.head_dim=8",
            "--model.block.sequence_mixer.n_heads=4",
            "--model.block.sequence_mixer.n_kv_heads=2",
            "--model.d_model=32",
            "--model.n_layers=2",
            "--model.block.feed_forward.hidden_size=64",
            "--model.vocab_size=32",
            "--dataset.tokenizer.vocab_size=32",
            "--dataset.sequence_length=8",
        )
    )
    restored = TransformerConfig.from_dict(cfg.model.as_config_dict())
    assert restored.block.sequence_mixer.use_attention_sink
    model = restored.build(init_device="meta")
    model.init_weights(device=torch.device("cpu"))
    sinks = [block.attention.sink_bias for block in model.blocks.values()]
    assert len(sinks) == 2
    for sink in sinks:
        assert sink.shape == (4,)
        assert sink.dtype == cfg.model.dtype.as_pt()
        torch.testing.assert_close(sink, torch.zeros_like(sink))
    optim = cfg.train_module.optim.build(model)
    if hasattr(optim, "set_total_steps"):
        optim.set_total_steps(1000)
    if hasattr(optim, "train"):
        optim.train()
    assert {p.dtype for p in model.parameters()} == {cfg.model.dtype.as_pt()}
    batch = torch.randint(0, 32, (2, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16-mixed"):
        logits = model(batch)
        loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), batch.flatten())
    loss.backward()
    for sink in sinks:
        assert torch.isfinite(sink.grad).all()
        assert sink.grad.abs().sum() > 0
    optim.latest_loss = loss.detach()
    optim.step()
    for sink in sinks:
        assert sink.abs().sum() > 0
        assert any(sink is p for group in optim.param_groups for p in group["params"])


@pytest.mark.parametrize("optimizer", ["schedule_free_adamw", "schedule_free_plus_adamw"])
def test_schedule_free_attention_residual_groups(optimizer):
    """Keep AttnRes exclusions when enabled while ordinary models build without them."""
    cfg = build_config(
        options(
            f"--train_module.optim.type={optimizer}",
            "--model.attention_residual.block_size=4",
            "--model.n_layers=2",
            "--model.block.sequence_mixer.backend=torch",
        )
    )
    model = cfg.model.build(init_device="meta")
    groups = cfg.train_module.optim.build_groups(model)
    residual_params = {
        id(p) for name, p in model.named_parameters() if ".query" in name or ".key_scale" in name
    }
    assert residual_params
    for group in groups:
        if any(id(p) in residual_params for p in group["params"]):
            assert group["weight_decay"] == 0.0


def test_attention_sink_fizz_default_backend():
    cfg = build_config(options("--model.block.sequence_mixer.use_attention_sink=true"))
    assert cfg.model.block.sequence_mixer.use_attention_sink
    assert cfg.model.block.sequence_mixer.backend == AttentionBackendName.flash_4


@pytest.mark.parametrize("backend", ["flash_2", "flash_3", "te"])
def test_attention_sink_fizz_unsupported_backend(backend):
    with pytest.raises(ValueError, match=r"Learned attention sinks require .* backend"):
        build_config(
            options(
                "--model.block.sequence_mixer.use_attention_sink=true",
                f"--model.block.sequence_mixer.backend={backend}",
            )
        )


def test_attention_sink_fizz_unsupported_fused():
    with pytest.raises(ValueError, match="require unfused attention"):
        build_config(
            options(
                "--model.block.sequence_mixer.use_attention_sink=true",
                "--model.block.sequence_mixer.name=fused",
            )
        )


@pytest.mark.parametrize(
    ("precision", "param", "autocast"),
    [
        ("bf16-mixed", DType.float32, DType.bfloat16),
        ("fp32", DType.float32, None),
        ("bf16-native", DType.bfloat16, None),
    ],
)
@pytest.mark.parametrize(
    ("parallelism", "world_size"),
    [("single", "1"), ("ddp", "1"), ("ddp", "2"), ("fsdp", "1"), ("fsdp", "4"), ("fsdp", "8")],
)
def test_precision_independent_of_parallelism(
    monkeypatch, precision, param, autocast, parallelism, world_size
):
    monkeypatch.setenv("WORLD_SIZE", world_size)
    cfg = build_config(
        options(
            f"--recipe.parallelism={parallelism}",
            f"--recipe.precision={precision}",
            "--model.block.sequence_mixer.backend=torch",
        ),
        [],
    )
    assert cfg.model.dtype == param
    assert cfg.train_module.autocast_precision == autocast
    if parallelism == "single":
        assert cfg.train_module.dp_config is None
    else:
        assert cfg.train_module.dp_config.name == parallelism
        assert cfg.train_module.dp_config.param_dtype == param
        assert cfg.train_module.dp_config.reduce_dtype == DType.float32
    assert "runtime_report" in cfg.trainer.callbacks


@pytest.mark.parametrize(("world_size", "expected"), [("1", None), ("2", "ddp")])
def test_auto_parallelism(monkeypatch, world_size, expected):
    monkeypatch.setenv("WORLD_SIZE", world_size)
    cfg = build_train_module(options(), 2048)
    assert (cfg.dp_config.name if cfg.dp_config else None) == expected


@pytest.mark.parametrize(
    ("parallelism", "field", "override"),
    [
        ("single", "dp_config", "{name: fsdp}"),
        ("ddp", "dp_config.name", "fsdp"),
        ("ddp", "dp_config.name", "hsdp"),
        ("ddp", "dp_config", "null"),
        ("ddp", "dp_config.param_dtype", "bfloat16"),
        ("fsdp", "dp_config.name", "ddp"),
        ("fsdp", "dp_config.name", "hsdp"),
        ("fsdp", "dp_config", "null"),
        ("fsdp", "dp_config.param_dtype", "bfloat16"),
    ],
)
def test_parallelism_override_conflicts(monkeypatch, parallelism, field, override):
    monkeypatch.setenv("WORLD_SIZE", "1")
    message = "data parallelism" if parallelism == "single" else "configuration conflicts"
    with pytest.raises(ValueError, match=message):
        build_config(
            options(f"--recipe.parallelism={parallelism}", f"--train_module.{field}={override}")
        )


@pytest.mark.parametrize("optimizer", ["mousse", "kl_soap", "skip_step_kl_soap"])
def test_fsdp_rejects_unsupported_optimizers(monkeypatch, optimizer):
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(ValueError, match="FSDP does not support"):
        build_config(options("--recipe.parallelism=fsdp", f"--train_module.optim.type={optimizer}"))


@pytest.mark.parametrize(("world_size", "microbatch"), [(4, 131072), (8, 65536)])
def test_fsdp_rambley_batch_settings(monkeypatch, world_size, microbatch):
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    args = options(
        "--recipe.parallelism=fsdp",
        "--recipe.model_shape=50m-v3",
        "--recipe.data.mix=rambley_16k_pretrain_v2",
        "--recipe.download.train=true",
        "--recipe.download.eval=true",
        "--recipe.eval.ppl=true",
        "--recipe.eval.downstream=true",
        "--trainer.callbacks.lm_evaluator.eval_interval=500",
        "--trainer.callbacks.downstream_evaluator.eval_interval=1000",
        "--trainer.callbacks.checkpointer.save_interval=2500",
        "--data_loader.global_batch_size=524288",
        f"--train_module.rank_microbatch_size={microbatch}",
        "--train_module.compile_mode=max-autotune-no-cudagraphs",
        "--train_module.max_grad_norm=1",
        "--train_module.optim.type=muon",
        "--train_module.optim.weight_decay=0.0",
        "--train_module.optim.weight_decay_mode=hyperball",
        "--train_module.optim.adam_weight_decay_mode=none",
        "--train_module.optim.lr=0.02",
        "--train_module.optim.aux_lr=0.002",
        "--train_module.optim.betas=[0.9,0.95]",
        "--train_module.scheduler.type=wsd",
        "--train_module.scheduler.warmup=1635",
        "--train_module.scheduler.decay=3270",
        "--train_module.scheduler.decay_fraction=null",
        "--model.block.name=default",
        "--model.block.sequence_mixer.backend=flex",
        "--model.block.sequence_mixer.use_attention_sink=true",
        "--model.block.sequence_mixer.gate={granularity: headwise, full_precision: true}",
        "--model.lm_head.loss_implementation=fused_linear",
        "--model.residual_dtype=bfloat16",
        "--model.attention_residual=null",
        "--model.mtp.num_layers=1",
        "--model.mtp.loss_weight=0.3",
    )
    cfg = build_config(args)
    assert cfg.train_module.dp_config.name == "fsdp"
    assert cfg.train_module.rank_microbatch_size * world_size == cfg.data_loader.global_batch_size
    assert {"lm_evaluator", "downstream_evaluator"} <= cfg.trainer.callbacks.keys()
    assert cfg.model.mtp == MTPConfig(num_layers=1, loss_weight=0.3)
    if world_size == 8:
        with pytest.raises(ValueError, match="global batch"):
            build_config(options(*args.overrides, "--train_module.rank_microbatch_size=131072"))


@pytest.mark.parametrize(
    "optimizer",
    [
        "muon",
        "mousse",
        "mechanic_adamw",
        "mechanic_muon",
        "skip_step_adamw",
        "schedule_free_adamw",
        "schedule_free_plus_adamw",
    ],
)
def test_shared_optimizer_options(optimizer):
    cfg = build_train_module(
        options(
            f"--train_module.optim.type={optimizer}",
            "--train_module.optim.lr=0.003",
            "--train_module.optim.betas=[0.9,0.98]",
        ),
        2048,
    )
    assert cfg.optim.lr == 0.003
    assert cfg.optim.betas == (0.9, 0.98)
    assert (cfg.scheduler is None) == optimizer.startswith("schedule_free")


@pytest.mark.parametrize("optimizer", ["muon", "mousse"])
def test_matrix_optimizer_auxiliary_options(optimizer):
    """Fizz overrides must produce independently scheduled matrix and AdamW groups."""
    config = build_config(
        options(
            f"--train_module.optim.type={optimizer}",
            "--train_module.optim.aux_lr=0.001",
            "--train_module.optim.weight_decay_mode=hyperball",
            "--train_module.optim.adam_weight_decay_mode=none",
            "--train_module.scheduler.type=wsd",
            "--train_module.scheduler.warmup=10",
        )
    )
    cfg = config.train_module
    assert cfg.optim.aux_lr == 0.001
    assert cfg.optim.weight_decay_mode == "hyperball"
    assert cfg.optim.adam_weight_decay_mode == "none"
    model = TransformerConfig.llama_like(d_model=16, n_layers=1, n_heads=2, vocab_size=32).build(
        init_device="cpu"
    )
    optim = cfg.optim.build(model)
    trainer = SimpleNamespace(global_step=5, max_steps=100)
    for group in optim.param_groups:
        initial_lr = 0.001 if group["algorithm"] == "adamw" else cfg.optim.lr
        cfg.scheduler.set_lr(group, trainer)
        assert group["initial_lr"] == initial_lr
        assert group["lr"] == pytest.approx(initial_lr / 2)


@pytest.mark.parametrize(
    "optimizer", ["muon", "mousse", "mechanic_adamw", "mechanic_muon", "skip_step_adamw"]
)
@pytest.mark.parametrize(
    ("stable", "interval", "points"),
    [
        (0, 6, [(0, 0.2), (1, 0.6), (2, 1.0), (4, 0.6), (6, 0.2), (7, 0.6)]),
        (2, 8, [(0, 0.2), (1, 0.6), (2, 1.0), (4, 1.0), (6, 0.6), (8, 0.2), (9, 0.6)]),
    ],
)
def test_fractionation_scheduler_in_fizz(optimizer, stable, interval, points):
    """Fizz's native overrides must repeat WSD for every optimizer parameter group."""
    overrides = [
        f"--train_module.optim.type={optimizer}",
        "--train_module.scheduler.type=fractionation",
        f"--train_module.scheduler.interval={interval}",
        "--train_module.scheduler.warmup=2",
        f"--train_module.scheduler.stable={stable}",
        "--train_module.scheduler.alpha_f=0.2",
    ]
    if optimizer in ("muon", "mousse", "mechanic_muon"):
        overrides.append("--train_module.optim.aux_lr=0.001")
    cfg = build_config(options(*overrides)).train_module
    assert isinstance(cfg.scheduler, FractionationScheduler)
    restored = type(cfg).from_dict(cfg.as_config_dict())
    assert restored.scheduler == cfg.scheduler

    model = TransformerConfig.llama_like(d_model=16, n_layers=1, n_heads=2, vocab_size=32).build(
        init_device="cpu"
    )
    optim = cfg.optim.build(model)
    trainer = Mock(global_step=0, max_steps=100)
    for step, fraction in points:
        trainer.global_step = step
        for group in optim.param_groups:
            cfg.scheduler.set_lr(group, trainer)
            assert group["lr"] == pytest.approx(group["initial_lr"] * fraction)
    if optimizer in ("muon", "mousse", "mechanic_muon"):
        assert {group["initial_lr"] for group in optim.param_groups} == {cfg.optim.lr, 0.001}


def test_fractionation_fizz_token_units_and_defaults():
    """Keep Fizz's warmup defaults and support token-based cycles through the CLI."""
    from lobotomy.pretrain.defaults import DEFAULT_WARMUP_STEPS

    cfg = build_config(
        options("--train_module.optim.type=muon", "--train_module.scheduler.type=fractionation")
    ).train_module
    assert cfg.scheduler.warmup == DEFAULT_WARMUP_STEPS
    assert cfg.scheduler.stable == 0
    cfg = build_config(
        options(
            "--train_module.optim.type=muon",
            "--train_module.scheduler.type=fractionation",
            "--train_module.scheduler.interval=8000",
            "--train_module.scheduler.warmup=2000",
            "--train_module.scheduler.units=tokens",
        )
    ).train_module
    assert cfg.scheduler.units == SchedulerUnits.tokens
    trainer = Mock(global_step=0, global_train_tokens_seen=1000, max_tokens=100_000)
    group = {"lr": 0.02}
    assert cfg.scheduler.set_lr(group, trainer) == pytest.approx(0.01)
    trainer.global_train_tokens_seen = 8000
    assert cfg.scheduler.set_lr(group, trainer) == 0.0
    trainer.global_train_tokens_seen = 9000
    assert cfg.scheduler.set_lr(group, trainer) == pytest.approx(0.01)


@pytest.mark.parametrize("optimizer", ["schedule_free_adamw", "schedule_free_plus_adamw"])
def test_fractionation_fizz_rejects_schedule_free(optimizer):
    """Fractionation follows the same external-scheduler restriction as other schedules."""
    with pytest.raises(ValueError, match="Schedule-free optimizers manage their own schedule"):
        build_config(
            options(
                f"--train_module.optim.type={optimizer}",
                "--train_module.scheduler.type=fractionation",
            )
        )


@pytest.mark.parametrize("optimizer", ["mechanic_adamw", "mechanic_muon"])
def test_mechanic_tuner_cli_options(optimizer):
    cfg = build_train_module(
        options(
            f"--train_module.optim.type={optimizer}",
            "--train_module.optim.s_init=0.01",
            "--train_module.optim.s_decay=0.02",
            "--train_module.optim.mechanic_betas=[0.8,0.98]",
            "--train_module.optim.mechanic_eps=1e-6",
            "--train_module.optim.store_delta=false",
        ),
        2048,
    )
    assert cfg.optim.s_init == 0.01
    assert cfg.optim.s_decay == 0.02
    assert cfg.optim.mechanic_betas == (0.8, 0.98)
    assert cfg.optim.mechanic_eps == 1e-6
    assert cfg.optim.store_delta is False


@pytest.mark.parametrize(
    ("load_mode", "trainer", "optim"),
    [("continue", False, True), ("resume", True, True), ("weights", False, False)],
)
def test_checkpoint_modes(load_mode, trainer, optim):
    cfg = build_config(
        options("--trainer.load_path=/tmp/old", f"--recipe.load_mode={load_mode}"), []
    )
    assert cfg.trainer.load_trainer_state is trainer
    assert cfg.trainer.load_optim_state is optim


def test_dry_run_does_not_download(monkeypatch):
    from lobotomy.pretrain import config

    monkeypatch.setattr(
        config, "predownload_data", lambda *a, **kw: pytest.fail("download during dry run")
    )
    cfg = build_config(
        options(
            "--recipe.download.train=true",
            "--train_module.optim.type=mousse",
            "--train_module.scheduler.type=linear_with_warmup",
        ),
        [
            "train_module.scheduler.alpha_f=0.0",
            "train_module.optim.weight_decay_mode=adamc",
        ],
    )
    assert cfg.train_module.scheduler.alpha_f == 0.0
    assert cfg.train_module.optim.weight_decay_mode == "adamc"
    assert cfg.dataset.mix_base_dir == "/tmp/fizz-work/data"
    assert cfg.dataset.mix_override_roots is True


def test_inconsistent_overrides_rejected():
    shape = "--recipe.model_shape=350m-v3"
    with pytest.raises(ValueError, match="Precision overrides"):
        build_config(options(shape), ["model.dtype=bfloat16"])
    with pytest.raises(ValueError, match="FP32 computation"):
        build_config(options(shape, "--recipe.precision=fp32"), [])
    with pytest.raises(ValueError, match="global batch"):
        build_config(options(shape, "--train_module.rank_microbatch_size=6144"), [])


@pytest.mark.parametrize(
    "backend", [AttentionBackendName.flash_npu, AttentionBackendName.flash_npu_3]
)
def test_flash_npu_precision(backend):
    args = ("--recipe.model_shape=350m-v3", f"--model.block.sequence_mixer.backend={backend}")
    cfg = build_config(options(*args, "--recipe.precision=bf16-native"), [])
    assert cfg.model.block.sequence_mixer.backend == backend
    with pytest.raises(ValueError, match="FP32 computation"):
        build_config(options(*args, "--recipe.precision=fp32"), [])


def test_npu_fusion_with_learned_sinks():
    cfg = build_config(
        options(
            "--recipe.model_shape=350m-v3",
            "--recipe.precision=bf16-native",
            "--model.block.sequence_mixer.backend=npu_fusion",
            "--model.block.sequence_mixer.use_attention_sink=true",
        ),
        [],
    )
    attention = cfg.model.block.sequence_mixer
    assert attention.backend == AttentionBackendName.npu_fusion
    assert attention.use_attention_sink


def test_explicit_single_rejects_multiple_processes(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="WORLD_SIZE=1"):
        build_train_module(options("--recipe.parallelism=single"), 2048)


@pytest.mark.parametrize(
    ("name", "width", "layers"),
    [
        ("10m-v3", 192, 16),
        ("50m-v3", 448, 18),
        ("350m-v3", 1024, 28),
        ("150m-v3.1", 768, 23),
        ("sub-3m-v4", 72, 21),
    ],
)
def test_model_and_data_defaults_preserved(name, width, layers):
    cfg = build_config(
        options(f"--recipe.model_shape={name}", "--recipe.data.mix=rambley_16k_pretrain_v2")
    )
    assert cfg.model.d_model == width
    assert cfg.model.n_layers == layers
    assert cfg.model.tie_word_embeddings
    assert cfg.model.block.sequence_mixer.sliding_window.pattern == [512, 512, -1]
    assert cfg.dataset.sequence_length == 2048
    assert cfg.data_loader.global_batch_size == 1048576


def test_10m_v3_resolved_dimensions():
    """The preset resolves to the 50m-v3 head geometry at a tenth of the parameters."""
    cfg = build_config(
        options("--recipe.model_shape=10m-v3", "--recipe.data.mix=rambley_16k_pretrain_v2")
    ).model
    mixer = cfg.block.sequence_mixer
    assert (mixer.n_heads, mixer.n_kv_heads, mixer.head_dim) == (12, 2, 32)
    assert cfg.block.feed_forward.hidden_size == 480
    assert (cfg.num_params, cfg.num_non_embedding_params) == (10_335_424, 7_189_696)


def test_10m_v3_trained_size_with_vha_and_hyper_connections():
    """The trained VHA expansion 2 and 4-stream hyper-connection model stays under 10M."""
    cfg = build_config(
        options(
            "--recipe.model_shape=10m-v3",
            "--recipe.data.mix=rambley_16k_pretrain_v2",
            "--model.block.sequence_mixer.name=virtual",
            "--model.block.sequence_mixer.virtual_expansion=2",
            "--model.hyper_connection.preset=identity_hc",
        )
    ).model
    mixer = cfg.block.sequence_mixer
    assert (mixer.n_heads // mixer.virtual_expansion, mixer.n_kv_heads) == (6, 2)
    assert (cfg.num_params, cfg.num_non_embedding_params) == (9_976_448, 6_830_720)
    assert cfg.num_params < 10_000_000


def test_50m_v3_resolved_dimensions():
    """The width multiplier and head dimension resolve to the trained 50m-v3 dimensions."""
    cfg = build_config(
        options("--recipe.model_shape=50m-v3", "--recipe.data.mix=rambley_16k_pretrain_v2")
    ).model
    mixer = cfg.block.sequence_mixer
    assert (mixer.n_heads, mixer.n_kv_heads, mixer.head_dim) == (16, 2, 64)
    assert cfg.block.feed_forward.hidden_size == 1120
    assert (cfg.num_params, cfg.num_non_embedding_params) == (53_051_840, 45_711_808)


def test_350m_v3_resolved_dimensions():
    """The preset resolves to the head geometry and parameter counts it documents."""
    cfg = build_config(
        options("--recipe.model_shape=350m-v3", "--recipe.data.mix=rambley_16k_pretrain_v2")
    ).model
    mixer = cfg.block.sequence_mixer
    assert (mixer.n_heads, mixer.n_kv_heads, mixer.head_dim) == (16, 2, 128)
    assert cfg.block.feed_forward.hidden_size == 2560
    assert (cfg.num_params, cfg.num_non_embedding_params) == (369_221_632, 352_444_416)


def test_350m_v3_trained_size_with_vha_and_hyper_connections():
    """The trained VHA expansion 2 and 4-stream hyper-connection model stays under 350M."""
    cfg = build_config(
        options(
            "--recipe.model_shape=350m-v3",
            "--recipe.data.mix=rambley_16k_pretrain_v2",
            "--model.block.sequence_mixer.name=virtual",
            "--model.block.sequence_mixer.virtual_expansion=2",
            "--model.hyper_connection.preset=identity_hc",
        )
    ).model
    mixer = cfg.block.sequence_mixer
    assert (mixer.n_heads // mixer.virtual_expansion, mixer.n_kv_heads) == (8, 2)
    assert (cfg.num_params, cfg.num_non_embedding_params) == (342_618_160, 325_840_944)


@pytest.mark.parametrize(
    ("name", "total", "non_embedding", "budget"),
    [
        ("10m-v3", 10_335_424, 7_189_696, 11_000_000),
        ("50m-v3", 53_051_840, 45_711_808, 54_000_000),
    ],
)
def test_rambley_parameter_budget(name, total, non_embedding, budget):
    """Keep complete Rambley 16k presets below their budgets using actual parameters."""
    from lobotomy.data import TokenizerConfig

    cfg = build_config(
        options(f"--recipe.model_shape={name}", "--recipe.data.mix=rambley_16k_pretrain_v2")
    )
    assert cfg.dataset.tokenizer == TokenizerConfig.rambley_v1_16k()
    assert cfg.model.vocab_size == 16384
    assert 0.9 * budget < cfg.model.num_params < budget
    model = cfg.model.build(init_device="meta")
    assert model.num_params == cfg.model.num_params == total
    assert model.num_non_embedding_params == cfg.model.num_non_embedding_params == non_embedding
    assert model.lm_head.w_out.weight is model.embeddings.weight


def test_model_preset_overrides_factory_defaults(monkeypatch):
    from lobotomy.data import TokenizerConfig
    from lobotomy.modeling.nn.feed_forward import FeedForwardConfig
    from lobotomy.modeling.nn.lm_head import LMHeadConfig
    from lobotomy.pretrain.models import MODEL_SHAPES, build_model

    head = LMHeadConfig(bias=False)
    monkeypatch.setitem(
        MODEL_SHAPES,
        "custom",
        {
            "d_model": 192,
            "n_layers": 2,
            "n_heads": 6,
            "head_dim": 64,
            "qk_norm": False,
            "hidden_size_multiplier": 1.0,
            "tie_word_embeddings": False,
            "feed_forward": FeedForwardConfig(hidden_size=512),
            "lm_head": head,
            "block_overrides": {},
        },
    )
    model = build_model(
        Recipe(model_shape="custom", positional_encoding="rope"), TokenizerConfig.rambley_v1_16k()
    )
    assert model.block.sequence_mixer.head_dim == 64
    assert model.block.sequence_mixer.qk_norm is None
    assert model.block.feed_forward.hidden_size == 512
    assert not model.tie_word_embeddings
    assert model.lm_head is head
    assert model.block_overrides == {}


@pytest.mark.parametrize("optimizer", ["muon", "mousse"])
def test_fp32_weights_bf16_compute_and_optimizer_state(optimizer, caplog):
    """Exercise real forward/backward/update and reporting, not only config fields."""
    opts = options(
        f"--train_module.optim.type={optimizer}",
        "--train_module.compile_model=false",
        "--model.block.sequence_mixer.backend=torch",
        "--train_module.rank_microbatch_size=16",
    )
    cfg = build_train_module(opts, 8)
    model_cfg = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=64,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        hidden_size_multiple_of=16,
        qk_norm=True,
        attn_backend=AttentionBackendName.torch,
        tie_word_embeddings=True,
        block_name=TransformerBlockType.reordered_norm,
    )
    module = cfg.build(model_cfg.build(init_device="meta"), device=torch.device("cpu"))
    callback = RuntimeReportCallback()
    callback.trainer = SimpleNamespace(
        train_module=module, data_loader=SimpleNamespace(global_batch_size=16)
    )
    with caplog.at_level("INFO"):
        callback.pre_train()
        logits = module.model_forward(torch.randint(0, 64, (2, 8)))
        assert logits.dtype == torch.bfloat16
        logits.float().square().mean().backward()
        module.optim.step()
        callback.post_step()
    assert {p.dtype for p in module.model.parameters()} == {torch.float32}
    states = [s for s in module.optim.state.values() if "momentum_buffer" in s]
    assert states
    assert all(s["momentum_buffer"].dtype == torch.float32 for s in states)
    module.optim.load_state_dict(copy.deepcopy(module.optim.state_dict()))
    assert all(
        s["momentum_buffer"].dtype == torch.float32
        for s in module.optim.state.values()
        if "momentum_buffer" in s
    )
    assert "Allocated optimizer tensor-state dtypes" in caplog.text


def test_singleton_ddp_keeps_fp32_weights(tmp_path):
    """The real DDP construction must not downcast persistent weights."""
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    try:
        opts = options(
            "--recipe.parallelism=ddp",
            "--train_module.optim.type=mousse",
            "--train_module.compile_model=false",
            "--model.block.sequence_mixer.backend=torch",
            "--train_module.rank_microbatch_size=16",
        )
        config = TransformerConfig.llama_like(
            d_model=16,
            vocab_size=64,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            head_dim=8,
            hidden_size_multiple_of=16,
            attn_backend=AttentionBackendName.torch,
        )
        module = build_train_module(opts, 8).build(
            config.build(init_device="meta"), device=torch.device("cpu")
        )
        logits = module.model_forward(torch.randint(0, 64, (2, 8)))
        assert logits.dtype == torch.bfloat16
        logits.float().square().mean().backward()
        module.optim.step()
        assert {p.dtype for p in module.model.parameters()} == {torch.float32}
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("optimizer", ["skip_step_adamw", "muon", "mousse"])
@pytest.mark.parametrize("mode", ["hyperball", "none"])
def test_weight_decay_mode_cli(optimizer, mode):
    cfg = build_config(
        options(
            f"--train_module.optim.type={optimizer}",
            f"--train_module.optim.weight_decay_mode={mode}",
        ),
        [],
    )
    assert cfg.train_module.optim.weight_decay_mode == mode


def test_schedule_free_weight_decay_mode_cli():
    config = build_config(options("--train_module.optim.weight_decay_mode=hyperball"), [])
    assert config.train_module.optim.weight_decay_mode == "hyperball"


@pytest.mark.parametrize(
    "mix", ["rambley_16k_pretrain_v2", "rambley_16k_instruct_v1", "openwebtext2"]
)
def test_individual_rambley_mix_config(mix):
    from lobotomy.data import DataMix, TokenizerName
    from lobotomy.pretrain.data import lm_eval_enabled

    opts = options(f"--recipe.data.mix={mix}", "--recipe.eval.downstream=true")
    cfg = build_config(opts, [])
    assert cfg.dataset.tokenizer.identifier == TokenizerName.rambley_v1_16k
    assert cfg.dataset.tokenizer.bos_token_id is None
    assert cfg.trainer.callbacks["downstream_evaluator"].tokenizer == cfg.dataset.tokenizer
    opts.overrides = [v for v in opts.overrides if not v.startswith("--recipe.eval.ppl=")]
    assert not lm_eval_enabled(build_config(opts).recipe)
    opts.overrides.append("--recipe.data.eval_root=/rambley-eval")
    assert lm_eval_enabled(build_config(opts).recipe)
    dataset = build_config(opts, []).trainer.callbacks["lm_evaluator"].eval_dataset
    assert dataset.mix == DataMix.wildai_ppl_eval
    assert dataset.max_instances == 10_000
    assert dataset.mix_base_dir == "/rambley-eval"
    assert dataset.tokenizer == cfg.dataset.tokenizer


@pytest.mark.parametrize("source_root", [None, "hf://buckets/test/custom/train"])
def test_wildai_eval_predownload(monkeypatch, tmp_path, source_root):
    from lobotomy.data import DataMix, TokenizerName
    from lobotomy.pretrain import config, data

    module = config
    opts = options(
        "--recipe.data.mix=rambley_16k_pretrain_v2",
        "--recipe.download.eval=true",
        f"--recipe.download.directory={tmp_path}",
    )
    opts.overrides = [v for v in opts.overrides if not v.startswith("--recipe.eval.ppl=")]
    opts.dry_run = False
    if source_root:
        opts.overrides.append(f"--recipe.data.eval_root={source_root}")
    downloads = []
    monkeypatch.setattr(module, "predownload_eval_data", lambda *a, **kw: downloads.append((a, kw)))
    cfg = module.build_config(opts, [])
    module.prepare_data(cfg)
    trainer = cfg.trainer
    dataset = trainer.callbacks["lm_evaluator"].eval_dataset
    assert dataset.mix == DataMix.wildai_ppl_eval
    assert dataset.max_instances == 10_000
    assert dataset.mix_base_dir == str(tmp_path / "eval-data")
    assert downloads[0][0][0] == (source_root or data.WILDAI_PPL_EVAL_DATA_ROOT)
    assert downloads[0][1]["mix"] == DataMix.wildai_ppl_eval
    paths, labels = dataset.mix.build(dataset.mix_base_dir, TokenizerName.rambley_v1_16k)
    assert paths == [
        str(
            tmp_path
            / "eval-data/preprocessed/wildai-human/v1/Rambley-Tokenizer-v1-16k/part-00-00000.npy"
        )
    ]
    assert labels == ["wildai-human-train-sample"]


def test_shared_download_dir_keeps_work_dirs_separate():
    config = build_config(
        options("--recipe.download.train=true", "--recipe.download.directory=/shared/fizz-data"), []
    )
    assert config.dataset.mix_base_dir == "/shared/fizz-data"
    assert config.dataset.mix_override_roots
    assert config.dataset.work_dir == "/tmp/fizz-work"
    assert config.trainer.work_dir == "/tmp/fizz-work"


def test_predownload_groups_hf_files_and_preserves_other_schemes(monkeypatch, tmp_path):
    from lobotomy.data import predownload
    from lobotomy.io import _hf_bucket

    calls = []
    others = []
    monkeypatch.setattr(
        _hf_bucket, "download_files", lambda files, batch_size: calls.append((files, batch_size))
    )
    monkeypatch.setattr(
        predownload, "_download_file", lambda remote, local: others.append((remote, local))
    )
    first = ("hf://buckets/test/data/a.npy", str(tmp_path / "a.npy"))
    second = ("hf://buckets/test/data/b.npy", str(tmp_path / "b.npy"))
    other = ("https://example.com/c.npy", str(tmp_path / "c.npy"))
    predownload._predownload_files([first, second, first, other], 2, batch_size=32)
    assert len(calls) == 1
    assert len(calls[0][0]) == 2
    assert calls[0][1] == 32
    assert others == [other]
    with pytest.raises(ValueError, match="Different sources"):
        predownload._predownload_files([first, (second[0], first[1])], 2)


def test_predownload_batch_size_reaches_downloader(monkeypatch):
    from lobotomy.pretrain import config

    calls = []
    monkeypatch.setattr(config, "predownload_data", lambda *args: calls.append(args))
    opts = options(
        "--recipe.download.train=true",
        "--recipe.download.batch_size=64",
        "--recipe.download.directory=/shared/fizz-data",
    )
    opts.dry_run = False
    prepare_data(build_config(opts, []))
    assert calls[0][3] == "/shared/fizz-data"
    assert calls[0][-1] == 64


def test_shared_download_dir_for_eval():
    opts = options("--recipe.download.eval=true", "--recipe.download.directory=/shared/fizz-data")
    opts.overrides = [v for v in opts.overrides if not v.startswith("--recipe.eval.ppl=")]
    config = build_config(opts, [])
    assert (
        config.trainer.callbacks["lm_evaluator"].eval_dataset.mix_base_dir
        == "/shared/fizz-data/eval-data"
    )


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        ([], None),
        (["--model.engram.type=hashed"], "hashed"),
        (["--model.engram.type=tensorized"], "tensorized"),
    ],
)
@pytest.mark.parametrize(
    ("precision", "dtype"), [("bf16-mixed", DType.float32), ("bf16-native", DType.bfloat16)]
)
def test_engram_cli_selection(selector, expected, precision, dtype):
    cfg = build_config(
        options(
            *selector,
            f"--recipe.precision={precision}",
            *(
                [
                    "--model.engram.layers=[0,6]",
                    "--model.engram.table_size=31",
                    "--model.engram.rank=4",
                ]
                if expected
                else []
            ),
        ),
        [],
    )
    if expected is None:
        assert cfg.model.engram is None
    else:
        assert cfg.model.engram.type == expected
        assert cfg.model.engram.layers == (0, 6)
        assert cfg.model.engram.dtype == dtype
        assert cfg.model.engram.padding_token_id == cfg.dataset.tokenizer.pad_token_id
        assert cfg.model.engram.table_size == 31
        assert cfg.model.engram.rank == 4
        assert any(
            "engrams.*" in group.params[0] for group in cfg.train_module.optim.group_overrides
        )


def test_engram_map_padding_and_overrides(tmp_path):
    import json

    from lobotomy.data import TokenizerConfig
    from lobotomy.pretrain.engram import configure_engram

    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps([0, 0, 1, 2]))
    cfg = TransformerConfig.olmo2_1M(vocab_size=8)
    tokenizer = TokenizerConfig(vocab_size=4, eos_token_id=3, pad_token_id=2)
    from lobotomy.experiments.nn.engram import EngramConfig

    cfg.engram = EngramConfig()
    recipe = Recipe()
    recipe.engram.token_id_map_path = str(mapping)
    configure_engram(recipe, cfg, tokenizer)
    assert cfg.engram.token_id_map == [0, 0, 1, 2, 3, 4, 5, 6]
    result = build_config(
        options("--model.engram.type=hashed"),
        ["model.engram.max_order=4", "model.engram.table_size=17"],
    )
    assert result.model.engram.max_order == 4
    assert result.model.engram.table_size == 17
    with pytest.raises(OLMoConfigurationError, match="layer index"):
        build_config(options("--model.engram.type=hashed", "--model.engram.layers=[99]"), [])
    with pytest.raises(ValueError, match="dtype"):
        build_config(options("--model.engram.type=hashed"), ["model.engram.dtype=bfloat16"])


@pytest.mark.parametrize("variant", ["hashed", "tensorized", "shared", "shared_hashed"])
@pytest.mark.parametrize("optimizer", ["muon", "mousse"])
def test_engram_matrix_optimizer_update(variant, optimizer):
    from lobotomy.experiments.nn.engram import EngramConfig

    opts = options(
        f"--train_module.optim.type={optimizer}",
        "--train_module.compile_model=false",
        "--model.block.sequence_mixer.backend=torch",
        "--train_module.rank_microbatch_size=16",
    )
    cfg = build_train_module(opts, 8)
    model_cfg = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=64,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        hidden_size_multiple_of=16,
        qk_norm=True,
        attn_backend=AttentionBackendName.torch,
        tie_word_embeddings=True,
        block_name=TransformerBlockType.reordered_norm,
    )
    model_cfg.engram = EngramConfig(
        type=(
            "hashed"
            if variant == "shared_hashed"
            else "tensorized"
            if variant == "shared"
            else variant
        ),
        share_factors=variant.startswith("shared"),
        num_heads=2,
        embedding_dim=8,
        table_size=17,
        rank=4,
    )
    model = model_cfg.build(init_device="meta")
    categories = cfg.optim.categorize_parameters(model)
    assert "engrams.0.conv.weight" in categories["vector"]
    assert "engrams.0.key.weight" in categories["matrix"]
    component = "tables" if variant in ("hashed", "shared_hashed") else "factors"
    factor_name = (
        f"engram_factors.{component}.0.weight"
        if variant.startswith("shared")
        else f"engrams.0.{component}.0.weight"
    )
    assert factor_name in categories["embed"]
    module = cfg.build(model, device=torch.device("cpu"))
    memory = module.model.engrams["0"]
    before = memory.value.weight.detach().clone()
    logits = module.model_forward(torch.randint(0, 64, (2, 8)))
    logits.float().square().mean().backward()
    module.optim.step()
    assert not torch.equal(before, memory.value.weight)
    assert torch.isfinite(memory.conv.weight).all()


def test_shared_engram_cli_and_precision():
    cfg = build_config(
        options(
            "--model.engram.type=tensorized",
            "--model.engram.share_factors=true",
            "--model.engram.layers=[2,5,8,11,12]",
            "--recipe.model_shape=50m-v3",
            "--model.engram.rank=8",
        ),
        [],
    )
    assert cfg.model.engram.share_factors
    assert cfg.model.engram.layers == (2, 5, 8, 11, 12)
    assert cfg.model.engram.dtype == cfg.model.dtype
    assert cfg.train_module.optim.group_overrides[-1].params == ["engram_factors.factors.*.weight"]
    assert cfg.model.build(init_device="meta").num_params == cfg.model.num_params
    hashed = build_config(
        options("--model.engram.type=hashed", "--model.engram.share_factors=true"), []
    )
    assert hashed.model.engram.share_factors
    assert hashed.train_module.optim.group_overrides[-1].params == [
        "engram_factors.tables.*.weight"
    ]
    assert hashed.model.build(init_device="meta").num_params == hashed.model.num_params


@pytest.mark.parametrize(
    "mode", ["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"]
)
def test_compile_mode_reaches_model_regions(monkeypatch, mode):
    from lobotomy.modeling.nn.transformer.parallel import parallelize_model
    from lobotomy.runtime.accelerator import CPUAccelerator

    monkeypatch.setattr(CPUAccelerator, "supports_compile", True)

    cfg = build_config(options(f"--train_module.compile_mode={mode}"), [])
    assert cfg.train_module.compile_mode == mode
    model = TransformerConfig.llama_like(d_model=32, n_layers=2, n_heads=2, vocab_size=128).build()
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.nn.Module, "compile", lambda self, **kwargs: calls.append((self, kwargs))
    )
    parallelize_model(
        model,
        world_mesh=None,
        device=torch.device("cpu"),
        compile_model=True,
        compile_mode=cfg.train_module.compile_mode,
    )
    assert [module for module, _ in calls] == [*model.blocks.values(), model.lm_head]
    assert all(kwargs == {"fullgraph": False, "mode": mode} for _, kwargs in calls)


def test_compile_mode_default_override_and_disabled(monkeypatch):
    from lobotomy.modeling.nn.transformer.parallel import parallelize_model

    assert build_config(options(), []).train_module.compile_mode == "default"
    cfg = build_config(
        options("--train_module.compile_model=false"), ["train_module.compile_mode=max-autotune"]
    )
    assert cfg.train_module.compile_mode == "max-autotune"
    assert not cfg.train_module.compile_model
    model = TransformerConfig.llama_like(d_model=32, n_layers=2, n_heads=2, vocab_size=128).build()

    def unexpected_compile(*args, **kwargs):
        pytest.fail("Compilation must remain disabled")

    monkeypatch.setattr(torch.nn.Module, "compile", unexpected_compile)
    parallelize_model(
        model,
        world_mesh=None,
        device=torch.device("cpu"),
        compile_model=cfg.train_module.compile_model,
        compile_mode=cfg.train_module.compile_mode,
    )


def test_bf16_residual_option_preserves_weight_precision():
    cfg = build_config(options("--model.residual_dtype=bfloat16"), [])
    assert cfg.model.residual_dtype == DType.bfloat16
    assert cfg.model.dtype == DType.float32
    assert cfg.train_module.autocast_precision == DType.bfloat16
    assert build_config(options(), []).model.residual_dtype is None
    with pytest.raises(ValueError, match="BF16 residuals require"):
        build_config(options("--model.residual_dtype=bfloat16", "--recipe.precision=fp32"), [])


def test_bf16_residual_forward_backward_and_optimizer_state():
    from lobotomy.modeling.nn.residual_stream import ResidualStream

    torch.manual_seed(12)
    cfg = TransformerConfig.llama_like(
        d_model=32,
        n_layers=2,
        n_heads=2,
        vocab_size=128,
        block_name=TransformerBlockType.reordered_norm,
        qk_norm=True,
        tie_word_embeddings=True,
    )
    baseline = cfg.build()
    baseline.init_weights()
    cfg.residual_dtype = DType.bfloat16
    model = cfg.build()
    model.load_state_dict(baseline.state_dict())
    assert model.embeddings.weight is model.lm_head.w_out.weight
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert model.state_dict().keys() == baseline.state_dict().keys()
    seen = []
    handles = [
        module.dropout.register_forward_hook(lambda module, args, output: seen.append(output.dtype))
        for module in model.modules()
        if isinstance(module, ResidualStream)
    ]
    input_ids = torch.randint(0, 128, (2, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = baseline(input_ids)
        actual = model(input_ids)
    assert seen == [torch.bfloat16] * 4
    # A rounding change is intentional; guard against a large numerical deviation.
    assert (actual.float() - expected.float()).norm() / expected.float().norm() < 0.03
    expected.float().square().mean().backward()
    actual.float().square().mean().backward()
    for p, reference in zip(model.parameters(), baseline.parameters(), strict=False):
        assert p.grad is not None
        assert p.grad.dtype == torch.float32
        assert torch.isfinite(p.grad).all()
        assert (p.grad - reference.grad).norm() / reference.grad.norm().clamp_min(1e-8) < 0.08
    from lobotomy.train.optim import MuonConfig

    optimizer = MuonConfig(weight_decay_mode="hyperball").build(model)
    optimizer.step()
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                assert value.dtype == torch.float32
    for handle in handles:
        handle.remove()


# Captured from the supplied command before replacing the legacy mixed CLI.
RAMBLEY_ARGS = [
    "--recipe.model_shape=10m-v3",
    "--recipe.data.mix=rambley_16k_pretrain_v2",
    "--recipe.download.train=true",
    "--recipe.eval.ppl=false",
    "--recipe.eval.downstream=true",
    "--trainer.save_folder=hf://buckets/allura-forge/rambley-v2-50m-ckpts/10m-2.2-run3",
    "--trainer.work_dir=./work/rambley-v2-50m",
    "--trainer.callbacks.wandb.name=rambley-v2.2-10m",
    "--trainer.callbacks.wandb.project=rambley-v2.1",
    "--trainer.callbacks.downstream_evaluator.eval_interval=2500",
    "--data_loader.global_batch_size=524288",
    "--data_loader.prefetch_factor=2",
    "--train_module.rank_microbatch_size=524288",
    "--train_module.optim.type=muon",
    "--train_module.optim.lr=0.02",
    "--train_module.optim.weight_decay=0.0",
    "--train_module.optim.weight_decay_mode=hyperball",
    "--train_module.optim.adam_weight_decay_mode=none",
    "--train_module.scheduler.type=linear_with_warmup",
    "--train_module.scheduler.warmup=2500",
    "--train_module.scheduler.alpha_f=0.0",
    "--train_module.compile_mode=max-autotune-no-cudagraphs",
    "--model.lm_head.loss_implementation=fused_linear",
    "--model.block.sequence_mixer.backend=flash_4",
    "--model.residual_dtype=bfloat16",
]


def test_rambley_command_preserves_effective_configuration():
    import json
    from pathlib import Path

    expected = json.loads(
        (Path(__file__).parent / "fixtures/fizz_pretrain_before.json").read_text()
    )
    from lobotomy.cli.scripts.migrate_core_checkpoint import migrate_config

    expected = migrate_config(expected)
    expected["model"]["block"]["name"] = "default"
    expected["train_module"]["optim"]["embedding_weight_decay"] = 0.0
    expected["train_module"]["sfplus_diagnostics_interval"] = 0
    expected["train_module"]["sfplus_diagnostics_prediction_tokens"] = 0
    # The disabled Comet callback no longer inherits the W&B run name.
    expected["trainer"]["callbacks"]["comet"]["name"] = None
    expected["model"]["attention_residual"] = None
    expected["model"]["block"].pop("feed_forward_moe")
    expected["train_module"].pop("ep_config")
    expected["train_module"].pop("cp_config")
    expected["train_module"].pop("pp_config")
    expected["train_module"].pop("tp_config")
    expected["model"]["mtp"] = None
    expected["model"]["block"]["feed_forward"]["swiglu_limit"] = None
    expected["model"]["block"]["sequence_mixer"]["use_attention_sink"] = False
    # Newly optional fields preserve the historical behavior when unset.
    expected["train_module"]["optim"]["aux_lr"] = None
    expected["train_module"]["patch"] = None
    expected["train_module"]["gem"] = None
    expected["model"]["hyper_connection"] = None
    expected["model"]["loop"] = None
    expected["model"]["block"]["sequence_mixer"]["dynamic_conv"] = None
    expected["model"]["block"]["sequence_mixer"]["postmix_rank"] = None
    expected["model"]["block"]["sequence_mixer"]["virtual_expansion"] = None
    expected["model"]["block"]["sequence_mixer"]["virtual_kernel_backend"] = "auto"
    expected["train_module"]["float8_config"]["ao_mxfp8"] = None
    expected["train_module"]["float8_config"]["modules_to_convert"] = None
    expected["model"]["block"]["branch_input_dropout"] = None
    expected["model"]["block"]["sequence_mixer"]["qk_norm"]["alpha"] = None
    expected["model"]["block"]["layer_norm"]["alpha"] = None
    expected["model"]["lm_head"]["layer_norm"]["alpha"] = None
    expected["train_module"]["npu_graph"] = False
    expected["model"]["block"]["feed_forward"]["dedup"] = True
    expected["model"]["block"]["feed_forward"]["offload"] = False
    # The legacy 10m preset was replaced by 10m-v3; other command settings are unchanged.
    expected["model"]["n_layers"] = 16
    expected["model"]["block"]["sequence_mixer"]["n_heads"] = 12
    expected["model"]["block"]["feed_forward"]["hidden_size"] = 480
    expected["dataset"]["mix_base_dir"] = "work/rambley-v2-50m/data"
    # Rambley uses EOS-only documents in both training and downstream evaluation, and the
    # tokenizer has since moved namespaces on the Hub.
    expected["dataset"]["tokenizer"]["bos_token_id"] = None
    expected["dataset"]["tokenizer"]["identifier"] = "glossia/Rambley-Tokenizer-v1-16k"
    expected["dataset"]["tokenizer"]["backend"] = "hf"
    expected["dataset"]["tokenizer"]["special_tokens"] = {}
    expected["trainer"]["callbacks"]["downstream_evaluator"]["tokenizer"] = expected["dataset"][
        "tokenizer"
    ]
    config = build_config(get_parser().parse_args(RAMBLEY_ARGS))
    actual = config.as_dict(json_safe=True)
    actual.pop("recipe")
    assert actual == expected
    assert "lm_evaluator" not in config.trainer.callbacks
    assert config.trainer.callbacks["downstream_evaluator"].eval_interval == 2500
    assert (
        build_config(get_parser().parse_args(list(reversed(RAMBLEY_ARGS)))).as_dict()
        == config.as_dict()
    )


@pytest.mark.parametrize(
    "override",
    [
        "--recipe.precision=unknown",
        "--recipe.eval.ppl=unknown",
        "--train_module.compile_model=unknown",
        "--train_module.optim.lr=unknown",
        "--recipe.data.typo=oops",
        "--train_module.compile_mode=unknown",
        "--train_module.ac_config.activation_memory_budget=1.5",
        "--model.typo=1",
        "--trainer.callbacks.lm_evaluator.eval_interval=100",
        "--dataset.sequence_length=0",
        "--train_module.optim.warmup_steps=-1",
    ],
)
def test_invalid_configuration_fails_without_side_effects(monkeypatch, override):
    from lobotomy.pretrain import config

    monkeypatch.setattr(config, "predownload_data", lambda *a, **kw: pytest.fail("download"))
    with pytest.raises((ValueError, OLMoConfigurationError)):
        build_config(options("--recipe.download.train=true", override))


@pytest.mark.parametrize("arg", ["--lr=0.02", "--predownload-data", "--model-shape=10m", "--dry"])
def test_removed_flags_rejected(arg):
    with pytest.raises(SystemExit):
        get_parser().parse_args([arg])


def test_duplicate_and_parent_overrides_rejected():
    with pytest.raises(SystemExit):
        get_parser().parse_args(["--model.n_layers=2", "--model.n_layers=3"])
    with pytest.raises(SystemExit):
        build_config(options("--model.engram=null", "--model.engram.type=hashed"))


def test_sequence_length_updates_dependents():
    config = build_config(
        options(
            "--recipe.eval.ppl=true",
            "--recipe.download.eval=true",
            "--dataset.sequence_length=512",
        )
    )
    assert config.train_module.max_sequence_length == 512
    assert config.dataset.max_target_sequence_length == 512
    assert config.model.block.sequence_mixer.rope.hope.training_sequence_length == 512
    assert config.trainer.callbacks["lm_evaluator"].eval_dataset.sequence_length == 512
    with pytest.raises(ValueError, match="max_sequence_length"):
        build_config(
            options("--dataset.sequence_length=512", "--train_module.max_sequence_length=2048")
        )


@pytest.mark.parametrize("warmup_fraction", [0.0, 0.9])
@pytest.mark.parametrize("units", ["steps", "tokens"])
def test_wsd_no_decay_reaches_final_training_update(warmup_fraction, units):
    """The Fizz CLI's no-decay WSD schedule completes updates for Muon and auxiliary LRs."""
    config = build_config(
        options(
            "--train_module.optim.type=muon",
            "--train_module.optim.lr=0.02",
            "--train_module.optim.aux_lr=0.002",
            "--train_module.scheduler.type=wsd",
            "--train_module.scheduler.warmup=null",
            f"--train_module.scheduler.warmup_fraction={warmup_fraction}",
            "--train_module.scheduler.decay_fraction=0.0",
            f"--train_module.scheduler.units={units}",
        )
    )
    scheduler = config.train_module.scheduler
    trainer = SimpleNamespace(
        max_steps=10, max_tokens=10, global_step=10, global_train_tokens_seen=10
    )
    for initial_lr in [config.train_module.optim.lr, config.train_module.optim.aux_lr]:
        group = {"lr": torch.tensor(initial_lr), "initial_lr": torch.tensor(initial_lr)}
        lr_tensor = group["lr"]
        scheduler.set_lr(group, trainer)
        torch.testing.assert_close(group["lr"], torch.tensor(initial_lr))
        assert group["lr"] is lr_tensor


@pytest.mark.parametrize("mode", ["chunk", "truncate", "pack"])
def test_training_data_modes_configuration(mode):
    """Data modes preserve derived lengths, downloads, and serialized dataset types."""
    from lobotomy.data import (
        LongDocStrategy,
        NumpyFSLDatasetConfig,
        NumpyPackedFSLDatasetConfig,
        NumpyPaddedFSLDatasetConfig,
    )

    config = build_config(
        options(
            f"--recipe.data.mode={mode}",
            "--recipe.eval.ppl=true",
            "--recipe.download.train=true",
            "--recipe.download.eval=true",
            "--dataset.sequence_length=512",
        )
    )
    expected_type = {
        "chunk": NumpyFSLDatasetConfig,
        "truncate": NumpyPaddedFSLDatasetConfig,
        "pack": NumpyPackedFSLDatasetConfig,
    }[mode]
    assert type(config.dataset) is expected_type
    assert config.dataset.mix_base_dir == "/tmp/fizz-work/data"
    assert config.dataset.mix_override_roots
    assert config.train_module.max_sequence_length == 512
    assert config.model.block.sequence_mixer.rope.hope.training_sequence_length == 512
    assert config.trainer.callbacks["lm_evaluator"].eval_dataset.sequence_length == 512
    assert isinstance(
        config.trainer.callbacks["lm_evaluator"].eval_dataset, NumpyPaddedFSLDatasetConfig
    )
    if mode == "chunk":
        assert config.dataset.max_target_sequence_length == 512
        assert type(build_config(options()).dataset) is NumpyFSLDatasetConfig
    elif mode == "pack":
        assert config.dataset.long_doc_strategy == LongDocStrategy.truncate
        assert config.dataset.generate_doc_lengths
    restored = type(config).from_dict(config.as_config_dict())
    assert type(restored.dataset) is expected_type
    assert restored.dataset == config.dataset
    assert restored.recipe.data.mode == mode


@pytest.mark.parametrize(
    ("mode", "strategy"),
    [("chunk", None), ("truncate", None), ("pack", "truncate"), ("pack", "fragment")],
)
def test_training_data_modes_load_documents(tmp_path, monkeypatch, mode, strategy):
    """Exercise real Fizz datasets and batching with a long document and packable short ones."""
    import numpy as np

    from lobotomy.data.utils import get_labels

    monkeypatch.setenv("WORLD_SIZE", "1")
    tokens = [*list(range(1, 19)), 0, 21, 22, 0, 23, 24, 25, 0]
    path = tmp_path / "tokens.npy"
    np.asarray(tokens, dtype=np.uint16).tofile(path)
    config = build_config(
        options(
            f"--recipe.data.mode={mode}",
            f"--trainer.work_dir={tmp_path / 'work'}",
            "--dataset.mix=null",
            f"--dataset.paths=[{path}]",
            "--dataset.dtype=uint16",
            "--dataset.tokenizer.vocab_size=32",
            "--dataset.tokenizer.eos_token_id=0",
            "--dataset.tokenizer.pad_token_id=31",
            "--dataset.sequence_length=8",
            "--train_module.rank_microbatch_size=8",
            "--data_loader.global_batch_size=8",
            "--data_loader.num_workers=0",
            "--data_loader.prefetch_factor=null",
            "--data_loader.target_device_type=cpu",
            *([f"--dataset.long_doc_strategy={strategy}"] if strategy else []),
        )
    )
    dataset = config.dataset.build()
    loader = config.data_loader.build(dataset)
    if mode == "chunk":
        assert len(dataset) == 3
        assert dataset[1]["input_ids"].tolist() == list(range(9, 17))
    elif mode == "truncate":
        assert len(dataset) == 3
        assert dataset[0]["input_ids"].tolist() == list(range(1, 9))
        assert dataset[1]["input_ids"].tolist() == [21, 22, 0, 31, 31, 31, 31, 31]
    elif strategy == "truncate":
        assert len(dataset) == 2
        assert any(
            sorted(item["input_ids"][item["input_ids"] != 31].tolist()) == sorted(tokens[19:])
            for item in dataset
        )

    retained = []
    for item in dataset:
        ids = item["input_ids"]
        retained.extend(ids[ids != 31].tolist())
    expected = (
        tokens[:24]
        if mode == "chunk"
        else (tokens if strategy == "fragment" else list(range(1, 9)) + tokens[19:])
    )
    assert sorted(retained) == sorted(expected)
    loader.reshuffle(epoch=1)
    batches = list(loader)
    assert len(batches) == len(dataset)
    for batch in batches:
        assert batch["input_ids"].shape == (1, 8)
        if "label_mask" in batch:
            labels = get_labels(batch)
            assert torch.all(labels[:, :-1][~batch["label_mask"][:, 1:]] == -100)
        if mode == "pack":
            ends = batch["doc_lens"].cumsum(-1)[0]
            assert ends[-1] == 8
            assert torch.all(get_labels(batch)[0, ends.long() - 1] == -100)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (["--recipe.data.mode=unknown"], "mode"),
        (["--dataset.long_doc_strategy=truncate"], "Unknown configuration field"),
        (
            ["--recipe.data.mode=truncate", "--dataset.source_group_size=2"],
            "Unknown configuration field",
        ),
        (["--recipe.data.mode=pack", "--dataset.long_doc_strategy=unknown"], "long_doc_strategy"),
        (["--recipe.data.mode=pack", "--dataset.source_group_size=0"], "source_group_size"),
    ],
)
def test_training_data_modes_reject_invalid_options(overrides, match):
    """Reject unsupported modes and mode-specific fields during config resolution."""
    with pytest.raises((ValueError, OLMoConfigurationError), match=match):
        build_config(options(*overrides))


def test_downloads_reject_custom_paths_and_tokenizers():
    for override in [
        "--dataset.paths=[/tmp/custom.npy]",
        "--dataset.mix_base_dir=/other",
        "--dataset.tokenizer.identifier=other",
    ]:
        with pytest.raises(ValueError, match="Automatic downloads"):
            build_config(options("--recipe.download.train=true", override))


def test_schedule_free_warmup_and_scheduler_selection():
    config = build_config(options("--train_module.optim.warmup_steps=42"))
    assert config.train_module.optim.c_warmup_steps == 84
    assert config.train_module.scheduler is None
    with pytest.raises(ValueError, match="own schedule"):
        build_config(options("--train_module.scheduler.type=linear_with_warmup"))
    config = build_config(
        options("--train_module.optim.type=muon", "--train_module.scheduler.type=constant")
    )
    assert config.train_module.scheduler.get_lr(0.02, 50, 100) == 0.02
    assert not hasattr(config.train_module.optim, "sf_beta")


def test_dry_run_runner_and_cleanup(monkeypatch):
    import sys

    from lobotomy.pretrain import pretrain

    monkeypatch.setattr(sys, "argv", ["pretrain", "--trainer.save_folder=/tmp/test", "--dry-run"])
    monkeypatch.setattr(pretrain, "prepare_data", lambda *a: pytest.fail("download"))
    monkeypatch.setattr(
        pretrain, "prepare_training_environment", lambda **kw: pytest.fail("distributed init")
    )
    pretrain.main()
    monkeypatch.setattr(sys, "argv", ["pretrain", "--trainer.save_folder=/tmp/test"])
    monkeypatch.setattr(pretrain, "prepare_data", lambda *a: None)
    monkeypatch.setattr(pretrain, "prepare_training_environment", lambda **kw: None)
    calls = []
    monkeypatch.setattr(pretrain, "teardown_training_environment", lambda: calls.append("cleanup"))
    monkeypatch.setattr(
        pretrain, "seed_all", lambda *a: (_ for _ in ()).throw(RuntimeError("failure"))
    )
    with pytest.raises(RuntimeError, match="failure"):
        pretrain.main()
    assert calls == ["cleanup"]


@pytest.mark.parametrize(
    "optimizer",
    [
        "muon",
        "mousse",
        "mechanic_adamw",
        "mechanic_muon",
        "skip_step_adamw",
        "schedule_free_adamw",
        "schedule_free_plus_adamw",
    ],
)
@pytest.mark.parametrize("scheduler", ["cos_with_warmup", "linear_with_warmup"])
def test_optimizer_defaults_and_scheduler_curve(optimizer, scheduler):
    args = [f"--train_module.optim.type={optimizer}"]
    if optimizer.startswith("schedule_free"):
        assert build_config(options(*args)).train_module.scheduler is None
        return
    config = build_config(
        options(
            *args,
            f"--train_module.scheduler.type={scheduler}",
            "--train_module.scheduler.warmup=10",
            "--train_module.scheduler.alpha_f=0.0",
        )
    )
    curve = config.train_module.scheduler
    assert curve.get_lr(0.02, 0, 100) == 0.0
    assert curve.get_lr(0.02, 10, 100) == pytest.approx(0.02)
    assert curve.get_lr(0.02, 55, 100) == pytest.approx(0.01)
    assert curve.get_lr(0.02, 100, 100) == 0.0
    if optimizer == "mousse":
        assert config.train_module.optim.lr == 0.02
        assert config.train_module.optim.weight_decay == 0.01
    if optimizer.startswith("mechanic"):
        assert config.train_module.optim.lr == 1.0


@pytest.mark.parametrize("block_size", [1, 4])
@pytest.mark.parametrize("block_name", ["default", "reordered_norm"])
def test_attention_residual_cli(block_size, block_name):
    cfg = build_config(
        options(
            f"--model.attention_residual.block_size={block_size}",
            "--model.attention_residual.eps=1e-5",
            f"--model.block.name={block_name}",
            "--model.block.sequence_mixer.backend=torch",
        )
    )
    assert cfg.model.attention_residual.block_size == block_size
    assert cfg.model.attention_residual.eps == 1e-5
    restored = TransformerConfig.from_dict(cfg.model.as_config_dict())
    model = restored.build(init_device="meta")
    assert all(b.reordered_norm == (block_name == "reordered_norm") for b in model.blocks.values())
    assert model.num_params == cfg.model.num_params


def test_attention_residual_cli_disabled():
    cfg = build_config(options("--model.attention_residual=null"))
    assert cfg.model.attention_residual is None


@pytest.mark.parametrize(
    "override",
    [
        "--model.attention_residual.block_size=0",
        "--model.attention_residual.eps=-1",
        "--model.attention_residual.typo=4",
    ],
)
def test_attention_residual_cli_invalid(override):
    with pytest.raises((ValueError, OLMoConfigurationError)):
        build_config(options(override))


@pytest.mark.parametrize("optimizer", ["muon", "mousse"])
@pytest.mark.parametrize("block_name", ["default", "reordered_norm"])
@pytest.mark.parametrize("block_size", [1, 4])
def test_attention_residual_matrix_optimizer_update(optimizer, block_name, block_size):
    cfg = build_config(
        options(
            f"--train_module.optim.type={optimizer}",
            "--train_module.compile_model=false",
            "--recipe.precision=fp32",
            "--recipe.parallelism=single",
            f"--model.block.name={block_name}",
            f"--model.attention_residual.block_size={block_size}",
            "--model.block.sequence_mixer.backend=torch",
            "--model.d_model=16",
            "--model.n_layers=2",
            "--model.block.sequence_mixer.n_heads=2",
            "--model.block.sequence_mixer.n_kv_heads=1",
            "--model.block.sequence_mixer.head_dim=8",
            "--model.block.feed_forward.hidden_size=32",
            "--train_module.rank_microbatch_size=16",
            "--dataset.sequence_length=8",
        )
    )
    model = cfg.model.build(init_device="meta")
    categories = cfg.train_module.optim.categorize_parameters(model)
    attnres_names = [
        name for name, _ in model.named_parameters() if name.endswith((".query", ".key_scale"))
    ]
    assert "final_attention_residual.query" in attnres_names
    assert "final_attention_residual.key_scale" in attnres_names
    assert set(attnres_names) <= set(categories["vector"])
    categorized = [name for names in categories.values() for name in names]
    assert len(categorized) == len(set(categorized)) == len(list(model.parameters()))
    module = cfg.train_module.build(model, device=torch.device("cpu"))
    params = dict(module.model.named_parameters())
    for group in module.optim.param_groups:
        if any(any(p is params[name] for name in attnres_names) for p in group["params"]):
            assert group["algorithm"] == "adamw"
    before = module.model.final_attention_residual.query.detach().clone()
    logits = module.model_forward(torch.randint(0, 64, (2, 8)))
    logits.float().square().mean().backward()
    module.optim.step()
    assert not torch.equal(before, module.model.final_attention_residual.query)
    assert all(torch.isfinite(params[name]).all() for name in attnres_names)


@pytest.mark.parametrize("precision", ["fp32", "bf16-mixed", "bf16-native"])
def test_gated_residual_cli_training(precision, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    config = build_config(
        options(
            f"--recipe.precision={precision}",
            "--recipe.parallelism=single",
            "--model.hyper_connection.preset=gated_residual",
            "--model.hyper_connection.streams=3",
            "--model.hyper_connection.read.rank=5",
            "--model.block.sequence_mixer.backend=torch",
            "--model.block.sequence_mixer.head_dim=8",
            "--model.block.sequence_mixer.n_heads=2",
            "--model.block.sequence_mixer.n_kv_heads=1",
            "--model.d_model=16",
            "--model.n_layers=2",
            "--model.block.feed_forward.hidden_size=32",
            "--model.vocab_size=32",
            "--dataset.tokenizer.vocab_size=32",
            "--dataset.sequence_length=8",
            "--train_module.rank_microbatch_size=8",
            "--train_module.compile_model=false",
        )
    )
    restored = TransformerConfig.from_dict(config.model.as_config_dict())
    module = config.train_module.build(
        restored.build(init_device="meta"), device=torch.device("cpu")
    )
    module._trainer = Mock(max_steps=1000, global_step=100)
    before = module.model.final_stream_read.read_gate.down.weight.detach().clone()
    module.zero_grads()
    module.train_batch({"input_ids": torch.randint(0, 32, (2, 8))})
    module.optim_step()
    assert not torch.equal(before, module.model.final_stream_read.read_gate.down.weight)
    with pytest.raises(OLMoConfigurationError, match="mutually exclusive"):
        build_config(
            options(
                "--model.hyper_connection.preset=gated_residual",
                "--model.attention_residual.block_size=1",
            )
        )


def test_muon_gated_residual_groups():
    from lobotomy.modeling.nn.transformer import HyperConnectionConfig
    from lobotomy.train.optim import MuonConfig

    config = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=32,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        attn_backend=AttentionBackendName.torch,
        block_name=TransformerBlockType.default,
        hyper_connection=HyperConnectionConfig.preset("gated_residual"),
    )
    model = config.build()
    groups = MuonConfig().categorize_parameters(model)
    for name, parameter in model.named_parameters():
        if (
            ".attention_residual_stream." in name
            or ".feed_forward_residual_stream." in name
            or name.startswith("final_stream_read.")
        ):
            assert name in groups["matrix" if parameter.ndim == 2 else "vector"]
    assert sum(len(group) for group in groups.values()) == len(list(model.parameters()))


def test_virtual_and_hyperconnection_kernel_backend_options():
    config = build_config(
        options(
            "--recipe.model_shape=50m-v3",
            "--model.block.sequence_mixer.name=virtual",
            "--model.block.sequence_mixer.virtual_kernel_backend=torch",
            "--model.hyper_connection.preset=identity_hc",
            "--model.hyper_connection.kernel_backend=torch",
        )
    )
    assert config.model.block.sequence_mixer.virtual_kernel_backend == "torch"
    assert config.model.hyper_connection.kernel_backend == "torch"
    model = config.model.build(init_device="meta")
    block = next(iter(model.blocks.values()))
    assert block.attention.virtual_kernel_backend == "torch"
    assert block.attention_residual_stream.config.kernel_backend == "torch"
    restored = TransformerConfig.from_dict(config.model.as_config_dict())
    assert restored.block.sequence_mixer.virtual_kernel_backend == "torch"
    assert restored.hyper_connection.kernel_backend == "torch"


@pytest.mark.parametrize(
    ("dropout", "expected_dropout", "expected_name"),
    [
        pytest.param("none", None, None, id="none"),
        pytest.param("pre_norm", 0.2, None, id="pre-norm"),
        pytest.param("pre_linear", None, "standard", id="pre-linear"),
        pytest.param("vpad", None, "vpad", id="vpad"),
    ],
)
def test_regularization_recipe_selects_the_dropout(dropout, expected_dropout, expected_name):
    config = build_config(
        options(
            f"--recipe.regularization.dropout={dropout}",
            "--recipe.regularization.p=0.2",
        )
    )
    block = config.model.block
    assert block.dropout == expected_dropout
    if expected_name is None:
        assert block.branch_input_dropout is None
    else:
        assert block.branch_input_dropout is not None
        assert block.branch_input_dropout.name == expected_name
        assert block.branch_input_dropout.p == 0.2


def test_regularization_recipe_reaches_the_built_block():
    config = build_config(
        options(
            "--recipe.regularization.dropout=vpad",
            "--recipe.regularization.p=0.2",
        )
    )
    model = config.model.build(init_device="meta")
    block = next(iter(model.blocks.values()))
    assert type(block.attention_input_dropout) is VariancePreservingDropout
