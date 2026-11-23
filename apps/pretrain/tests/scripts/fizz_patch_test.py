"""Behavioral checks for patch loss, raw-token schedules, and data continuity."""

import copy
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lobotomy.cli.callbacks.patch_training import PatchTrainingCallback
from lobotomy.data import (
    DataCollator,
    NumpyFSLDataLoader,
    NumpyFSLDataset,
    NumpyPackedFSLDataset,
)
from lobotomy.data.patch_data_loader import PatchDataLoader
from lobotomy.data.utils import get_labels, get_patch_labels
from lobotomy.modeling.nn.lm_head import LMHeadConfig, LMLossImplementation
from lobotomy.pretrain.cli import get_parser
from lobotomy.pretrain.config import build_config, resolve_patch_schedule
from lobotomy.train.train_module.transformer.patch import PatchTrainingConfig


@pytest.mark.parametrize("implementation", list(LMLossImplementation))
@pytest.mark.parametrize("reduction", ["sum", "mean", "none"])
def test_patch_loss_gradients(implementation, reduction):
    torch.manual_seed(4)
    head = LMHeadConfig(loss_implementation=implementation).build(d_model=8, vocab_size=17)
    reference = copy.deepcopy(head)
    inputs = torch.randn(2, 137, 8, requires_grad=True)
    ref_inputs = inputs.detach().clone().requires_grad_()
    labels = torch.randint(0, 17, (2, 137, 4))
    labels[0, :10] = -100
    labels[1, :, 2] = -100
    actual = head(inputs, labels=labels, loss_reduction=reduction, z_loss_multiplier=0.03)
    logits = reference.w_out(ref_inputs).float()
    expanded = logits.unsqueeze(2).expand(-1, -1, 4, -1)
    ce = F.cross_entropy(expanded.reshape(-1, 17), labels.reshape(-1), reduction="none").view_as(
        labels
    )
    z = logits.logsumexp(-1).square().unsqueeze(-1) * (labels != -100) * 0.03
    if reduction == "mean":
        expected = (ce + z).sum() / (labels != -100).sum()
    elif reduction == "sum":
        expected = (ce + z).sum()
    else:
        expected = (ce + z).sum(-1)
    torch.testing.assert_close(actual.loss, expected)
    actual.loss.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(inputs.grad, ref_inputs.grad)
    for parameter, ref_parameter in zip(head.parameters(), reference.parameters(), strict=False):
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, ref_parameter.grad)


def test_virtual_attention_patch_training():
    config = tiny_config(
        "--model.block.sequence_mixer.name=virtual",
        "--model.block.sequence_mixer.virtual_expansion=2",
    )
    module = config.train_module.build(
        config.model.build(init_device="meta"), device=torch.device("cpu")
    )
    model = module.model
    ids = torch.randint(0, 32, (2, 32))
    labels = get_patch_labels({"input_ids": ids}, 4)
    loss = model(ids, patch_size=4, labels=labels).loss
    loss.backward()
    for block in model.blocks.values():
        attention = block.attention
        assert attention.premix.grad is not None
        assert attention.premix.grad.abs().sum() > 0
        assert attention.postmix_b.grad.abs().sum() > 0


def test_patch_targets():
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]),
        "label_mask": torch.tensor([[True, True, True, True, True, False, True, True]]),
    }
    assert get_patch_labels(batch, 2).tolist() == [[[3, 4], [5, -100], [7, 8], [-100, -100]]]
    batch["doc_lens"] = torch.tensor([[4, 4]])
    assert get_patch_labels(batch, 2).tolist() == [[[3, 4], [-100, -100], [7, 8], [-100, -100]]]


def test_patch_size_one_matches_next_token():
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    batch = {"input_ids": ids, "label_mask": ids != 3, "doc_lens": torch.tensor([[3, 3]])}
    torch.testing.assert_close(get_patch_labels(batch, 1).squeeze(-1), get_labels(batch))


@pytest.mark.parametrize(
    ("frac", "patch_steps", "token_steps"), [(0.8, 20, 20), (0, 0, 100), (1, 25, 0)]
)
def test_raw_budget(frac, patch_steps, token_steps):
    schedule = PatchTrainingConfig.from_budget(size=4, frac=frac, tokens=1000, batch_size=10)
    assert (schedule.patch_steps, schedule.token_steps) == (patch_steps, token_steps)
    assert schedule.total_tokens == 1000


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("world_size", [1, 2])
def test_loader_transition_resume(tmp_path, workers, world_size):
    path = tmp_path / "tokens.npy"
    np.arange(256, dtype=np.uint16).tofile(path)

    def build(rank):
        dataset = NumpyFSLDataset(
            path, sequence_length=16, pad_token_id=999, eos_token_id=999, vocab_size=1000
        )
        source = NumpyFSLDataLoader(
            dataset,
            global_batch_size=32,
            collator=DataCollator(pad_token_id=999),
            work_dir=tmp_path,
            shuffle=True,
            num_workers=workers,
            dp_rank=rank,
            dp_world_size=world_size,
            seed=12,
        )
        loader = PatchDataLoader(source, patch_size=4, patch_steps=2)
        loader.reshuffle(1, in_memory=True)
        return loader

    all_tokens = []
    for rank in range(world_size):
        loader = build(rank)
        iterator = iter(loader)
        prefix = [next(iterator) for _ in range(5)]
        state = copy.deepcopy(loader.state_dict())
        expected = list(iterator)
        restored = build(rank)
        restored.load_state_dict(state)
        restored.reshuffle(1, in_memory=True)
        actual = list(restored)
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=False):
            torch.testing.assert_close(left["input_ids"], right["input_ids"])
        for batch in prefix + actual:
            all_tokens.extend(batch["input_ids"].flatten().tolist())
        assert loader.get_token_count_for_steps(5) == 88
    assert sorted(all_tokens) == list(range(256))


@pytest.mark.parametrize("patch_size", [3, 4])
def test_packed_patch_alignment(tmp_path, patch_size):
    path = tmp_path / "tokens.npy"
    tokens = [1, 2, 99, 3, 4, 5, 6, 99, 7, 99, 8, 9, 10, 11, 12, 99]
    np.array(tokens, dtype=np.uint16).tofile(path)
    dataset = NumpyPackedFSLDataset(
        path,
        sequence_length=patch_size * 8,
        pad_token_id=0,
        eos_token_id=99,
        vocab_size=100,
        generate_doc_lengths=True,
        document_length_multiple=patch_size,
    )
    dataset.work_dir = tmp_path
    dataset.prepare()
    observed = []
    for index in range(len(dataset)):
        item = dataset[index]
        assert all(length % patch_size == 0 for length in item["doc_lens"])
        observed.extend(item["input_ids"][item["attention_mask"]].tolist())
        batch = DataCollator(pad_token_id=0)([item])
        labels = get_patch_labels(batch, patch_size)
        offset = 0
        for length in item["doc_lens"][:-1]:
            offset += int(length) // patch_size
            assert (labels[0, offset - 1] == -100).all()
    assert sorted(observed) == sorted(tokens)


def tiny_config(*overrides):
    args = [
        "--trainer.save_folder=/tmp/patch-test",
        "--recipe.data.mix=rambley_16k_pretrain_v1",
        "--recipe.eval.ppl=false",
        "--trainer.callbacks.wandb.enabled=false",
        "--recipe.precision=fp32",
        "--recipe.parallelism=single",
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
        "--data_loader.global_batch_size=16",
        "--train_module.compile_model=false",
        "--model.lm_head.loss_implementation=default",
        "--trainer.max_duration.value=100",
        "--trainer.max_duration.unit=steps",
        "--recipe.patch.size=4",
        "--recipe.patch.frac=0.80",
        *overrides,
    ]
    values = dict(arg.split("=", 1) for arg in args)
    return build_config(
        get_parser().parse_args([f"{key}={value}" for key, value in values.items()])
    )


def loop_patch_config(*overrides):
    return tiny_config(
        "--recipe.loop.loop_counts=[1, 3]",
        "--recipe.loop.num_prelude_blocks=1",
        "--recipe.loop.num_loop_blocks=2",
        "--recipe.loop.num_coda_blocks=1",
        "--model.n_layers=4",
        *overrides,
    )


@pytest.mark.parametrize("optimizer", ["skip_step_adamw", "schedule_free_plus_adamw"])
@pytest.mark.parametrize("gated_ffn", [None, "default", "bottleneck_gated"])
def test_fizz_patch_forward_and_transition(optimizer, gated_ffn):
    overrides = []
    if gated_ffn is not None:
        overrides = [
            "--model.hyper_connection.preset=gated_residual",
            "--model.hyper_connection.streams=3",
            f"--model.block.feed_forward.name={gated_ffn}",
        ]
        if gated_ffn == "bottleneck_gated":
            overrides.append("--model.block.feed_forward.bottleneck_rank=4")
    config = tiny_config(f"--train_module.optim.type={optimizer}", *overrides)
    patch = config.train_module.patch
    assert (patch.patch_steps, patch.token_steps) == (20, 20)
    assert config.trainer.max_duration.value == 40
    module = config.train_module.build(
        config.model.build(init_device="meta"), device=torch.device("cpu")
    )
    trainer = Mock(global_step=1, global_train_tokens_seen=64, max_steps=40, max_tokens=1600)
    trainer.train_module = module
    module._trainer = trainer
    ids = torch.randint(0, 32, (2, 32))
    before = module.model.embeddings.weight.detach().clone()
    gr_parameters = {
        name: parameter
        for name, parameter in module.model.named_parameters()
        if ".attention_residual_stream." in name
        or ".feed_forward_residual_stream." in name
        or name.startswith("final_stream_read.")
    }
    gr_before = {name: parameter.detach().clone() for name, parameter in gr_parameters.items()}
    module.train_batch({"input_ids": ids})
    for parameter in gr_parameters.values():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    module.optim_step()
    for name, parameter in gr_parameters.items():
        assert not torch.equal(gr_before[name], parameter)
    module.zero_grads()
    assert not torch.equal(before, module.model.embeddings.weight)
    reference = copy.deepcopy(module.model)
    patch_mask = torch.ones_like(ids, dtype=torch.bool)
    patch_mask[:, 2::4] = False
    grouped = reference.embeddings(ids).reshape(2, 8, 4, -1)
    weights = patch_mask.reshape(2, 8, 4, 1)
    raw = (grouped * weights).sum(2) / weights.sum(2)
    if reference.embed_scale is not None:
        raw = raw * reference.embed_scale
    if reference.embedding_norm is not None:
        raw = reference.embedding_norm(raw)
    torch.testing.assert_close(
        module.model(ids, patch_size=4, patch_mask=patch_mask),
        reference(ids[:, ::4], input_embeddings=raw),
    )
    eval_ids = ids[:, :8].contiguous()
    eval_labels = get_labels({"input_ids": eval_ids})
    eval_output = module.eval_batch({"input_ids": eval_ids}, labels=eval_labels)
    assert eval_output.ce_loss.shape == (2, 8)
    expected_eval = F.cross_entropy(
        eval_output.logits.flatten(0, 1), eval_labels.flatten(), reduction="none"
    ).view(2, 8)
    torch.testing.assert_close(eval_output.ce_loss, expected_eval)
    old_optimizer = module.optim
    callback = PatchTrainingCallback()
    callback.trainer = trainer
    trainer.global_step = 20
    callback.pre_load_batch()
    assert module.optim is not old_optimizer
    assert not module.optim.state
    assert callback.transitioned
    saved = copy.deepcopy(callback.state_dict())
    restored = PatchTrainingCallback()
    restored.trainer = trainer
    restored.load_state_dict(saved)
    optimizer = module.optim
    restored.pre_load_batch()
    assert module.optim is optimizer
    trainer.global_step = 21
    trainer.global_train_tokens_seen = 1296
    gr_before = {name: parameter.detach().clone() for name, parameter in gr_parameters.items()}
    module.train_batch({"input_ids": ids[:, :8].contiguous()})
    for parameter in gr_parameters.values():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    module.optim_step()
    for name, parameter in gr_parameters.items():
        assert not torch.equal(gr_before[name], parameter)
    assert module.eval_batch({"input_ids": eval_ids}, labels=eval_labels).ce_loss.shape == (2, 8)


@pytest.mark.parametrize(
    "override",
    ["--recipe.patch.frac=1.1", "--recipe.patch.size=0"],
)
def test_invalid_patch_config(override):
    with pytest.raises(ValueError, match=r"recipe\.patch requires size"):
        tiny_config(override)


@pytest.mark.parametrize("stop", [1, 2, 3])
@pytest.mark.parametrize("looped", [False, True])
def test_trainer_resume_across_boundary(tmp_path, stop, looped):
    from lobotomy.cli import Duration, TrainerConfig

    path = tmp_path / "tokens.npy"
    (np.arange(512, dtype=np.uint16) % 32).tofile(path)

    def build(hard_stop=None):
        torch.manual_seed(42)
        builder = loop_patch_config if looped else tiny_config
        config = builder(
            "--trainer.max_duration.value=10",
            "--train_module.optim.type=skip_step_adamw",
            *(["--recipe.loop.residual_gate=infiloop"] if looped else []),
        )
        module = config.train_module.build(
            config.model.build(init_device="meta"), device=torch.device("cpu")
        )
        dataset = NumpyFSLDataset(
            path, sequence_length=32, pad_token_id=999, eos_token_id=999, vocab_size=32
        )
        source = NumpyFSLDataLoader(
            dataset,
            global_batch_size=64,
            collator=DataCollator(pad_token_id=999),
            work_dir=tmp_path,
            shuffle=True,
            num_workers=0,
        )
        loader = PatchDataLoader(source, patch_size=4, patch_steps=2)
        return TrainerConfig(
            save_folder=str(tmp_path),
            no_checkpoints=True,
            max_duration=Duration.steps(4),
            hard_stop=hard_stop,
            metrics_collect_interval=1,
            callbacks={"patch_training": PatchTrainingCallback()},
        ).build(module, loader)

    expected = build()
    assert expected.max_tokens == 160
    expected.fit()
    assert (expected.global_step, expected.global_train_tokens_seen) == (4, 160)
    interrupted = build(Duration.steps(stop))
    interrupted.fit()
    state = copy.deepcopy(interrupted.state_dict())
    module_state = copy.deepcopy(interrupted.train_module.state_dict())
    resumed = build()
    resumed.train_module.load_state_dict(module_state)
    resumed.load_state_dict(state)
    resumed.fit()
    assert (resumed.global_step, resumed.global_train_tokens_seen) == (4, 160)
    assert resumed.max_tokens == 160
    assert resumed.callbacks["patch_training"].transitioned
    for actual, reference in zip(
        resumed.train_module.model.parameters(),
        expected.train_module.model.parameters(),
        strict=False,
    ):
        torch.testing.assert_close(actual, reference)


def _run_patch_distributed(parallelism, compiled=False, looped=False):
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    rank = dist.get_rank()
    builder = loop_patch_config if looped else tiny_config
    residual_gate = "dynamic_sigmoid" if parallelism == "fsdp" else "infiloop"
    config = builder(
        f"--recipe.parallelism={parallelism}",
        "--data_loader.global_batch_size=32",
        "--train_module.optim.type=skip_step_adamw",
        *(
            [
                "--recipe.loop.loop_counts=[2]",
                f"--recipe.loop.residual_gate={residual_gate}",
            ]
            if looped
            else []
        ),
    )
    torch.manual_seed(42)
    reference = config.model.build(init_device="cpu")
    reference.init_weights()
    torch.manual_seed(42)
    if compiled:
        from functools import partial
        from unittest.mock import patch

        config.train_module.compile_model = True
        with patch("torch.compile", partial(torch.compile, backend="aot_eager")):
            module = config.train_module.build(
                config.model.build(init_device="meta"), device=torch.device("cpu")
            )
    else:
        module = config.train_module.build(
            config.model.build(init_device="meta"), device=torch.device("cpu")
        )
    trainer = Mock(global_step=1)
    module._trainer = trainer
    torch.manual_seed(7)
    ids = torch.randint(0, 32, (4, 32))
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[0, 8:] = False
    labels = get_patch_labels({"input_ids": ids, "label_mask": mask}, 4)
    reference_output = reference(
        ids,
        patch_size=4,
        labels=labels,
        loss_reduction="sum",
        loss_div_factor=(labels != -100).sum(),
        z_loss_multiplier=module.z_loss_multiplier,
    )
    reference_output.loss.backward()
    module.train_batch(
        {"input_ids": ids[rank * 2 : (rank + 1) * 2], "label_mask": mask[rank * 2 : (rank + 1) * 2]}
    )
    actual_parameters = dict(module.model.named_parameters())
    for name, expected in reference.named_parameters():
        actual = actual_parameters[name].grad
        if isinstance(actual, DTensor):
            actual = actual.full_tensor()
        torch.testing.assert_close(actual, expected.grad, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("parallelism", ["ddp", "fsdp"])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_patch_distributed_gradients(parallelism, compiled):
    from lobotomy.modeling.testing import run_distributed_test

    run_distributed_test(
        _run_patch_distributed, start_method="spawn", func_args=(parallelism, compiled)
    )


def test_compiled_patch_loss():
    torch.manual_seed(42)
    head = LMHeadConfig().build(d_model=8, vocab_size=17)
    reference = copy.deepcopy(head)
    head.compile(backend="aot_eager", fullgraph=False)
    compiled = head
    for size in (4, 1):
        inputs = torch.randn(2, 8, 8, requires_grad=True)
        ref_inputs = inputs.detach().clone().requires_grad_()
        labels = torch.randint(0, 17, (2, 8, size) if size > 1 else (2, 8))
        actual = compiled(inputs, labels=labels, z_loss_multiplier=1e-4)
        expected = reference(ref_inputs, labels=labels, z_loss_multiplier=1e-4)
        actual.loss.backward()
        expected.loss.backward()
        torch.testing.assert_close(actual.loss, expected.loss)
        torch.testing.assert_close(inputs.grad, ref_inputs.grad)
        for parameter, ref_parameter in zip(
            head.parameters(), reference.parameters(), strict=False
        ):
            torch.testing.assert_close(parameter.grad, ref_parameter.grad)
        head.zero_grad()
        reference.zero_grad()


@pytest.mark.parametrize("mode", ["chunk", "truncate", "pack"])
@pytest.mark.parametrize("epochs", [1, 2])
def test_epoch_patch_schedule_from_loaded_dataset(tmp_path, mode, epochs):
    from lobotomy.cli import Duration, TrainerConfig
    from lobotomy.cli.common import DurationUnit
    from lobotomy.data import NumpyPaddedFSLDataset

    path = tmp_path / "tokens.npy"
    tokens = np.array(([3] * 31 + [31]) * 10, dtype=np.uint16)
    tokens.tofile(path)
    config = tiny_config(
        f"--recipe.data.mode={mode}",
        "--trainer.max_duration.unit=epochs",
        f"--trainer.max_duration.value={epochs}",
        "--train_module.optim.type=skip_step_adamw",
    )
    assert config.trainer.max_duration.unit == DurationUnit.epochs
    module = config.train_module.build(
        config.model.build(init_device="meta"), device=torch.device("cpu")
    )
    dataset_class = {
        "chunk": NumpyFSLDataset,
        "truncate": NumpyPaddedFSLDataset,
        "pack": NumpyPackedFSLDataset,
    }[mode]
    kwargs = {"document_length_multiple": 4, "generate_doc_lengths": True} if mode == "pack" else {}
    dataset = dataset_class(
        path, sequence_length=32, pad_token_id=0, eos_token_id=31, vocab_size=32, **kwargs
    )
    dataset.work_dir = tmp_path
    dataset.prepare()
    source = NumpyFSLDataLoader(
        dataset,
        global_batch_size=64,
        collator=DataCollator(pad_token_id=0),
        work_dir=tmp_path,
        shuffle=True,
        num_workers=0,
    )
    resolve_patch_schedule(config, source)
    patch = config.train_module.patch
    assert patch.total_tokens == len(tokens) * epochs
    assert (patch.patch_steps, patch.token_steps) == (4 * epochs, 4 * epochs)
    assert config.trainer.max_duration == Duration.steps(8 * epochs)
    module.patch = patch
    loader = PatchDataLoader(source, patch_size=patch.size, patch_steps=patch.patch_steps)
    if mode == "pack":
        consumed = 0
        for epoch in range(1, epochs + 1):
            loader.reshuffle(epoch)
            for batch in loader:
                consumed += loader.global_num_tokens_in_batch(batch)
            loader.reset()
        assert consumed == 320 * epochs
        assert loader.steps == 8 * epochs
        return
    trainer = TrainerConfig(
        save_folder=str(tmp_path),
        no_checkpoints=True,
        max_duration=config.trainer.max_duration,
        metrics_collect_interval=1,
        callbacks={"patch_training": PatchTrainingCallback()},
    ).build(module, loader)
    trainer.fit()
    assert trainer.global_step == 8 * epochs
    assert trainer.global_train_tokens_seen == 320 * epochs
    assert trainer.callbacks["patch_training"].transitioned


def test_patch_compile_graph_reused_across_chunks():
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    head = LMHeadConfig().build(d_model=8, vocab_size=17)
    reference = copy.deepcopy(head)
    head.compile(backend=backend, fullgraph=False, dynamic=True)
    graph_count = None
    for length in (256, 65_536):
        inputs = torch.randn(1, length, 8, requires_grad=True)
        ref_inputs = inputs.detach().clone().requires_grad_()
        labels = torch.randint(0, 17, (1, length, 4))
        actual = head(inputs, labels=labels, z_loss_multiplier=1e-4)
        expected = reference(ref_inputs, labels=labels, z_loss_multiplier=1e-4)
        actual.loss.backward()
        expected.loss.backward()
        torch.testing.assert_close(actual.loss, expected.loss)
        torch.testing.assert_close(inputs.grad, ref_inputs.grad)
        for parameter, ref_parameter in zip(
            head.parameters(), reference.parameters(), strict=False
        ):
            torch.testing.assert_close(parameter.grad, ref_parameter.grad)
        head.zero_grad()
        reference.zero_grad()
        if graph_count is None:
            graph_count = len(graphs)
            assert graph_count > 0
        else:
            assert len(graphs) == graph_count
    assert any(
        "tag_activation_checkpoint" in str(node.target)
        for graph in graphs
        for node in graph.graph.nodes
    )
    assert max(len(list(graph.graph.nodes)) for graph in graphs) < 100


@pytest.mark.parametrize("gate", ["none", "infiloop", "sigmoid", "dynamic_sigmoid"])
@pytest.mark.parametrize("loops", [1, 3])
def test_looped_patch_loss_and_gradients(gate, loops):
    config = loop_patch_config(f"--recipe.loop.residual_gate={gate}")
    module = config.train_module.build(
        config.model.build(init_device="meta"), device=torch.device("cpu")
    )
    model = module.model
    reference = copy.deepcopy(model)
    ids = torch.randint(0, 32, (2, 32))
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, 2::4] = False
    labels = get_patch_labels({"input_ids": ids, "attention_mask": mask}, 4)
    kwargs = {"labels": labels, "num_loops": loops, "z_loss_multiplier": 1e-4}
    actual = model(ids, patch_size=4, patch_mask=mask, **kwargs)
    embeddings = reference.embeddings(ids).reshape(2, 8, 4, -1)
    weights = mask.reshape(2, 8, 4, 1)
    pooled = (embeddings * weights).sum(2) / weights.sum(2)
    if reference.embed_scale is not None:
        pooled = pooled * reference.embed_scale
    if reference.embedding_norm is not None:
        pooled = reference.embedding_norm(pooled)
    expected = reference(ids[:, ::4], input_embeddings=pooled, **kwargs)
    actual.loss.backward()
    expected.loss.backward()
    torch.testing.assert_close(actual.loss, expected.loss)
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters(), strict=False):
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad, ref_parameter.grad)
    if model.loop_residual_gate is not None:
        assert any(p.grad.abs().sum() > 0 for p in model.loop_residual_gate.parameters())


@pytest.mark.parametrize("parallelism", ["ddp", "fsdp"])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.cpu_intensive
@pytest.mark.memory_intensive
def test_looped_patch_distributed_gradients(parallelism, compiled):
    from lobotomy.modeling.testing import run_distributed_test

    run_distributed_test(
        _run_patch_distributed, start_method="spawn", func_args=(parallelism, compiled, True)
    )


@pytest.mark.parametrize("mode", ["chunk", "truncate", "pack"])
def test_patch_dataset_scaling(mode):
    """One raw batch becomes ``patch.size`` blocks, and packed documents keep their alignment."""
    from lobotomy.data import (
        NumpyDataLoaderConfig,
        NumpyFSLDatasetConfig,
        NumpyPackedFSLDatasetConfig,
        NumpyPaddedFSLDatasetConfig,
        TokenizerConfig,
    )
    from lobotomy.pretrain.config import configure_patch_dataset

    config = tiny_config(f"--recipe.data.mode={mode}")
    dataset_class = {
        "chunk": NumpyFSLDatasetConfig,
        "truncate": NumpyPaddedFSLDatasetConfig,
        "pack": NumpyPackedFSLDatasetConfig,
    }[mode]
    dataset = dataset_class(
        paths=["unused.npy"],
        sequence_length=8,
        tokenizer=TokenizerConfig(vocab_size=32, eos_token_id=31, pad_token_id=0),
    )
    loader = NumpyDataLoaderConfig(global_batch_size=16, num_workers=0, seed=1)
    patch = config.train_module.patch
    assert patch is not None

    configure_patch_dataset(config, dataset, loader)

    assert dataset.sequence_length == 8 * patch.size
    assert loader.global_batch_size == 16 * patch.size
    if mode == "pack":
        assert dataset.document_length_multiple == patch.size
    if mode == "chunk":
        assert dataset.max_target_sequence_length == 8 * patch.size
    if mode != "chunk":
        # Only the chunking config precomputes offsets from this hint.
        assert not hasattr(dataset, "max_target_sequence_length")


def test_patch_dataset_scaling_is_a_noop_without_patch_training():
    from lobotomy.data import NumpyDataLoaderConfig, NumpyFSLDatasetConfig, TokenizerConfig
    from lobotomy.pretrain.config import configure_patch_dataset

    config = tiny_config("--recipe.patch.frac=0.0")
    assert config.train_module.patch is None
    dataset = NumpyFSLDatasetConfig(
        paths=["unused.npy"],
        sequence_length=8,
        tokenizer=TokenizerConfig(vocab_size=32, eos_token_id=31, pad_token_id=0),
    )
    loader = NumpyDataLoaderConfig(global_batch_size=16, num_workers=0, seed=1)
    configure_patch_dataset(config, dataset, loader)
    assert dataset.sequence_length == 8
    assert loader.global_batch_size == 16
    assert dataset.max_target_sequence_length is None
