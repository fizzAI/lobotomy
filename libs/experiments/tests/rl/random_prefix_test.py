import copy
import random

import numpy as np
import pytest
import torch

from lobotomy.config.exceptions import OLMoConfigurationError
from lobotomy.data import DataMix, NumpyFSLDatasetConfig, TokenizerConfig
from lobotomy.data.composable import (
    ComposableDataLoaderConfig,
    ConcatAndChunkInstanceSource,
    InMemoryTokenSource,
)
from lobotomy.data.types import NumpyDatasetDType
from lobotomy.experiments.rl import RandomPrefixDataLoader, RandomPrefixDataLoaderConfig


def write_tokens(path, tokens):
    np.asarray(tokens, dtype=np.uint16).tofile(path)


def make_config(tmp_path, **kwargs):
    path = tmp_path / "tokens.npy"
    if not path.exists():
        write_tokens(path, list(range(2, 10)) * 8)
    dataset = NumpyFSLDatasetConfig(
        paths=[str(path)],
        sequence_length=8,
        tokenizer=TokenizerConfig(vocab_size=16, eos_token_id=1, pad_token_id=0),
        metadata=[{"source": "test"}],
        dtype=NumpyDatasetDType.uint16,
    )
    return RandomPrefixDataLoaderConfig(
        dataset=dataset,
        global_batch_size=2,
        min_prompt_length=2,
        max_prompt_length=6,
        seed=42,
        **kwargs,
    )


@pytest.mark.parametrize("num_workers", [0, 2])
def test_prefixes_are_bounded_and_preserve_source_metadata(tmp_path, num_workers):
    loader = make_config(tmp_path, num_workers=num_workers).build(work_dir=tmp_path / "loader")
    assert loader.global_batch_size == 2
    assert loader.source.global_batch_size == 16
    assert loader.total_batches == 4
    loader.reshuffle(1)
    batches = list(loader)
    lengths = []
    for batch in batches:
        for prompt in batch["prompts"]:
            ids = prompt["input_ids"]
            lengths.append(len(ids))
            assert 2 <= len(ids) <= 6
            assert ids == list(range(2, 10))[: len(ids)]
            assert prompt["metadata"] == {"source": "test"}
    assert len(set(lengths)) > 1
    assert loader.batches_processed == loader.source.batches_processed == 4
    assert list(loader) == []


@pytest.mark.parametrize("num_workers", [0, 2])
def test_resume_reproduces_cutoffs_despite_prefetch(tmp_path, num_workers):
    config = make_config(tmp_path, num_workers=num_workers)
    loader = config.build(work_dir=tmp_path / "loader")
    loader.reshuffle(3)
    iterator = iter(loader)
    next(iterator)
    saved = copy.deepcopy(loader.state_dict())
    expected = list(iterator)
    restored = config.build(work_dir=tmp_path / "restored")
    restored.load_state_dict(saved)
    restored.reshuffle(3)
    assert list(restored) == expected
    assert restored.batches_processed == loader.batches_processed
    loader.reset()
    loader.reshuffle(4)
    next_epoch = list(loader)
    same = config.build(work_dir=tmp_path / "same")
    same.reshuffle(4)
    assert list(same) == next_epoch
    assert next_epoch != expected
    with pytest.raises(OLMoConfigurationError, match="configuration changed"):
        config.replace(max_prompt_length=5).build(work_dir=tmp_path / "changed").load_state_dict(
            saved
        )


def test_packed_rows_sample_single_documents_and_resume(tmp_path):
    packed = [2, 3, 4, 1, 10, 11, 12, 1]
    write_tokens(tmp_path / "tokens.npy", packed * 8)
    config = make_config(tmp_path)
    loader = config.build(work_dir=tmp_path / "loader")
    loader.reshuffle(1)
    iterator = iter(loader)
    first = next(iterator)
    saved = copy.deepcopy(loader.state_dict())
    remaining = list(iterator)
    prompts = [p for batch in [first, *remaining] for p in batch["prompts"]]
    assert {p["input_ids"][0] for p in prompts} == {2, 10}
    for prompt in prompts:
        ids = prompt["input_ids"]
        assert 1 not in ids
        assert 2 <= len(ids) <= 3
        assert ids == ([2, 3, 4] if ids[0] == 2 else [10, 11, 12])[: len(ids)]
        assert prompt["metadata"] == {"source": "test"}
    restored = config.build(work_dir=tmp_path / "restored")
    restored.load_state_dict(saved)
    restored.reshuffle(1)
    assert list(restored) == remaining
    with pytest.raises(OLMoConfigurationError, match="configuration changed"):
        config.replace(respect_eos=False).build(work_dir=tmp_path / "legacy").load_state_dict(saved)
    # Consecutive/leading EOS tokens are empty documents, not prompt content.
    batch = {"input_ids": torch.tensor([[1, 1, 2, 3, 4, 1, 1, 1]])}
    assert loader._prompts(batch, random.Random(0))["prompts"][0]["input_ids"] in (
        [2, 3],
        [2, 3, 4],
    )


def test_short_documents_are_skipped_without_crossing_eos(tmp_path):
    write_tokens(tmp_path / "tokens.npy", [1, 2, 1, 3, 1, 4, 1, 1] * 8)
    config = make_config(tmp_path)
    loader = config.build(work_dir=tmp_path / "loader")
    loader.reshuffle(1)
    with pytest.raises(ValueError, match="no EOS-delimited fragments"):
        list(loader)
    assert loader._prompts(
        {"input_ids": torch.tensor([[1, 2, 1, 3, 1, 4, 1, 1], [5, 6, 7, 1, 8, 9, 10, 1]])},
        random.Random(0),
    )["prompts"] in (
        [{"input_ids": [5, 6], "metadata": {}}],
        [{"input_ids": [5, 6, 7], "metadata": {}}],
        [{"input_ids": [8, 9], "metadata": {}}],
        [{"input_ids": [8, 9, 10], "metadata": {}}],
    )
    legacy = config.replace(respect_eos=False).build(work_dir=tmp_path / "legacy")
    legacy.reshuffle(1)
    saved = legacy.state_dict()
    saved["prefix_config"] = saved["prefix_config"][:5]
    legacy.load_state_dict(saved)
    assert all(1 in p["input_ids"] for batch in legacy for p in batch["prompts"])
    with pytest.raises(OLMoConfigurationError, match="configuration changed"):
        loader.load_state_dict(saved)


def test_mock_and_cutoffs_do_not_change_global_rng(tmp_path):
    loader = make_config(tmp_path).build(work_dir=tmp_path / "loader")
    loader.reshuffle(1)
    before = copy.deepcopy(loader.state_dict())
    python_rng = random.getstate()
    torch_rng = torch.get_rng_state().clone()
    loader.get_mock_batch()
    assert loader.state_dict() == before
    next(iter(loader))
    assert random.getstate() == python_rng
    assert torch.equal(torch_rng, torch.get_rng_state())
    saved = loader.state_dict()
    loader.reset()
    loader.reshuffle(1)
    first = next(iter(loader))
    replay = make_config(tmp_path).build(work_dir=tmp_path / "replay")
    replay.reshuffle(1)
    assert next(iter(replay)) == first
    assert saved["prefix_rng"] == loader.state_dict()["prefix_rng"]


def test_existing_datamix_factory_uses_native_resolution(tmp_path, monkeypatch):
    first, second = tmp_path / "first.npy", tmp_path / "second.npy"
    write_tokens(first, list(range(2, 10)) * 2)
    write_tokens(second, list(range(10, 18)) * 2)
    calls = []

    def resolve(mix, base_dir, tokenizer, *, override_roots=False):
        calls.append((mix, base_dir, tokenizer, override_roots))
        return [str(first), str(second)], ["first", "second"]

    monkeypatch.setattr(DataMix, "build", resolve)
    config = RandomPrefixDataLoaderConfig.from_data_mix(
        DataMix.rambley_16k_pretrain_v1,
        tokenizer=TokenizerConfig(
            vocab_size=32, eos_token_id=1, pad_token_id=0, identifier="test-tokenizer"
        ),
        mix_base_dir=str(tmp_path),
        sequence_length=8,
        global_batch_size=2,
        min_prompt_length=2,
        max_prompt_length=6,
        mix_override_roots=True,
        dtype=NumpyDatasetDType.uint16,
    )
    loader = config.build(work_dir=tmp_path / "loader")
    assert calls == [(DataMix.rambley_16k_pretrain_v1, str(tmp_path), "test-tokenizer", True)]
    loader.reshuffle(1)
    prompts = [p for batch in loader for p in batch["prompts"]]
    assert {p["metadata"]["label"] for p in prompts} == {"first", "second"}
    assert all(
        p["input_ids"]
        == list(range(2 if p["metadata"]["label"] == "first" else 10, 18))[: len(p["input_ids"])]
        for p in prompts
    )


def test_wrap_composable_source_and_trim_padding(tmp_path):
    tokens = InMemoryTokenSource(list(range(2, 10)) * 4, work_dir=tmp_path)
    source = ConcatAndChunkInstanceSource(
        tokens, sequence_length=8, work_dir=tmp_path, label="composable"
    )
    loader = ComposableDataLoaderConfig(
        tokenizer=TokenizerConfig(vocab_size=16, eos_token_id=1, pad_token_id=0),
        global_batch_size=16,
        num_workers=0,
        num_threads=0,
        target_device_type="cpu",
        display_source_visualization=False,
    ).build(source, work_dir=tmp_path)
    adapter = RandomPrefixDataLoader(
        loader, sequence_length=8, min_prompt_length=2, max_prompt_length=6
    )
    adapter.reshuffle(1)
    batch = next(iter(adapter))
    assert all(p["metadata"] == {"source": "composable"} for p in batch["prompts"])
    padded = {
        "input_ids": torch.tensor([[0, 0, 3, 4, 5, 6, 0, 0]]),
        "attention_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0]]),
    }
    prompts = adapter._prompts(padded, random.Random(0))["prompts"]
    assert prompts[0]["input_ids"] in ([3, 4], [3, 4, 5])
    with pytest.raises(ValueError, match="too short"):
        adapter._prompts(
            {"input_ids": padded["input_ids"], "attention_mask": torch.zeros((1, 8))},
            random.Random(0),
        )
    with pytest.raises(ValueError, match="unfiltered"):
        adapter._prompts(
            {"input_ids": padded["input_ids"], "instance_mask": torch.tensor([False])},
            random.Random(0),
        )


def test_prefix_validation_and_opd_trainer_integration(tmp_path):
    from .opd_test import make_module

    config = make_config(tmp_path)
    for updates in ({"min_prompt_length": 0}, {"max_prompt_length": 8}, {"global_batch_size": 0}):
        with pytest.raises(OLMoConfigurationError):
            config.replace(**updates)
    loader = config.replace(max_prompt_length=4).build(work_dir=tmp_path / "loader")
    from lobotomy.cli import Duration
    from lobotomy.experiments.rl import RLTrainerConfig

    module = make_module()
    trainer = RLTrainerConfig(
        save_folder=str(tmp_path / "run"),
        device="cpu",
        no_checkpoints=True,
        no_evals=True,
        rollout_prompt_batch_size=2,
        max_duration=Duration.steps(2),
        updates_per_rollout=1,
    ).build(module, loader)
    trainer.fit()
    assert trainer.prompts_seen == 4
    assert trainer.global_step == 2
    assert trainer.optimized_tokens == trainer.generated_tokens


def test_config_roundtrip_and_fixed_cutoff(tmp_path):
    from lobotomy.data.data_loader import DataLoaderConfig

    config = make_config(tmp_path).replace(min_prompt_length=3, max_prompt_length=3)
    restored: DataLoaderConfig[RandomPrefixDataLoader] = DataLoaderConfig.from_dict(
        config.as_dict(include_registered_name=True)
    )
    assert isinstance(restored, RandomPrefixDataLoaderConfig)
    assert restored == config
    assert restored.merge(["min_prompt_length=2"]).min_prompt_length == 2
    loader = restored.build(work_dir=tmp_path / "loader")
    loader.reshuffle(1)
    assert all(len(p["input_ids"]) == 3 for batch in loader for p in batch["prompts"])
    with pytest.raises(OLMoConfigurationError, match="change batch size"):
        loader.global_batch_size = 4


def test_prefix_source_reads_use_cpu_despite_default_device(tmp_path):
    loader = make_config(tmp_path).build(work_dir=tmp_path / "loader")
    loader.reshuffle(1)
    with torch.device("meta"):
        batch = next(iter(loader))
    assert all(isinstance(token, int) for p in batch["prompts"] for token in p["input_ids"])


def test_prefix_opd_resume_matches_uninterrupted_future_rollouts(tmp_path):
    from lobotomy.cli import Duration
    from lobotomy.cli.callbacks import Callback
    from lobotomy.experiments.rl import RLTrainerConfig

    from .opd_test import make_module

    class SaveFirstStep(Callback):
        path = None

        def post_step(self):
            if self.step == 1:
                self.path = self.trainer.save_checkpoint()

    config = make_config(tmp_path).replace(max_prompt_length=4)
    loader = config.build(work_dir=tmp_path / "loader")
    callback = SaveFirstStep()
    trainer_config = RLTrainerConfig(
        save_folder=str(tmp_path / "run"),
        device="cpu",
        no_checkpoints=True,
        no_evals=True,
        rollout_prompt_batch_size=2,
        updates_per_rollout=1,
        max_duration=Duration.steps(3),
        callbacks={"snapshot": callback},
    )
    module = make_module()
    trainer = trainer_config.build(module, loader)
    trainer._fit_epoch()
    expected = copy.deepcopy(module.model.state_dict())
    assert callback.path is not None
    resumed_module = make_module()
    resumed = trainer_config.replace(save_folder=str(tmp_path / "resume"), callbacks={}).build(
        resumed_module, config.build(work_dir=tmp_path / "resumed-loader")
    )
    resumed.load_checkpoint(callback.path, load_trainer_state=True, load_optim_state=True)
    resumed._fit_epoch()
    for name, value in resumed_module.model.state_dict().items():
        torch.testing.assert_close(value, expected[name], atol=0, rtol=0)
    assert resumed.data_loader.state_dict() == loader.state_dict()
    trainer._shutdown()
    resumed._shutdown()
