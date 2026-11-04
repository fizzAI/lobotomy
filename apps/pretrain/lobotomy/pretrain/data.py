"""Data configuration for Fizz pretraining."""

from lobotomy.data import (
    DataMix,
    InstanceFilterConfig,
    NumpyDataLoaderConfig,
    NumpyFSLDatasetConfig,
    NumpyPackedFSLDatasetConfig,
    NumpyPaddedFSLDatasetConfig,
    TokenizerConfig,
    predownload_data,
    predownload_eval_data,
)
from lobotomy.data.train_mixes import DATA_MIXES

from .defaults import (
    DATA_LOADER_PREFETCH_FACTOR,
    DATA_LOADER_WORKERS,
    DEFAULT_GLOBAL_BATCH_TOKENS,
    TRAINING_SEED,
)
from .recipe import Recipe



EVAL_DATA_MIX = DataMix.wildai_ppl_eval
WILDAI_PPL_EVAL_DATA_ROOT = "hf://buckets/allura-forge/tokenized_pretraining_datasets/train"
WILDAI_PPL_EVAL_MAX_DOCS = 10_000


def get_eval_data_mix(data_mix: str) -> DataMix:
    """Select a PPL evaluation mix compatible with the training mix's tokenizer."""
    if DATA_MIXES[data_mix].requires_rambley_tokenizer:
        return DataMix.wildai_ppl_eval
    return EVAL_DATA_MIX


def get_eval_data_root(data_mix: str, data_root: str, eval_data_root: str | None = None) -> str:
    """Resolve the default evaluation root, including WildAI's Rambley source root."""
    if eval_data_root is not None:
        return eval_data_root
    if DATA_MIXES[data_mix].requires_rambley_tokenizer:
        return WILDAI_PPL_EVAL_DATA_ROOT
    return data_root


def build_eval_dataset(
    recipe: Recipe,
    tokenizer: TokenizerConfig,
    data_root: str,
    sequence_length: int,
    work_dir: str,
) -> NumpyPaddedFSLDatasetConfig:
    """Build tokenizer-compatible PPL data, capping the WildAI training sample at 10,000 docs."""
    mix = get_eval_data_mix(recipe.data.mix)
    if tokenizer.backend == "bytes":
        return NumpyPaddedFSLDatasetConfig(
            paths=recipe.data.eval_paths,
            expand_glob=True,
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            work_dir=work_dir,
        )
    return NumpyPaddedFSLDatasetConfig.from_data_mix(
        mix,
        tokenizer=tokenizer,
        mix_base_dir=data_root,
        sequence_length=sequence_length,
        work_dir=work_dir,
        max_instances=WILDAI_PPL_EVAL_MAX_DOCS if mix == DataMix.wildai_ppl_eval else None,
    )



def lm_eval_enabled(recipe: Recipe) -> bool:
    if recipe.tokenizer == "bytes" or recipe.architecture == "hnet":
        if recipe.eval.ppl is True and not recipe.data.eval_paths:
            raise ValueError("Byte PPL evaluation requires recipe.data.eval_paths")
        return bool(recipe.data.eval_paths) and recipe.eval.ppl is not False
    """Resolve automatic PPL selection or validate an explicit request."""
    available = (
        not DATA_MIXES[recipe.data.mix].requires_rambley_tokenizer
        or recipe.data.eval_root is not None
        or recipe.download.eval
    )
    if recipe.eval.ppl is True and not available:
        raise ValueError(
            "recipe.eval.ppl=true requires recipe.data.eval_root or recipe.download.eval"
        )
    return available if recipe.eval.ppl == "auto" else recipe.eval.ppl


def build_dataset(
    recipe: Recipe,
    tokenizer_config: TokenizerConfig,
    data_root: str,
    sequence_length: int,
    work_dir: str,
) -> NumpyFSLDatasetConfig | NumpyPaddedFSLDatasetConfig | NumpyPackedFSLDatasetConfig:
    """Build the selected stream-chunked, truncated, or packed training dataset."""
    dataset_types: dict[
        str,
        type[NumpyFSLDatasetConfig | NumpyPaddedFSLDatasetConfig | NumpyPackedFSLDatasetConfig],
    ] = {
        "chunk": NumpyFSLDatasetConfig,
        "truncate": NumpyPaddedFSLDatasetConfig,
        "pack": NumpyPackedFSLDatasetConfig,
    }
    if recipe.data.mode not in dataset_types:
        raise ValueError(f"Unknown recipe.data.mode: {recipe.data.mode}")
    dataset_type = dataset_types[recipe.data.mode]
    if recipe.data.paths is not None:
        return dataset_type(
            paths=recipe.data.paths,
            expand_glob=True,
            tokenizer=tokenizer_config,
            work_dir=work_dir,
            sequence_length=sequence_length,
            **(
                {"max_target_sequence_length": sequence_length}
                if recipe.data.mode == "chunk"
                else {}
            ),
            **({"generate_doc_lengths": True} if recipe.data.mode == "pack" else {}),
        )
    if tokenizer_config.backend == "bytes":
        raise ValueError("Byte datasets require recipe.data.paths pointing to byte shards")
    return dataset_type.from_data_mix(
        DATA_MIXES[recipe.data.mix],
        tokenizer=tokenizer_config,
        mix_base_dir=data_root,
        mix_override_roots=recipe.download.train,
        work_dir=work_dir,
        sequence_length=sequence_length,
        **({"max_target_sequence_length": sequence_length} if recipe.data.mode == "chunk" else {}),
        **({"generate_doc_lengths": True} if recipe.data.mode == "pack" else {}),
        instance_filter_config=InstanceFilterConfig(
            repetition_max_period=13,
            repetition_min_period=1,
            repetition_max_count=32,
        ),
    )


def build_data_loader() -> NumpyDataLoaderConfig:
    """Build the training data-loader configuration."""
    return NumpyDataLoaderConfig(
        global_batch_size=DEFAULT_GLOBAL_BATCH_TOKENS,
        seed=TRAINING_SEED,
        num_workers=DATA_LOADER_WORKERS,
        prefetch_factor=DATA_LOADER_PREFETCH_FACTOR,
    )



