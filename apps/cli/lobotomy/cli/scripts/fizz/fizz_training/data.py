"""Data configuration for Fizz pretraining."""

import os

from lobotomy.data import (
    DataMix,
    InstanceFilterConfig,
    NumpyDataLoaderConfig,
    NumpyFSLDatasetConfig,
    NumpyPackedFSLDatasetConfig,
    NumpyPaddedFSLDatasetConfig,
    TokenizerConfig,
)

from .defaults import (
    DATA_LOADER_PREFETCH_FACTOR,
    DATA_LOADER_WORKERS,
    DEFAULT_GLOBAL_BATCH_TOKENS,
    TRAINING_SEED,
)
from .recipe import Recipe

DATA_MIXES = {
    "rambley_16k_pretrain_v1": DataMix.rambley_16k_pretrain_v1,
    "rambley_16k_pretrain_v1.1": DataMix.rambley_16k_pretrain_v1_1,
    "rambley_16k_hq_pretrain_v1": DataMix.rambley_16k_hq_pretrain_v1,
    "dclm_edu_1b": DataMix.dclm_edu_1b,
    "rambley_16k_instruct_no_tools_v1": DataMix.rambley_16k_instruct_no_tools_v1,
    "rambley_16k_synth_decay_v1": DataMix.rambley_16k_synth_decay_v1
}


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


def _download_file_unlocked(url: str, dst: str) -> None:
    """
    Stream ``url`` to ``dst`` (skipping if it already exists), writing through a ``.part`` temp
    file so an interrupted download is not mistaken for a complete one.

    Supports HTTP(S) streaming and other schemes through :func:`lobotomy.io.download`.
    """
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    if not url.startswith(("http://", "https://")):
        from lobotomy.io import copy_file, download

        if url.startswith("hf://"):
            download(url, local_path=f"{dst}.part")
        else:
            copy_file(url, f"{dst}.part", save_overwrite=True, quiet=True)
        os.replace(f"{dst}.part", dst)
        return

    import requests

    tmp = f"{dst}.part"
    with requests.get(url, stream=True, timeout=(30, 300)) as response:
        response.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, dst)


def _predownload_files(
    pairs: list[tuple[str, str]], max_workers: int, batch_size: int = 256
) -> None:
    """Batch HF bucket downloads; use parallel workers for other schemes."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if max_workers < 1 or batch_size < 1:
        raise ValueError("'max_workers' and 'batch_size' must be positive")
    # Mix manifests may reuse a shard, so schedule each destination only once.
    destinations: dict[str, str] = {}
    for remote, local in pairs:
        if local in destinations and destinations[local] != remote:
            raise ValueError(f"Different sources map to the same local path: {local}")
        destinations[local] = remote
    todo = [(remote, local) for local, remote in destinations.items() if not os.path.exists(local)]
    print(
        f"[predownload] {len(destinations) - len(todo)}/{len(destinations)} already downloaded",
        flush=True,
    )
    bucket_pairs = [(remote, local) for remote, local in todo if remote.startswith("hf://buckets/")]
    if bucket_pairs:
        from pathlib import Path

        from lobotomy.io._hf_bucket import download_files

        download_files(
            [(remote, Path(local)) for remote, local in bucket_pairs], batch_size=batch_size
        )
        print(f"[predownload] {len(bucket_pairs)} HF bucket files ready", flush=True)
    other_pairs = [
        (remote, local) for remote, local in todo if not remote.startswith("hf://buckets/")
    ]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_file, remote, local) for remote, local in other_pairs]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            print(f"[predownload {done}/{len(other_pairs)} non-bucket files] finished", flush=True)


def predownload_eval_data(
    data_root: str,
    tokenizer_id: str,
    local_dir: str,
    max_workers: int = 16,
    batch_size: int = 256,
    mix: DataMix = EVAL_DATA_MIX,
) -> str:
    """
    Download all files in the PPL evaluation mix to ``local_dir`` and return the local base dir.

    :param data_root: The remote data root (e.g. ``https://olmo-data.org``).
    :param tokenizer_id: The tokenizer identifier.
    :param local_dir: The local directory to download into.
    :param max_workers: The number of parallel download threads for non-bucket URLs.
    :param batch_size: Maximum HF bucket files per batch; batches run sequentially.
    :param mix: The evaluation data mix to download.
    """
    return predownload_data(mix, data_root, tokenizer_id, local_dir, max_workers, batch_size)


def predownload_data(
    mix: DataMix,
    data_root: str,
    tokenizer_id: str,
    local_dir: str,
    max_workers: int = 16,
    batch_size: int = 256,
) -> str:
    """
    Download the full training mix to ``local_dir`` and return the local base dir.

    :param mix: The training :class:`DataMix` to download.
    :param data_root: The remote data root (e.g. ``https://olmo-data.org``).
    :param tokenizer_id: The tokenizer identifier.
    :param local_dir: The local directory to download into.
    :param max_workers: The number of parallel download threads for non-bucket URLs.
    :param batch_size: Maximum HF bucket files per batch; batches run sequentially.
    """
    local_paths, _ = mix.build(local_dir, tokenizer_id, override_roots=True)
    remote_paths, _ = mix.build(data_root, tokenizer_id)
    _predownload_files(list(zip(remote_paths, local_paths)), max_workers, batch_size)
    return local_dir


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


def _download_file(url: str, dst: str) -> None:
    """Lock each destination so ranks cannot race on its .part file."""
    from filelock import FileLock

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with FileLock(f"{dst}.lock"):
        _download_file_unlocked(url, dst)
