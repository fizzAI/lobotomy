"""Utilities for downloading tokenized data shards referenced by a :class:`DataMix`.

Shared by the Fizz pretraining app and the OPD experiment driver. HTTP(S) URLs stream
through ``requests``; other schemes (including ``hf://buckets/...``) go through
:func:`lobotomy.io.download`/:func:`lobotomy.io.copy_file`.
"""

import os

from lobotomy.data.mixes import DataMix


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
    mix: DataMix = DataMix.wildai_ppl_eval,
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


def _download_file(url: str, dst: str) -> None:
    """Lock each destination so ranks cannot race on its .part file."""
    from filelock import FileLock

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with FileLock(f"{dst}.lock"):
        _download_file_unlocked(url, dst)
