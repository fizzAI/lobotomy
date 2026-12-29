"""Open-MAGVIT2 image tokenization for the streaming tokenizer.

The encoder and lookup-free quantizer follow the Open-MAGVIT2 implementation in
https://github.com/TencentARC/SEED-Voken (Apache-2.0). The 16384-codebook pretrain
checkpoint expects 256x256 RGB images and produces a 16x16 grid of codebook indices.
"""

from __future__ import annotations

import gc
import hashlib
import logging
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from PIL import Image
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Sequence

log = logging.getLogger(__name__)

OPEN_MAGVIT2_IDENTIFIER = "TencentARC/Open-MAGVIT2-Tokenizer-16384-Pretrain"
OPEN_MAGVIT2_CHECKPOINT = "pretrain256_16384.ckpt"
OPEN_MAGVIT2_CODEBOOK_SIZE = 16_384
OPEN_MAGVIT2_IMAGE_SIZE = 256
OPEN_MAGVIT2_GRID_SIZE = 16
OPEN_MAGVIT2_TOKENS_PER_IMAGE = OPEN_MAGVIT2_GRID_SIZE**2
OPEN_MAGVIT2_Z_CHANNELS = 14
OPEN_MAGVIT2_CH = 128
OPEN_MAGVIT2_CH_MULT = (1, 1, 2, 2, 4)
OPEN_MAGVIT2_NUM_RES_BLOCKS = 4


class _ResBlock(nn.Module):
    """Residual block matching the Open-MAGVIT2 encoder state dictionary."""

    def __init__(self, in_filters: int, out_filters: int):
        super().__init__()
        self.in_filters = in_filters
        self.out_filters = out_filters
        self.norm1 = nn.GroupNorm(32, in_filters, eps=1e-6)
        self.norm2 = nn.GroupNorm(32, out_filters, eps=1e-6)
        self.conv1 = nn.Conv2d(in_filters, out_filters, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_filters, out_filters, kernel_size=3, padding=1, bias=False)
        if in_filters != out_filters:
            self.nin_shortcut = nn.Conv2d(in_filters, out_filters, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = x * torch.sigmoid(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = x * torch.sigmoid(x)
        x = self.conv2(x)
        if self.in_filters != self.out_filters:
            residual = self.nin_shortcut(residual)
        return x + residual


class _DownBlock(nn.Module):
    """One encoder downsampling stage with the upstream module attribute names."""

    block: nn.ModuleList
    downsample: nn.Conv2d | None

    def __init__(self, blocks: nn.ModuleList, downsample: nn.Conv2d | None):
        super().__init__()
        self.block = blocks
        self.downsample = downsample


class _Encoder(nn.Module):
    """Encoder matching the Open-MAGVIT2 pretrain checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(3, OPEN_MAGVIT2_CH, kernel_size=3, padding=1, bias=False)
        down_blocks = []
        in_ch_mult = (1, *OPEN_MAGVIT2_CH_MULT)
        for level, multiplier in enumerate(OPEN_MAGVIT2_CH_MULT):
            block_in = OPEN_MAGVIT2_CH * in_ch_mult[level]
            block_out = OPEN_MAGVIT2_CH * multiplier
            blocks = nn.ModuleList()
            for _ in range(OPEN_MAGVIT2_NUM_RES_BLOCKS):
                blocks.append(_ResBlock(block_in, block_out))
                block_in = block_out
            downsample = None
            if level < len(OPEN_MAGVIT2_CH_MULT) - 1:
                downsample = nn.Conv2d(block_out, block_out, kernel_size=3, stride=2, padding=1)
            down_blocks.append(_DownBlock(blocks, downsample))
        self.down = nn.ModuleList(down_blocks)

        final_channels = OPEN_MAGVIT2_CH * OPEN_MAGVIT2_CH_MULT[-1]
        self.mid_block = nn.ModuleList(
            [_ResBlock(final_channels, final_channels) for _ in range(OPEN_MAGVIT2_NUM_RES_BLOCKS)]
        )
        self.norm_out = nn.GroupNorm(32, final_channels, eps=1e-6)
        self.conv_out = nn.Conv2d(final_channels, OPEN_MAGVIT2_Z_CHANNELS, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for down in self.down:
            if not isinstance(down, _DownBlock):
                raise TypeError("unexpected encoder down block")
            for block in down.block:
                x = block(x)
            if down.downsample is not None:
                x = down.downsample(x)
        for block in self.mid_block:
            x = block(x)
        x = self.norm_out(x)
        x = x * torch.sigmoid(x)
        return self.conv_out(x)


def _checkpoint_path(identifier: str) -> Path:
    """Resolve a local checkpoint file, local directory, or Hugging Face repo identifier."""
    path = Path(identifier)
    if path.is_file():
        return path
    if path.is_dir():
        candidate = path / OPEN_MAGVIT2_CHECKPOINT
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"'{identifier}' does not contain {OPEN_MAGVIT2_CHECKPOINT}")

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=identifier, filename=OPEN_MAGVIT2_CHECKPOINT))


def _extract_encoder_state(raw: dict[str, Any], encoder: _Encoder) -> dict[str, Any]:
    """Extract either EMA or direct encoder parameters from a SEED-Voken checkpoint."""
    expected = {key.replace(".", ""): key for key in encoder.state_dict()}
    state: dict[str, Any] = {}
    for key, value in raw.items():
        if not key.startswith("model_ema.encoder"):
            continue
        flat = key[len("model_ema.") :].replace(".", "")
        suffix = flat[len("encoder") :]
        target = expected.get(suffix)
        if target is None:
            raise RuntimeError(f"unexpected encoder parameter in checkpoint: {key!r}")
        state[target] = value

    if not state:
        for key, value in raw.items():
            if key.startswith("encoder."):
                state[key[len("encoder.") :]] = value

    missing = sorted(set(expected.values()) - set(state))
    if missing:
        raise RuntimeError(
            f"Open-MAGVIT2 checkpoint is missing {len(missing)} encoder parameter(s), "
            f"starting with {missing[0]!r}"
        )
    return state


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def preprocess_image(image: Image.Image, size: int = OPEN_MAGVIT2_IMAGE_SIZE) -> torch.Tensor:
    """Resize the short side to ``size``, center-crop, and normalize to ``[-1, 1]``."""
    image = image.convert("RGB")
    width, height = image.size
    short, long = (width, height) if width <= height else (height, width)
    new_short = size
    new_long = int(new_short * long / short)
    new_w, new_h = (new_short, new_long) if width <= height else (new_long, new_short)
    if (height, width) != (new_h, new_w):
        image = image.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    top = round((image.height - size) / 2.0)
    left = round((image.width - size) / 2.0)
    image = image.crop((left, top, left + size, top + size))
    array = (np.asarray(image) / 127.5 - 1.0).astype(np.float32)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def read_image(value: Any, *, timeout: tuple[float, float] = (10.0, 60.0)) -> Image.Image:
    """Decode an image from an HF image object, bytes, PIL image, path, or URL."""
    import requests

    if value is None:
        raise ValueError("image value is null")
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, (bytes, bytearray, memoryview)):
        image = Image.open(BytesIO(bytes(value)))
    elif isinstance(value, dict):
        data = value.get("bytes")
        if data:
            return read_image(bytes(data), timeout=timeout)
        path = value.get("path") or value.get("url")
        if path:
            return read_image(path, timeout=timeout)
        raise ValueError("image object has no bytes or path")
    elif isinstance(value, str):
        if value.startswith(("http://", "https://")):
            response = requests.get(value, timeout=timeout)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
        else:
            image = Image.open(value)
    else:
        raise TypeError(f"unsupported image value of type {type(value).__name__}")

    try:
        image.load()
    except Exception:
        image.close()
        raise
    return image


def resolve_image_token_offset(adapter: Any, count: int = OPEN_MAGVIT2_CODEBOOK_SIZE) -> int:
    """Find the first ``<|image_00000|>`` token and verify the full contiguous range."""
    first = adapter.token_to_id("<|image_00000|>")
    if first is None:
        raise ValueError(
            "Image tokenization requires a tokenizer with <|image_00000|> through "
            "<|image_16383|> tokens (for example glossia/Rambley-Image-LM-Tokenizer-v1-32k)"
        )
    for code in range(count):
        token = f"<|image_{code:05d}|>"
        token_id = adapter.token_to_id(token)
        if token_id != first + code:
            raise ValueError(f"Image token {token!r} has ID {token_id!r}; expected {first + code}")
    return int(first)


class OpenMAGVIT2Tokenizer:
    """Encode RGB images into 16384-codebook Open-MAGVIT2 indices."""

    def __init__(self, identifier: str = OPEN_MAGVIT2_IDENTIFIER, *, device: str = "auto"):
        self.identifier = identifier
        self.checkpoint = _checkpoint_path(identifier)
        self.device = _resolve_device(device)
        encoder = _Encoder()
        raw = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        encoder.load_state_dict(_extract_encoder_state(state, encoder), strict=True)
        del raw, state
        gc.collect()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        self.encoder = encoder.eval().to(self.device)
        self._fingerprint = _file_sha256(self.checkpoint)

    @property
    def fingerprint(self) -> str:
        """Hash of the checkpoint contents, used in shard resume markers."""
        return self._fingerprint

    @property
    def tokens_per_image(self) -> int:
        return OPEN_MAGVIT2_TOKENS_PER_IMAGE

    def encode_images(self, images: Sequence[Image.Image]) -> list[list[int]]:
        """Encode PIL images into row-major codebook index lists."""
        if not images:
            return []
        batch = torch.stack([preprocess_image(image) for image in images]).to(self.device)
        with torch.inference_mode():
            latents = self.encoder(batch)
        mask = (2 ** torch.arange(OPEN_MAGVIT2_Z_CHANNELS, device=latents.device)).view(
            1, OPEN_MAGVIT2_Z_CHANNELS, 1, 1
        )
        codes = ((latents > 0).to(torch.long) * mask).sum(dim=1)
        return [code.flatten().tolist() for code in codes]
