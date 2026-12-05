from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from lobotomy.config import StrEnum

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["DataCollator"]


class PaddingDirection(StrEnum):
    """
    Specifies the direction to pad instances when needed.
    """

    left = "left"
    right = "right"


def _value(item: Any, key: str) -> Any:
    return item.get(key) if isinstance(item, dict) else None


def _pad(
    value: Any, pad_shape: tuple[int, ...], *, dtype: torch.dtype | None = None, pad_value: Any
):
    tensor = value if isinstance(value, torch.Tensor) else torch.tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return F.pad(tensor, pad_shape, value=pad_value)


@dataclass
class DataCollator:
    """
    The default data collator used by :class:`~lobotomy.data.data_loader.TextDataLoaderBase`
    subclasses.

    :param pad_token_id: The token ID to use for padding.
    :param pad_direction: The direction to pad instances.
    :param label_ignore_index: The index to use for ignored labels.
    :param vocab_size: If set, validate that all token IDs in the collated batch are
        in ``[0, vocab_size)``. This catches out-of-range IDs early with a clear error
        message, which is especially useful when using ``torch.compile`` where the
        resulting CUDA error would otherwise be opaque.
    """

    pad_token_id: int
    pad_direction: PaddingDirection = PaddingDirection.right
    label_ignore_index: int = -100
    vocab_size: int | None = None

    def __call__(self, items: Sequence[dict[str, Any]] | Sequence[torch.Tensor]) -> dict[str, Any]:
        """
        Create a batch from a sequence of instances.
        """
        assert items
        max_len = max(len(item["input_ids"] if isinstance(item, dict) else item) for item in items)
        max_docs = max(
            len(item["doc_lens"]) if isinstance(item, dict) and "doc_lens" in item else 0
            for item in items
        )

        input_ids = []
        # Each optional field keeps its declaration order so the collated dict has a
        # stable key order regardless of which fields the instances provide.
        optional: dict[str, list[Any]] = {
            "attention_mask": [],
            "attention_bias": [],
            "label_mask": [],
            "index": [],
            "instance_mask": [],
            "doc_lens": [],
        }
        max_doc_lens = []
        metadata = []

        for item in items:
            tokens = item["input_ids"] if isinstance(item, dict) else item
            pad_shape = (
                (max_len - len(tokens), 0)
                if self.pad_direction == PaddingDirection.left
                else (0, max_len - len(tokens))
            )
            input_ids.append(_pad(tokens, pad_shape, dtype=torch.long, pad_value=self.pad_token_id))

            attention_mask = _value(item, "attention_mask")
            if attention_mask is not None:
                optional["attention_mask"].append(
                    _pad(attention_mask, pad_shape, dtype=torch.float, pad_value=0.0)
                )

            attention_bias = _value(item, "attention_bias")
            if attention_bias is not None:
                tensor = (
                    attention_bias
                    if isinstance(attention_bias, torch.Tensor)
                    else torch.tensor(attention_bias)
                )
                while tensor.ndim < 3:
                    tensor = tensor.unsqueeze(0)
                pad_value = False if tensor.dtype == torch.bool else float("-inf")
                optional["attention_bias"].append(
                    F.pad(tensor, pad_shape + pad_shape, value=pad_value)
                )

            label_mask = _value(item, "label_mask")
            if label_mask is not None:
                optional["label_mask"].append(
                    _pad(label_mask, pad_shape, dtype=torch.bool, pad_value=False)
                )

            for name in ("index", "instance_mask"):
                value = _value(item, name)
                if value is not None:
                    optional[name].append(torch.tensor(value))

            doc_lens = _value(item, "doc_lens")
            if doc_lens is not None:
                optional["doc_lens"].append(
                    _pad(doc_lens, (0, max_docs - len(doc_lens)), pad_value=0)
                )
                max_doc_lens.append(int(doc_lens.max()))

            item_metadata = _value(item, "metadata")
            if item_metadata is not None:
                metadata.append(item_metadata)

        out: dict[str, Any] = {"input_ids": torch.stack(input_ids)}

        if self.vocab_size is not None:
            input_ids_batch = out["input_ids"]
            # A single paired reduction replaces the two full-size comparison tensors;
            # the detailed mask is only built when something is actually out of range.
            lowest, highest = torch.aminmax(input_ids_batch)
            if lowest < 0 or highest >= self.vocab_size:
                invalid = (input_ids_batch < 0) | (input_ids_batch >= self.vocab_size)
                bad_ids = input_ids_batch[invalid].unique().tolist()
                positions = invalid.nonzero(as_tuple=False).tolist()
                raise ValueError(
                    f"Token IDs {bad_ids} outside valid range [0, {self.vocab_size}). "
                    f"Found at (batch_idx, pos): {positions[:10]}"
                )

        for name, values in optional.items():
            if values:
                out[name] = torch.stack(values)
        if max_doc_lens:
            out["max_doc_lens"] = max_doc_lens
        if metadata:
            out["metadata"] = metadata

        return out
