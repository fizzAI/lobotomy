import torch


def get_cumulative_document_lengths(doc_lens: torch.Tensor) -> torch.Tensor:
    """
    Transform a batched tensor of document lengths into a 1D tensor of cumulative document
    lengths for the whole batch.

    :param doc_lens: The document lengths, such as those returned by
        :func:`~lobotomy.data.utils.get_document_lengths`.
    """
    return torch.cat(
        [
            torch.tensor([0], dtype=torch.int32, device=doc_lens.device),
            torch.cumsum(doc_lens.masked_select(doc_lens != 0), 0, dtype=torch.int32),
        ]
    )


def get_document_relative_positions(
    cu_doc_lens: torch.Tensor, batch_size: int, seq_len: int
) -> torch.Tensor:
    """Return each packed token's position within its document, shaped like the batch."""
    positions = torch.arange(
        batch_size * seq_len, device=cu_doc_lens.device, dtype=cu_doc_lens.dtype
    )
    documents = torch.bucketize(positions, cu_doc_lens[1:], right=True)
    return (positions - cu_doc_lens[documents]).view(batch_size, seq_len)


def attention_mask_to_cache_leftpad(
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert a left-padding attention mask into a cache leftpad for Flash-Attention.

    The mask is expected to be a boolean or 0/1 tensor of shape ``(batch, seq_len)`` where
    ``True``/1 indicates a *valid* token and the padding is on the **left** side of the
    sequence (i.e. all padding tokens come *before* all valid tokens).

    Returns:
        cache_leftpad: (batch_size,), dtype torch.int32. The index that the KV cache starts.
    """
    if attention_mask.ndim != 2:
        raise ValueError(
            f"expected 2-D attention_mask (batch, seq_len), got shape {attention_mask.shape}"
        )
    if attention_mask.dtype != torch.bool:
        attention_mask = attention_mask != 0

    # Verify prefix-padding property
    # Check that once we see a valid token (True), we don't see any padding tokens (False) after it
    prefix_ok = (attention_mask.cummax(dim=1).values & ~attention_mask).any().item() is False
    if not prefix_ok:
        raise ValueError(
            "attention_mask must represent *prefix padding* (all padding tokens precede valid "
            "tokens) for conversion to flash attention cache leftpad."
        )

    # Find the first True value in each row (where valid tokens start)
    return attention_mask.int().argmax(dim=-1).int()  # (B,)
