import torch


def greedy_selection(logits: torch.Tensor) -> torch.Tensor:
    """
    Deterministically select the next token as the one with the highest logit.

    :param logits: Logits tensor of shape ``(..., vocab_size)``.

    :returns: Selected token indices of shape ``(...)``.
    """
    return logits.argmax(dim=-1)


def top_k_filtering(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """
    Filter logits to keep only the top k tokens.

    :param logits: Logits tensor of shape ``(..., vocab_size)``.
    :param top_k: Number of top tokens to keep.

    :returns: Filtered logits with -inf for tokens outside top k.
    """
    if top_k <= 0:
        return logits

    # Get the kth largest value
    kth_values, _ = torch.topk(logits, k=min(top_k, logits.size(-1)), dim=-1)
    kth_value = kth_values[..., -1].unsqueeze(-1)

    # Set all logits below the kth value to -inf
    return torch.where(logits < kth_value, torch.full_like(logits, float("-inf")), logits)


def top_p_filtering(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    Filter logits using nucleus (top-p) sampling.

    :param logits: Logits tensor of shape ``(..., vocab_size)``.
    :param top_p: Cumulative probability threshold for nucleus sampling.

    :returns: Filtered logits with -inf for tokens outside the nucleus.
    """
    if top_p <= 0.0 or top_p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 0] = False

    # Shift the mask to include the token that crosses the threshold
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()

    indices_to_remove = sorted_indices_to_remove.scatter(
        -1, sorted_indices, sorted_indices_to_remove
    )

    # Set filtered tokens to -inf
    return logits.masked_fill(indices_to_remove, float("-inf"))


def _token_distribution(
    logits: torch.Tensor,
    do_sample: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Return the distribution the next token is drawn from, or ``None`` for greedy selection."""
    if not do_sample or temperature == 0:
        return None

    # Match scoring precision: dividing low-precision logits first rounds the
    # sampling distribution differently from FP32 temperature-scaled log-probs.
    scaled_logits = logits.to(dtype) / temperature
    if top_k != -1:
        scaled_logits = top_k_filtering(scaled_logits, top_k)
    if top_p != 1.0:
        scaled_logits = top_p_filtering(scaled_logits, top_p)

    return torch.softmax(scaled_logits, dim=-1, dtype=dtype)


def sample_next_token(
    logits: torch.Tensor,
    do_sample: bool = True,
    temperature: float = 0.0,
    top_k: int = -1,
    top_p: float = 1.0,
    dtype: torch.dtype = torch.float32,
    with_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """
    Sample from the logits using temperature scaling with optional top-k and top-p filtering.

    :param logits: Logits tensor of shape ``(..., vocab_size)``.
    :param do_sample: Whether to sample from the distribution. If False, uses greedy selection.
                      If True, applies temperature scaling and optional top-k and top-p filtering.
    :param temperature: Temperature for scaling. Higher values increase randomness.
                        Values < 1.0 make the distribution sharper (more deterministic).
                        Values > 1.0 make the distribution flatter (more random).
                        Value = 0.0 is equivalent to greedy selection.
    :param top_k: Only consider the top k tokens with highest probabilities. -1 means no filtering.
    :param top_p: Only consider the smallest set of tokens whose cumulative
                  probability exceeds this threshold (nucleus sampling). 1.0 means no filtering.
    :param dtype: The dtype of the output tensor. If specified, the input tensor is cast to dtype
        before the operation is performed. This is useful for preventing data type overflows.
    :param with_stats: Also return the log probability of the selected token and the entropy of
        the distribution it was drawn from. These are exactly the values the tempered policy
        assigns, which is what an importance ratio against later policy scores needs, and
        they cost one gather and one reduction over the vocabulary instead of a second
        forward pass.

    :returns: Tuple of ``(tokens, logprobs, entropies)``. The tokens have shape ``(...)`` and
        the statistics match. Both statistics are ``None`` unless ``with_stats`` is set.
    """
    probs = _token_distribution(logits, do_sample, temperature, top_k, top_p, dtype)
    if probs is None:
        tokens = greedy_selection(logits)
        distribution = None if not with_stats else torch.softmax(logits.to(dtype), dim=-1)
    else:
        tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
        distribution = probs if with_stats else None

    if distribution is None:
        return tokens, None, None
    logprobs = distribution.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).log()
    # ``entr`` keeps filtered-out tokens worth zero instead of 0 * -inf.
    return tokens, logprobs, torch.special.entr(distribution).sum(-1)


def select_next_token(
    logits: torch.Tensor,
    do_sample: bool = True,
    temperature: float = 0.0,
    top_k: int = -1,
    top_p: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Select the next token, discarding the statistics :func:`sample_next_token` can return.

    :returns: Selected token indices of shape ``(...)``.
    """
    return sample_next_token(
        logits,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        dtype=dtype,
    )[0]
