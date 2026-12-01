import logging

import torch
from torch import nn

log = logging.getLogger(__name__)


class KVCacheManager(nn.Module):
    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self._batch_size = batch_size
        self._max_seq_len = max_seq_len
        self._position = 0
        self._loop_count: int | None = None
        self._loop_caches = nn.ModuleList()

        self.kv_cache_shape = (batch_size, max_seq_len, num_kv_heads, head_dim)

        self.k_cache: torch.Tensor
        self.register_buffer(
            "k_cache",
            torch.zeros(self.kv_cache_shape, device=device, dtype=dtype),
            persistent=False,
        )
        self.v_cache: torch.Tensor
        self.register_buffer(
            "v_cache",
            torch.zeros(self.kv_cache_shape, device=device, dtype=dtype),
            persistent=False,
        )
        self.cache_leftpad: torch.Tensor
        self.register_buffer(
            "cache_leftpad",
            torch.zeros(batch_size, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.cache_seqlens: torch.Tensor
        self.register_buffer(
            "cache_seqlens",
            torch.zeros((), dtype=torch.int32, device=device),
            persistent=False,
        )

    def record_leftpad(self, leftpad: torch.Tensor | None):
        if leftpad is not None:
            self.cache_leftpad.copy_(leftpad)

    def update_seqlen(self, seqlen: int):
        # IMPORTANT: The flash-attn kernel interprets cache_seqlens as absolute
        # indices within the KV cache sequence dimension. Not as actual logical
        # sequence lengths that exclude padding.
        self.cache_seqlens.add_(seqlen)
        self._position += seqlen

    def current_position(self) -> int:
        """Return the next cache position without synchronizing the device."""
        return self._position

    def prepare_loop_caches(self, num_loops: int) -> None:
        """
        Prepare independent caches for repeated uses of an attention block.

        The first iteration uses this manager. Later iterations use child managers, which
        share its reset, resize, device, and release lifecycle. The loop count must stay
        fixed until the cache is reset.

        :param num_loops: Number of iterations that will use this block.
        :raises ValueError: If the loop count changes without resetting a populated cache.
        """
        if self._position and self._loop_count != num_loops:
            raise ValueError("Reset the KV cache before changing the number of loop iterations")
        self._loop_count = num_loops
        if len(self._loop_caches) > num_loops - 1:
            self._loop_caches = self._loop_caches[: num_loops - 1]
        while len(self._loop_caches) < num_loops - 1:
            self._loop_caches.append(
                KVCacheManager(
                    self._batch_size,
                    self._max_seq_len,
                    self.num_kv_heads,
                    self.head_dim,
                    self.k_cache.device,
                    dtype=self.k_cache.dtype,
                )
            )

    def get_loop_cache(self, loop_index: int) -> "KVCacheManager":
        """
        Return the cache for a zero-based loop iteration after preparing loop caches.

        :param loop_index: Zero-based loop iteration index.
        """
        return self if loop_index == 0 else self._loop_caches[loop_index - 1]

    def zero_cache(self):
        self._position = 0
        self._loop_count = None
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.cache_leftpad.zero_()
        self.cache_seqlens.zero_()
        for cache in self._loop_caches:
            cache.zero_cache()

    def reallocate(
        self,
        batch_size: int,
        max_seq_len: int,
    ):
        self._batch_size = batch_size
        self._max_seq_len = max_seq_len
        self._position = 0
        self._loop_count = None

        self.kv_cache_shape = (batch_size, max_seq_len, self.num_kv_heads, self.head_dim)

        k = self.k_cache.new_zeros(self.kv_cache_shape)
        v = self.v_cache.new_zeros(self.kv_cache_shape)
        leftpad = self.cache_leftpad.new_zeros((batch_size,), dtype=torch.int32)
        seqlens = self.cache_seqlens.new_zeros(())

        # Re-register to preserve persistent=False
        self.register_buffer("k_cache", k, persistent=False)
        self.register_buffer("v_cache", v, persistent=False)
        self.register_buffer("cache_leftpad", leftpad, persistent=False)
        self.register_buffer("cache_seqlens", seqlens, persistent=False)
        for cache in self._loop_caches:
            cache.reallocate(batch_size, max_seq_len)

    def is_reusable(self, batch_size: int, max_seq_len: int) -> bool:
        return (
            self._batch_size == batch_size
            and self._max_seq_len >= max_seq_len
            # Dropped rows shrink the buffers below the allocated batch size.
            and self.k_cache.shape[0] == batch_size
        )

    def reset(self, batch_size: int, max_seq_len: int):
        """
        Reset the KV cache for new generation parameters.

        If the cache is reusable with the given parameters, it will be zeroed out.
        Otherwise, it will be reallocated with the new dimensions and dtype.

        :param batch_size: The batch size for the cache.
        :param max_seq_len: The maximum sequence length for the cache.
        """
        if self.is_reusable(batch_size, max_seq_len):
            self.zero_cache()
        else:
            log.debug("Unreusable KV cache, reallocating")
            self.reallocate(batch_size, max_seq_len)

    def keep_rows(self, keep: torch.Tensor) -> None:
        """
        Drop the rows where ``keep`` is False, preserving the order of the rest.

        Decoders use this to stop paying for sequences that finished earlier than the
        batch. Every read of the cache takes its batch size from the buffer shapes, so
        the surviving rows are exposed as views of the same storage. The allocated
        capacity is unchanged, and a later call that needs the larger batch reallocates
        instead of reusing the shrunken buffers.

        :param keep: Boolean mask of shape ``(current_rows,)``.
        """
        if bool(keep.all()):
            return
        rows = keep.nonzero(as_tuple=True)[0]
        retained = rows.numel()
        for buffer in (self.k_cache, self.v_cache, self.cache_leftpad):
            buffer[:retained].copy_(buffer.index_select(0, rows))
        self.k_cache = self.k_cache[:retained]
        self.v_cache = self.v_cache[:retained]
        self.cache_leftpad = self.cache_leftpad[:retained]
        history = getattr(self, "dynamic_conv_history", None)
        if history is not None:
            self.dynamic_conv_history = tuple(item.index_select(0, rows) for item in history)
        for cache in self._loop_caches:
            cache.keep_rows(keep)
