import pytest
import torch

from lobotomy.modeling.nn.attention import AttentionBackendName, KVCacheManager
from lobotomy.modeling.testing import GPU_MARKS
from lobotomy.modeling.testing.flex import flex_math_backend  # noqa: F401


@pytest.mark.parametrize(("batch_size", "max_seq_len"), [(2, 4), (1, 8)])
def test_loop_cache_reset_and_resize(batch_size, max_seq_len):
    manager = KVCacheManager(2, 4, 1, 4, torch.device("cpu"), dtype=torch.float32)
    manager.prepare_loop_caches(3)
    caches = [manager.get_loop_cache(i) for i in range(3)]
    assert len({cache.k_cache.data_ptr() for cache in caches}) == 3
    for cache in caches:
        cache.k_cache.fill_(1)
        cache.v_cache.fill_(2)
        cache.record_leftpad(torch.tensor([0, 1]))
        cache.update_seqlen(2)
    manager.reset(batch_size, max_seq_len)
    for cache in caches:
        assert cache.current_position() == 0
        assert cache.cache_seqlens.item() == 0
        assert cache.k_cache.shape == (batch_size, max_seq_len, 1, 4)
        assert not cache.k_cache.any()
        assert not cache.v_cache.any()
        assert not cache.cache_leftpad.any()
    # A new request may use a different loop count, without retaining unnecessary caches.
    manager.prepare_loop_caches(2)
    with pytest.raises(IndexError):
        manager.get_loop_cache(2)
    assert not manager.state_dict()


@pytest.mark.parametrize("backend_name", ["torch", "flex"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=GPU_MARKS)])
@pytest.mark.parametrize(("heads", "kv_heads"), [(4, 2), (28, 7)])
@pytest.mark.parametrize(("window_size", "sinks"), [((-1, -1), False), ((2, 0), True)])
def test_cached_prefill_and_decode_match_unpadded_attention(
    request, backend_name, device, heads, kv_heads, window_size, sinks
):
    if device == "cpu" and backend_name == "flex":
        request.getfixturevalue("flex_math_backend")
    torch.manual_seed(42)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    backend = (
        AttentionBackendName(backend_name)
        .build(head_dim=32, n_heads=heads, n_kv_heads=kv_heads, window_size=window_size)
        .to(device)
    )
    reference = AttentionBackendName.torch.build(
        head_dim=32, n_heads=heads, n_kv_heads=kv_heads, window_size=window_size
    ).to(device)
    inputs = tuple(
        torch.randn(2, 8, n, 32, device=device, dtype=dtype) for n in (heads, kv_heads, kv_heads)
    )
    sink = torch.linspace(-2, 2, heads, device=device) if sinks else None
    manager = KVCacheManager(2, 12, kv_heads, 32, torch.device(device), dtype=dtype)
    manager.record_leftpad(torch.tensor([0, 2], device=device, dtype=torch.int32))
    with torch.inference_mode():
        start = 0
        for width in (4, 1, 2, 1):
            end = start + width
            actual = backend(
                tuple(x[:, start:end] for x in inputs), kv_cache_manager=manager, sink_bias=sink
            )
            for row, pad in enumerate((0, 2)):
                expected = reference(
                    tuple(x[row : row + 1, pad:end] for x in inputs), sink_bias=sink
                )
                valid_start = max(start, pad)
                torch.testing.assert_close(
                    actual[row : row + 1, valid_start - start :],
                    expected[:, valid_start - pad :],
                    atol=1e-2 if device == "cuda" else 2e-6,
                    rtol=2e-2 if device == "cuda" else 2e-5,
                )
            manager.update_seqlen(width)
            assert manager.current_position() == end
            start = end
        manager.reset(2, 10)
        assert manager.current_position() == 0
        assert manager.cache_seqlens.item() == 0
        manager.reset(1, 16)
        assert manager.current_position() == 0
