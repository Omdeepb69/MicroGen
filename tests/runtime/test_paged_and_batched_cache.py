"""Paged KV storage and batched forward must reproduce unbatched contiguous execution."""

from typing import List

import pytest
import torch

from microgen.runtime.batched_cache import BatchedCacheView, batched_forward
from microgen.runtime.kv_cache import KVCacheState
from microgen.runtime.paged_kv import PagedKVCache, PagedKVCacheAllocator, PagedKVCacheManager, PagedKVPool
from tests.model_fixtures import VOCAB_SIZE, backend_for

ATOL = 1e-5


def _reference_logits(backend, prompt: List[int], steps: int) -> List[torch.Tensor]:
    cache = KVCacheState()
    logits, _ = backend.prefill(torch.tensor([prompt]), cache=cache)
    out = [logits]
    for _ in range(steps):
        token = logits.argmax(-1, keepdim=True)
        logits, _ = backend.decode(token, cache=cache)
        out.append(logits)
    return out


@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
def test_paged_cache_matches_contiguous_cache(model_name):
    backend = backend_for(model_name)
    prompt = torch.randint(0, VOCAB_SIZE, (11,), generator=torch.Generator().manual_seed(1)).tolist()
    reference = _reference_logits(backend, prompt, steps=7)

    pool = PagedKVPool(num_blocks=8, block_size=4)
    cache = PagedKVCache(pool, "seq")
    logits, _ = backend.prefill(torch.tensor([prompt]), cache=cache)
    paged = [logits]
    for _ in range(7):
        logits, _ = backend.decode(logits.argmax(-1, keepdim=True), cache=cache)
        paged.append(logits)

    for ref, got in zip(reference, paged):
        torch.testing.assert_close(got, ref, atol=ATOL, rtol=0)
    # 18 tokens in 4-token blocks -> 5 blocks drawn from the shared pool.
    assert cache.block_table.num_blocks() == 5
    assert pool.allocator.get_num_free_blocks() == 3
    cache.release()
    assert pool.allocator.get_num_free_blocks() == 8


@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
@pytest.mark.parametrize("paged", [False, True])
def test_batched_forward_matches_individual_execution_with_staggered_arrivals(model_name, paged):
    backend = backend_for(model_name)
    gen = torch.Generator().manual_seed(2)
    prompts = [torch.randint(0, VOCAB_SIZE, (n,), generator=gen).tolist() for n in (5, 9, 2)]
    steps = 5
    references = [_reference_logits(backend, p, steps) for p in prompts]

    pool = PagedKVPool(num_blocks=32, block_size=4)
    caches = [PagedKVCache(pool, f"s{i}") if paged else KVCacheState() for i in range(3)]

    # Rows 0 and 1 prefill together; row 2 is prefilled later while the others decode.
    first = batched_forward(backend, caches[:2], prompts[:2])
    outputs = [[first[0:1]], [first[1:2]], []]
    late = batched_forward(backend, caches[2:], prompts[2:])
    outputs[2].append(late)
    last = [int(first[0].argmax()), int(first[1].argmax()), int(late[0].argmax())]

    for _ in range(steps):
        logits = batched_forward(backend, caches, [[t] for t in last])
        for row in range(3):
            outputs[row].append(logits[row : row + 1])
            last[row] = int(logits[row].argmax())

    for row in range(3):
        for ref, got in zip(references[row], outputs[row]):
            torch.testing.assert_close(got, ref, atol=ATOL, rtol=0)


def test_batched_view_masks_padding_and_positions():
    caches = [KVCacheState(), KVCacheState()]
    caches[0].update(torch.zeros(1, 2, 3, 4), torch.zeros(1, 2, 3, 4), 0)
    view = BatchedCacheView(caches, new_token_counts=[1, 2], query_length=2)
    # Row 0: past 3 + 1 new = 4; row 1: 0 past + 2 new = 2; kv length 4, past length 2.
    assert view.get_seq_length() == 2
    assert view.attention_mask().tolist() == [[1, 1, 1, 1], [0, 0, 1, 1]]
    assert view.position_ids().tolist() == [[0, 3], [0, 1]]


def test_batched_view_rejects_evicting_caches():
    cache = KVCacheState(sliding_window_size=2)
    view = BatchedCacheView([cache], new_token_counts=[3], query_length=3)
    with pytest.raises(RuntimeError, match="sliding window"):
        view.update(torch.zeros(1, 1, 3, 2), torch.zeros(1, 1, 3, 2), 0)


def test_pool_exhaustion_is_all_or_nothing_and_blocks_return():
    manager = PagedKVCacheManager(PagedKVPool(num_blocks=4, block_size=4))
    manager.allocate("a", max_seq_len=12)  # 3 blocks
    assert not manager.can_allocate(8)
    with pytest.raises(MemoryError):
        manager.allocate("b", max_seq_len=8)
    assert manager.pool.allocator.get_num_free_blocks() == 1
    assert manager.get("b") is None
    manager.free("a")
    assert manager.can_allocate(16)
    assert not manager.fits_at_all(17)


def test_double_free_raises():
    allocator = PagedKVCacheAllocator(num_blocks=2, block_size=4)
    block = allocator.allocate_block()
    allocator.free_block(block)
    with pytest.raises(ValueError, match="double free"):
        allocator.free_block(block)


def test_paged_rollback_truncates_every_layer():
    pool = PagedKVPool(num_blocks=4, block_size=4)
    cache = PagedKVCache(pool, "s")
    keys = torch.arange(2 * 6 * 3, dtype=torch.float32).reshape(1, 2, 6, 3)
    for layer in range(2):
        cache.update(keys, keys + 1, layer)
    cache.rollback(2)
    for layer in range(2):
        k, v = cache.get_layer(layer)
        torch.testing.assert_close(k, keys[..., :4, :])
        torch.testing.assert_close(v, keys[..., :4, :] + 1)
    assert cache.get_seq_length() == 4


@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
def test_batched_prefill_computes_logits_for_the_last_position_only(model_name):
    backend = backend_for(model_name)
    shapes = []
    forward = backend.model.forward

    def spy(*args, **kwargs):
        out = forward(*args, **kwargs)
        shapes.append(tuple(out.logits.shape))
        return out

    backend.model.forward = spy
    logits = batched_forward(backend, [KVCacheState(), KVCacheState()], [[1, 2, 3, 4, 5], [6, 7]])
    assert shapes == [(2, 1, VOCAB_SIZE)]  # the LM head never ran on the other prompt positions
    assert logits.shape == (2, VOCAB_SIZE)
