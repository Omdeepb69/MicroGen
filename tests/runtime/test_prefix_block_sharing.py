"""Block-level prefix sharing in the paged pool: exactness, immutability, refcounts, eviction."""

from typing import List

import pytest
import torch

from microgen.runtime.kv_cache import KVCacheState
from microgen.runtime.paged_attention import available_paged_attention_kernels
from microgen.runtime.paged_kv import (
    PagedKVCacheAllocator,
    PagedKVCacheManager,
    PagedKVPool,
    prefix_block_hashes,
)
from microgen.scheduler import ContinuousBatchingScheduler, Request, RequestStatus
from tests.model_fixtures import VOCAB_SIZE, backend_for, kernel_device

BLOCK = 4


def _greedy(backend, prompt: List[int], steps: int) -> List[int]:
    cache = KVCacheState()
    logits, _ = backend.prefill(torch.tensor([prompt]), cache=cache)
    out = []
    for _ in range(steps):
        out.append(int(logits.argmax()))
        logits, _ = backend.decode(torch.tensor([[out[-1]]]), cache=cache)
    return out


def _tokens(n: int, seed: int) -> List[int]:
    return torch.randint(0, VOCAB_SIZE, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def test_digests_identify_whole_prefixes_not_single_blocks():
    a = prefix_block_hashes([1, 2, 3, 4, 5, 6, 7, 8], BLOCK, 2)
    b = prefix_block_hashes([9, 9, 9, 9, 5, 6, 7, 8], BLOCK, 2)
    assert a[0] != b[0] and a[1] != b[1]  # same second block, different history
    assert prefix_block_hashes([1, 2, 3, 4, 0, 0, 0, 0], BLOCK, 1) == a[:1]


def test_allocator_keeps_published_blocks_until_evicted():
    allocator = PagedKVCacheAllocator(num_blocks=2, block_size=BLOCK)
    block = allocator.allocate_block()
    allocator.publish(block, b"h")
    allocator.free_block(block)
    assert allocator.get_num_free_blocks() == 2  # unreferenced cached blocks count as free
    assert allocator.lookup(b"h") is block
    with pytest.raises(ValueError, match="double free"):
        allocator.free_block(block)

    allocator.acquire(block)  # revive
    assert block.ref_count == 1 and allocator.get_num_free_blocks() == 1
    allocator.free_block(block)

    other = allocator.allocate_block()  # takes the free-list block first
    evicted = allocator.allocate_block()  # then evicts the cached one
    assert evicted is block and other is not block
    assert allocator.lookup(b"h") is None and block.content_hash is None


@pytest.mark.parametrize("kernel", [None] + sorted(available_paged_attention_kernels()))
@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
def test_shared_blocks_reproduce_unshared_greedy_outputs(model_name, kernel):
    backend = backend_for(model_name, device=kernel_device(kernel))
    system = _tokens(10, seed=1)
    first = system + _tokens(3, seed=2)
    prompts = [
        first,                              # exact repeat
        system + _tokens(5, seed=3),        # same system prompt, different user turn
        _tokens(9, seed=4),                 # cold
    ]
    expected_first = _greedy(backend, first, 5)
    expected = [_greedy(backend, p, 5) for p in prompts]
    if kernel:
        backend.enable_paged_attention(kernel)

    manager = PagedKVCacheManager(PagedKVPool(num_blocks=40, block_size=BLOCK), enable_prefix_caching=True)
    scheduler = ContinuousBatchingScheduler(backend, manager, max_batch_size=4)
    seed = Request("seed", "", first, max_new_tokens=5, temperature=0.0)
    scheduler.add_request(seed)
    scheduler.run_until_complete()
    assert seed.generated_token_ids == expected_first

    requests = [Request(f"r{i}", "", p, max_new_tokens=5, temperature=0.0) for i, p in enumerate(prompts)]
    for req in requests:
        scheduler.add_request(req)
    scheduler.run_until_complete()

    assert [r.generated_token_ids for r in requests] == expected
    # Repeat (13 tokens): 3 full blocks; shared system prompt (10 tokens): 2 full blocks.
    assert scheduler.prefix_hits == 2
    assert scheduler.prefix_tokens_reused == 3 * BLOCK + 2 * BLOCK


def test_multi_turn_reuses_generated_tokens():
    backend = backend_for("llama")
    turn1 = _tokens(6, seed=5)
    manager = PagedKVCacheManager(PagedKVPool(num_blocks=40, block_size=BLOCK), enable_prefix_caching=True)
    scheduler = ContinuousBatchingScheduler(backend, manager, max_batch_size=2)
    first = Request("t1", "", turn1, max_new_tokens=7, temperature=0.0)
    scheduler.add_request(first)
    scheduler.run_until_complete()

    turn2 = turn1 + first.generated_token_ids + _tokens(3, seed=6)  # 16 tokens of history + 3 new
    expected = _greedy(backend, turn2, 4)
    second = Request("t2", "", turn2, max_new_tokens=4, temperature=0.0)
    scheduler.add_request(second)
    scheduler.run_until_complete()
    assert second.generated_token_ids == expected
    # 12 of turn 1's 13 tokens have K/V (the last sampled token was never fed): 3 full blocks.
    assert scheduler.prefix_tokens_reused == 3 * BLOCK


def test_shared_blocks_are_never_written_and_refcounted():
    backend = backend_for("gpt2")
    pool = PagedKVPool(num_blocks=40, block_size=BLOCK)
    manager = PagedKVCacheManager(pool, enable_prefix_caching=True)
    prompt = _tokens(9, seed=7)
    scheduler = ContinuousBatchingScheduler(backend, manager, max_batch_size=4)
    scheduler.add_request(Request("seed", "", prompt, max_new_tokens=1, temperature=0.0))
    scheduler.run_until_complete()

    digests = prefix_block_hashes(prompt, BLOCK, 2)
    shared = [pool.allocator.lookup(d) for d in digests]
    assert all(b is not None for b in shared)
    keys, values = pool.layer(0)
    before = [(keys[b.block_id].clone(), values[b.block_id].clone()) for b in shared]

    readers = [Request(f"r{i}", "", prompt + [i], max_new_tokens=6, temperature=0.0) for i in range(2)]
    for req in readers:
        scheduler.add_request(req)
    scheduler.step()  # both admitted, sharing the blocks
    assert [b.ref_count for b in shared] == [2, 2]
    scheduler.run_until_complete()

    for block, (k, v) in zip(shared, before):
        assert torch.equal(keys[block.block_id], k) and torch.equal(values[block.block_id], v)
        assert block.ref_count == 0 and pool.allocator.is_evictable(block)
    assert pool.allocator.get_num_free_blocks() == pool.num_blocks


def test_cached_blocks_are_evicted_when_the_pool_is_needed():
    backend = backend_for("gpt2")
    pool = PagedKVPool(num_blocks=6, block_size=BLOCK)
    manager = PagedKVCacheManager(pool, enable_prefix_caching=True)
    scheduler = ContinuousBatchingScheduler(backend, manager, max_batch_size=1)
    scheduler.add_request(Request("a", "", _tokens(13, seed=8), max_new_tokens=3, temperature=0.0))
    scheduler.run_until_complete()
    assert pool.allocator.get_num_cached_blocks() >= 3

    big = Request("b", "", _tokens(20, seed=9), max_new_tokens=4, temperature=0.0)  # needs all 6 blocks
    scheduler.add_request(big)
    scheduler.run_until_complete()
    assert big.status == RequestStatus.COMPLETED
    assert big.generated_token_ids == _greedy(backend, big.prompt_ids, 4)


def test_admission_counts_revived_blocks_against_capacity():
    pool = PagedKVPool(num_blocks=4, block_size=BLOCK)
    manager = PagedKVCacheManager(pool, enable_prefix_caching=True)
    prompt = list(range(9))
    cache = manager.allocate("a", max_seq_len=9, prompt_ids=prompt)
    cache.advance(1, 9)  # pretend the 9 tokens were computed
    manager.publish_prefix("a", prompt)
    manager.free("a")  # 2 full blocks cached, all 4 counted free

    # Sharing 2 blocks leaves 2 free blocks for the rest: 16 tokens fit, 17 do not.
    assert manager.can_allocate(16, prompt_ids=prompt)
    assert not manager.can_allocate(17, prompt_ids=prompt)
    manager.allocate("b", max_seq_len=16, prompt_ids=prompt)
    assert manager.cached_prefix_length("b") == 2 * BLOCK
    assert pool.allocator.get_num_free_blocks() == 0


def test_prefix_caching_is_off_by_default():
    manager = PagedKVCacheManager(PagedKVPool(num_blocks=8, block_size=BLOCK))
    prompt = list(range(9))
    cache = manager.allocate("a", max_seq_len=9, prompt_ids=prompt)
    cache.advance(1, 9)
    manager.publish_prefix("a", prompt)
    manager.free("a")
    manager.allocate("b", max_seq_len=9, prompt_ids=prompt)
    assert manager.cached_prefix_length("b") == 0
