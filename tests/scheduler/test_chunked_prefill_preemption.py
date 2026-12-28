"""Chunked prefill and on-demand KV with preemption must not change any request's output."""

from typing import List

import pytest
import torch

import microgen.scheduler.scheduler as scheduler_module
from microgen.runtime.kv_cache import KVCacheManager, KVCacheState
from microgen.runtime.paged_kv import PagedKVCacheManager, PagedKVPool
from microgen.scheduler import ContinuousBatchingScheduler, Request, RequestStatus
from tests.model_fixtures import VOCAB_SIZE, backend_for


def _greedy(backend, prompt: List[int], steps: int) -> List[int]:
    cache = KVCacheState()
    logits, _ = backend.prefill(torch.tensor([prompt]), cache=cache)
    out = []
    for _ in range(steps):
        out.append(int(logits.argmax()))
        logits, _ = backend.decode(torch.tensor([[out[-1]]]), cache=cache)
    return out


def _prompts(lengths: List[int], seed: int = 0) -> List[List[int]]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB_SIZE, (n,), generator=gen).tolist() for n in lengths]


def _run(scheduler, prompts, max_new) -> List[Request]:
    requests = [Request(f"r{i}", "", p, max_new_tokens=n, temperature=0.0) for i, (p, n) in enumerate(zip(prompts, max_new))]
    for req in requests:
        scheduler.add_request(req)
    scheduler.run_until_complete()
    return requests


@pytest.fixture
def forward_token_counts(monkeypatch):
    counts: List[List[int]] = []
    real = scheduler_module.batched_forward

    def recording(backend, caches, new_tokens, pad_token_id=0):
        counts.append([len(t) for t in new_tokens])
        return real(backend, caches, new_tokens, pad_token_id=pad_token_id)

    monkeypatch.setattr(scheduler_module, "batched_forward", recording)
    return counts


@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
@pytest.mark.parametrize("paged", [False, True])
def test_chunked_prefill_matches_sequential_greedy_and_respects_budget(model_name, paged, forward_token_counts):
    backend = backend_for(model_name)
    prompts = _prompts([3, 9, 5, 12])
    max_new = [5, 4, 6, 3]
    expected = [_greedy(backend, p, n) for p, n in zip(prompts, max_new)]

    kv = PagedKVCacheManager(PagedKVPool(64, 4)) if paged else KVCacheManager()
    scheduler = ContinuousBatchingScheduler(backend, kv, max_batch_size=4, max_prefill_tokens=4)
    requests = _run(scheduler, prompts, max_new)

    assert [r.generated_token_ids for r in requests] == expected
    prefill_passes = [c for c in forward_token_counts if any(n > 1 for n in c)]
    assert prefill_passes and all(sum(c) <= 4 for c in prefill_passes)


def test_long_prompt_does_not_stall_running_decode():
    backend = backend_for("gpt2")
    scheduler = ContinuousBatchingScheduler(backend, KVCacheManager(), max_batch_size=2, max_prefill_tokens=4)
    short, long_prompt = _prompts([3, 40], seed=1)
    a = Request("a", "", short, max_new_tokens=30, temperature=0.0)
    scheduler.add_request(a)
    scheduler.step()
    b = Request("b", "", long_prompt, max_new_tokens=2, temperature=0.0)
    scheduler.add_request(b)
    before = len(a.generated_token_ids)
    for step in range(1, 10):  # 40 prompt tokens at 4 per step: b prefills for 10 steps
        scheduler.step()
        assert len(a.generated_token_ids) == before + step
        assert b.generated_token_ids == []
    scheduler.step()  # last chunk: b samples its first token, then joins this step's decode pass
    assert len(b.generated_token_ids) == 2
    scheduler.run_until_complete()
    assert a.generated_token_ids == _greedy(backend, short, 30)
    assert b.generated_token_ids == _greedy(backend, long_prompt, 2)


@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("paged_attention", [False, True])
@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
def test_preemption_under_kv_pressure_preserves_outputs(model_name, paged_attention, prefix_caching):
    backend = backend_for(model_name)
    prompts = _prompts([6, 9, 5, 7, 8], seed=2)
    max_new = [14, 10, 12, 9, 11]
    expected = [_greedy(backend, p, n) for p, n in zip(prompts, max_new)]
    if paged_attention:
        backend.enable_paged_attention("torch")

    # 10 blocks x 4 tokens = 40 slots; the five requests need up to 102 between them.
    pool = PagedKVPool(num_blocks=10, block_size=4)
    kv = PagedKVCacheManager(pool, enable_prefix_caching=prefix_caching)
    scheduler = ContinuousBatchingScheduler(
        backend, kv, max_batch_size=5, kv_reservation="on_demand", max_prefill_tokens=8
    )
    requests = _run(scheduler, prompts, max_new)

    assert all(r.status == RequestStatus.COMPLETED for r in requests)
    assert [r.generated_token_ids for r in requests] == expected
    assert scheduler.num_preemptions > 0
    assert pool.allocator.get_num_free_blocks() == pool.num_blocks


def test_on_demand_admits_more_than_worst_case_reservation():
    backend = backend_for("gpt2")
    prompts = _prompts([4, 4, 4, 4], seed=3)

    def admitted_after_one_step(policy: str) -> int:
        kv = PagedKVCacheManager(PagedKVPool(num_blocks=8, block_size=4))  # 32 slots
        scheduler = ContinuousBatchingScheduler(backend, kv, max_batch_size=4, kv_reservation=policy)
        for i, p in enumerate(prompts):
            scheduler.add_request(Request(f"r{i}", "", p, max_new_tokens=12, temperature=0.0))  # 16 positions each
        scheduler.step()
        return len(scheduler.running_requests)

    assert admitted_after_one_step("worst_case") == 2
    assert admitted_after_one_step("on_demand") == 4


def test_default_policy_never_preempts():
    backend = backend_for("gpt2")
    kv = PagedKVCacheManager(PagedKVPool(num_blocks=10, block_size=4))
    scheduler = ContinuousBatchingScheduler(backend, kv, max_batch_size=5)
    requests = _run(scheduler, _prompts([6, 9, 5], seed=4), [14, 10, 12])
    assert all(r.status == RequestStatus.COMPLETED for r in requests)
    assert scheduler.num_preemptions == 0


def test_invalid_policy_arguments_are_rejected():
    backend = backend_for("gpt2")
    with pytest.raises(ValueError, match="kv_reservation"):
        ContinuousBatchingScheduler(backend, KVCacheManager(), kv_reservation="lazy")
    with pytest.raises(ValueError, match="max_prefill_tokens"):
        ContinuousBatchingScheduler(backend, KVCacheManager(), max_prefill_tokens=0)
