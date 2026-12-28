"""Continuous batching scheduler contracts: equivalence, real batching, capacity, prefix reuse, failures."""

import threading
from typing import Dict, List

import pytest
import torch

from microgen.caching import PrefixKVCache
from microgen.runtime.kv_cache import KVCacheManager, KVCacheState
from microgen.runtime.paged_kv import PagedKVCacheManager, PagedKVPool
from microgen.scheduler import ContinuousBatchingScheduler, Request, RequestStatus
from tests.model_fixtures import VOCAB_SIZE, backend_for


def _greedy_reference(backend, prompt: List[int], max_new_tokens: int) -> List[int]:
    cache = KVCacheState()
    logits, _ = backend.prefill(torch.tensor([prompt]), cache=cache)
    out: List[int] = []
    for _ in range(max_new_tokens):
        token = int(logits.argmax())
        out.append(token)
        logits, _ = backend.decode(torch.tensor([[token]]), cache=cache)
    return out


def _prompts(count: int, seed: int = 3) -> List[List[int]]:
    gen = torch.Generator().manual_seed(seed)
    lengths = [3, 9, 5, 12, 7, 4][:count]
    return [torch.randint(0, VOCAB_SIZE, (n,), generator=gen).tolist() for n in lengths]


def _requests(prompts: List[List[int]], max_new: List[int]) -> List[Request]:
    return [
        Request(request_id=f"r{i}", prompt="", prompt_ids=p, max_new_tokens=n, temperature=0.0)
        for i, (p, n) in enumerate(zip(prompts, max_new))
    ]


class CountingBackend:
    """Delegates to a real backend and counts forward passes."""

    def __init__(self, backend) -> None:
        self._backend = backend
        self.forward_batch_sizes: List[int] = []

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def forward(self, input_ids, attention_mask=None, cache=None, position_ids=None, **kwargs):
        self.forward_batch_sizes.append(int(input_ids.shape[0]))
        return self._backend.forward(input_ids, attention_mask, cache, position_ids, **kwargs)


@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
@pytest.mark.parametrize("paged", [False, True])
def test_scheduler_matches_sequential_greedy_and_batches_forward_passes(model_name, paged):
    backend = backend_for(model_name)
    prompts = _prompts(5)
    max_new = [6, 3, 8, 5, 4]
    expected = {f"r{i}": _greedy_reference(backend, p, n) for i, (p, n) in enumerate(zip(prompts, max_new))}

    counting = CountingBackend(backend)
    kv = PagedKVCacheManager(PagedKVPool(num_blocks=64, block_size=4)) if paged else KVCacheManager()
    scheduler = ContinuousBatchingScheduler(counting, kv, max_batch_size=3)
    for req in _requests(prompts, max_new):
        scheduler.add_request(req)
    completed = scheduler.run_until_complete()

    assert {r.request_id: r.generated_token_ids for r in completed} == expected
    assert all(r.finish_reason == "length" for r in completed)
    assert kv.active_requests_count() == 0
    # Real batching: some forward pass carried several requests, and far fewer passes ran
    # than the sum of per-request steps (26 tokens across 5 requests).
    assert max(counting.forward_batch_sizes) == 3
    assert len(counting.forward_batch_sizes) < sum(max_new)
    if paged:
        assert kv.pool.allocator.get_num_free_blocks() == 64


def test_paged_scheduler_applies_back_pressure_and_rejects_oversized_requests():
    backend = backend_for("gpt2")
    prompts = _prompts(4)
    # Each request reserves ceil((prompt + 4) / 4) blocks; 8 blocks admit at most two at a time.
    kv = PagedKVCacheManager(PagedKVPool(num_blocks=8, block_size=4))
    scheduler = ContinuousBatchingScheduler(backend, kv, max_batch_size=4)
    for req in _requests(prompts, [4, 4, 4, 4]):
        scheduler.add_request(req)
    oversized = Request("big", "", list(range(40)), max_new_tokens=4, temperature=0.0)
    scheduler.add_request(oversized)

    peak_running = 0
    finished: List[Request] = []
    while scheduler.has_work():
        finished.extend(scheduler.step())
        peak_running = max(peak_running, len(scheduler.running_requests))

    statuses: Dict[str, RequestStatus] = {r.request_id: r.status for r in finished}
    assert statuses["big"] == RequestStatus.FAILED
    assert "can ever hold" in (oversized.error_message or "")
    assert [statuses[f"r{i}"] for i in range(4)] == [RequestStatus.COMPLETED] * 4
    assert peak_running < 4
    assert kv.pool.allocator.get_num_free_blocks() == 8


def test_prefix_cache_reuse_preserves_outputs_and_entries():
    backend = backend_for("llama")
    system = _prompts(1, seed=7)[0] * 2  # 6 shared tokens
    prompts = [system + [5, 6], system + [5, 6], system + [9]]
    expected = [_greedy_reference(backend, p, 5) for p in prompts]

    prefix_cache = PrefixKVCache(max_capacity=8)
    scheduler = ContinuousBatchingScheduler(backend, KVCacheManager(), max_batch_size=1, prefix_cache=prefix_cache)
    outputs = []
    for i, prompt in enumerate(prompts):
        req = Request(f"p{i}", "", prompt, max_new_tokens=5, temperature=0.0)
        scheduler.add_request(req)
        scheduler.run_until_complete()
        outputs.append(req.generated_token_ids)

    assert outputs == expected
    # Request 1 repeats request 0's prompt: all but its last token come from the cache.
    assert scheduler.prefix_hits == 1
    assert scheduler.prefix_tokens_reused == len(prompts[1]) - 1
    entry = prefix_cache.match_prefix(prompts[0])
    assert entry is not None and entry[1].get_seq_length() == len(prompts[0])


def test_forward_failure_fails_only_that_batch_and_scheduler_keeps_serving():
    backend = backend_for("gpt2")

    class FlakyBackend(CountingBackend):
        fail_next = True

        def forward(self, *args, **kwargs):
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("simulated device error")
            return super().forward(*args, **kwargs)

    kv = KVCacheManager()
    scheduler = ContinuousBatchingScheduler(FlakyBackend(backend), kv, max_batch_size=2)
    doomed = Request("doomed", "", [1, 2, 3], max_new_tokens=3, temperature=0.0)
    scheduler.add_request(doomed)
    scheduler.step()
    assert doomed.status == RequestStatus.FAILED
    assert "simulated device error" in (doomed.error_message or "")
    assert kv.active_requests_count() == 0

    healthy = Request("healthy", "", [1, 2, 3], max_new_tokens=3, temperature=0.0)
    scheduler.add_request(healthy)
    scheduler.run_until_complete()
    assert healthy.status == RequestStatus.COMPLETED
    assert healthy.generated_token_ids == _greedy_reference(backend, [1, 2, 3], 3)


def test_cancel_running_request_releases_its_cache():
    backend = backend_for("gpt2")
    kv = KVCacheManager()
    scheduler = ContinuousBatchingScheduler(backend, kv, max_batch_size=2)
    req = Request("c", "", [1, 2, 3], max_new_tokens=50, temperature=0.0)
    scheduler.add_request(req)
    scheduler.step()
    assert kv.active_requests_count() == 1

    assert scheduler.cancel("c") is True
    scheduler.step()
    assert req.status == RequestStatus.CANCELLED
    assert req.finish_reason == "cancelled"
    assert kv.active_requests_count() == 0
    assert not scheduler.has_work()


def test_empty_prompt_fails_instead_of_crashing():
    scheduler = ContinuousBatchingScheduler(backend_for("gpt2"), KVCacheManager())
    req = Request("e", "", [], max_new_tokens=3)
    scheduler.add_request(req)
    scheduler.run_until_complete()
    assert req.status == RequestStatus.FAILED
    assert "empty" in (req.error_message or "")


def test_run_forever_serves_until_shutdown_and_notifies_progress():
    scheduler = ContinuousBatchingScheduler(backend_for("gpt2"), KVCacheManager())
    done = threading.Event()
    req = Request("bg", "", [1, 2, 3], max_new_tokens=4, temperature=0.0)
    req.on_update = lambda: done.set() if req.is_finished else None

    thread = threading.Thread(target=scheduler.run_forever, daemon=True)
    thread.start()
    scheduler.add_request(req)
    assert done.wait(timeout=30)
    assert req.status == RequestStatus.COMPLETED

    scheduler.shutdown()
    thread.join(timeout=30)
    assert not thread.is_alive()


def test_over_context_requests_fail_alone_without_breaking_their_batch():
    backend = backend_for("gpt2")  # n_positions = 128
    healthy_prompts = _prompts(2)
    expected = [_greedy_reference(backend, p, 5) for p in healthy_prompts]

    scheduler = ContinuousBatchingScheduler(backend, KVCacheManager(), max_batch_size=4)
    healthy = _requests(healthy_prompts, [5, 5])
    too_long_prompt = Request("prompt-120", "", [1] * 120, max_new_tokens=20, temperature=0.0)
    grows_too_long = Request("prompt-100", "", [2] * 100, max_new_tokens=40, temperature=0.0)
    for req in [healthy[0], too_long_prompt, healthy[1], grows_too_long]:
        scheduler.add_request(req)
    scheduler.run_until_complete()

    for req in (too_long_prompt, grows_too_long):
        assert req.status == RequestStatus.FAILED
        assert req.error_type == "invalid_request"
        assert "128-position context" in (req.error_message or "")
    assert [r.status for r in healthy] == [RequestStatus.COMPLETED] * 2
    assert [r.generated_token_ids for r in healthy] == expected


@pytest.mark.parametrize("paged", [False, True])
def test_prefix_hits_and_misses_share_one_prefill_batch(paged):
    backend = backend_for("llama")
    base = _prompts(1, seed=11)[0] + [7, 8, 9]  # 6 tokens
    seed_prompt = base
    batch_prompts = [base, base + [3, 4, 5, 6], _prompts(1, seed=12)[0]]  # repeat, extension, cold
    expected = [_greedy_reference(backend, p, 6) for p in batch_prompts]

    kv = PagedKVCacheManager(PagedKVPool(num_blocks=32, block_size=4)) if paged else KVCacheManager()
    counting = CountingBackend(backend)
    scheduler = ContinuousBatchingScheduler(counting, kv, max_batch_size=3, prefix_cache=PrefixKVCache())
    scheduler.add_request(Request("seed", "", seed_prompt, max_new_tokens=2, temperature=0.0))
    scheduler.run_until_complete()

    counting.forward_batch_sizes.clear()
    requests = [Request(f"b{i}", "", p, max_new_tokens=6, temperature=0.0) for i, p in enumerate(batch_prompts)]
    for req in requests:
        scheduler.add_request(req)
    scheduler.run_until_complete()

    assert [r.generated_token_ids for r in requests] == expected
    assert counting.forward_batch_sizes[0] == 3  # all three prefilled in one pass
    # Repeat reuses 5 of its 6 tokens; the extension reuses all 6 cached tokens of `base`.
    assert scheduler.prefix_hits == 2
    assert scheduler.prefix_tokens_reused == 5 + 6
