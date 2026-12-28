"""Paged-attention kernels and the in-place paged decode path must match dense attention."""

from typing import List

import pytest
import torch

from microgen.runtime.batched_cache import batched_forward
from microgen.runtime.kv_cache import KVCacheState
from microgen.runtime.paged_attention import (
    ATTENTION_IMPLEMENTATION,
    PAGED_ATTENTION_KERNELS,
    available_paged_attention_kernels,
    select_paged_attention_kernel,
)
from microgen.runtime.paged_kv import PagedKVCache, PagedKVCacheManager, PagedKVPool
from microgen.scheduler import ContinuousBatchingScheduler, Request
from tests.model_fixtures import VOCAB_SIZE, backend_for, kernel_device

KERNELS = sorted(available_paged_attention_kernels())


def _dense_attention(query, keys: List[torch.Tensor], values: List[torch.Tensor], scale: float) -> torch.Tensor:
    """query (B, Hq, D); keys[b] / values[b] (T_b, Hkv, D)."""
    out = []
    for row, (k, v) in enumerate(zip(keys, values)):
        groups = query.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        scores = torch.einsum("hd,thd->ht", query[row], k) * scale
        out.append(torch.einsum("ht,thd->hd", torch.softmax(scores, dim=-1), v))
    return torch.stack(out)


@pytest.mark.parametrize("kernel_name", KERNELS)
@pytest.mark.parametrize("block_size,head_dim", [(4, 16), (3, 12)])
def test_kernel_matches_dense_attention_over_scattered_blocks(kernel_name, block_size, head_dim):
    gen = torch.Generator().manual_seed(0)
    num_blocks, q_heads, kv_heads = 16, 4, 2
    lengths = [1, block_size, block_size + 1, 3 * block_size + 2]
    key_pool = torch.randn(num_blocks, block_size, kv_heads, head_dim, generator=gen)
    value_pool = torch.randn(num_blocks, block_size, kv_heads, head_dim, generator=gen)
    # Non-contiguous, out-of-order block assignment, as after churn in a real pool.
    order = torch.randperm(num_blocks, generator=gen).tolist()
    tables, keys, values = [], [], []
    for length in lengths:
        n = -(-length // block_size)
        blocks, order = order[:n], order[n:]
        tables.append(blocks)
        keys.append(key_pool[blocks].reshape(-1, kv_heads, head_dim)[:length])
        values.append(value_pool[blocks].reshape(-1, kv_heads, head_dim)[:length])
    width = max(len(t) for t in tables)
    block_tables = torch.tensor([t + [0] * (width - len(t)) for t in tables], dtype=torch.int32)
    context_lens = torch.tensor(lengths, dtype=torch.int32)
    query = torch.randn(len(lengths), q_heads, head_dim, generator=gen)
    scale = head_dim**-0.5

    device = kernel_device(kernel_name)
    got = PAGED_ATTENTION_KERNELS[kernel_name](
        query.to(device), key_pool.to(device), value_pool.to(device), block_tables.to(device), context_lens.to(device), scale
    )
    torch.testing.assert_close(got.cpu(), _dense_attention(query, keys, values, scale), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled Triton in half precision needs a GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_compiled_triton_kernel_in_half_precision(dtype):
    gen = torch.Generator().manual_seed(1)
    block_size, q_heads, kv_heads, head_dim = 16, 12, 4, 64
    lengths = [1, 17, 100, 511]
    num_blocks = sum(-(-n // block_size) for n in lengths)
    key_pool = torch.randn(num_blocks, block_size, kv_heads, head_dim, generator=gen)
    value_pool = torch.randn(num_blocks, block_size, kv_heads, head_dim, generator=gen)
    order = torch.randperm(num_blocks, generator=gen).tolist()
    tables, keys, values = [], [], []
    for length in lengths:
        n = -(-length // block_size)
        blocks, order = order[:n], order[n:]
        tables.append(blocks)
        keys.append(key_pool[blocks].reshape(-1, kv_heads, head_dim)[:length])
        values.append(value_pool[blocks].reshape(-1, kv_heads, head_dim)[:length])
    width = max(len(t) for t in tables)
    block_tables = torch.tensor([t + [0] * (width - len(t)) for t in tables], dtype=torch.int32)
    query = torch.randn(len(lengths), q_heads, head_dim, generator=gen)
    scale = head_dim**-0.5

    got = available_paged_attention_kernels()["triton"](
        query.cuda().to(dtype), key_pool.cuda().to(dtype), value_pool.cuda().to(dtype),
        block_tables.cuda(), torch.tensor(lengths, dtype=torch.int32).cuda(), scale,
    )
    assert got.dtype == dtype
    reference = _dense_attention(query.to(dtype).float(), [k.to(dtype).float() for k in keys], [v.to(dtype).float() for v in values], scale)
    torch.testing.assert_close(got.float().cpu(), reference, atol=2e-2, rtol=2e-2)


def _reference_greedy(backend, prompt: List[int], steps: int) -> List[int]:
    cache = KVCacheState()
    logits, _ = backend.prefill(torch.tensor([prompt]), cache=cache)
    tokens = []
    for _ in range(steps):
        tokens.append(int(logits.argmax()))
        logits, _ = backend.decode(torch.tensor([[tokens[-1]]]), cache=cache)
    return tokens


@pytest.mark.parametrize("kernel_name", KERNELS)
@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
def test_paged_decode_matches_gather_path_logits(kernel_name, model_name):
    gen = torch.Generator().manual_seed(4)
    prompts = [torch.randint(0, VOCAB_SIZE, (n,), generator=gen).tolist() for n in (3, 4, 5, 11)]

    def run(enable: bool) -> List[torch.Tensor]:
        backend = backend_for(model_name, device=kernel_device(kernel_name))
        if enable:
            backend.enable_paged_attention(kernel_name)
        pool = PagedKVPool(num_blocks=32, block_size=4)
        caches = [PagedKVCache(pool, f"s{i}") for i in range(len(prompts))]
        for cache, prompt in zip(caches, prompts):
            cache.reserve(len(prompt) + 6)
        logits = batched_forward(backend, caches, prompts)
        steps = [logits]
        for _ in range(6):
            logits = batched_forward(backend, caches, [[t] for t in logits.argmax(-1).tolist()])
            steps.append(logits)
        assert [c.get_seq_length(0) for c in caches] == [len(p) + 6 for p in prompts]
        return steps

    for gathered, paged in zip(run(False), run(True)):
        torch.testing.assert_close(paged, gathered, atol=1e-5, rtol=0)


@pytest.mark.parametrize("kernel_name", KERNELS)
@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
def test_scheduler_with_paged_attention_matches_sequential_greedy(kernel_name, model_name):
    backend = backend_for(model_name, device=kernel_device(kernel_name))
    gen = torch.Generator().manual_seed(5)
    prompts = [torch.randint(0, VOCAB_SIZE, (n,), generator=gen).tolist() for n in (3, 8, 5, 13)]
    max_new = [7, 4, 9, 6]
    expected = [_reference_greedy(backend, p, n) for p, n in zip(prompts, max_new)]

    backend.enable_paged_attention(kernel_name)
    scheduler = ContinuousBatchingScheduler(backend, PagedKVCacheManager(PagedKVPool(64, 4)), max_batch_size=3)
    requests = [Request(f"r{i}", "", p, max_new_tokens=n, temperature=0.0) for i, (p, n) in enumerate(zip(prompts, max_new))]
    for req in requests:
        scheduler.add_request(req)
    scheduler.run_until_complete()
    assert [r.generated_token_ids for r in requests] == expected


@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
def test_enabling_paged_attention_leaves_contiguous_batches_unchanged(model_name):
    gen = torch.Generator().manual_seed(6)
    prompts = [torch.randint(0, VOCAB_SIZE, (n,), generator=gen).tolist() for n in (2, 7, 4)]

    def run(enable: bool) -> List[torch.Tensor]:
        backend = backend_for(model_name)
        if enable:
            backend.enable_paged_attention("torch")
            assert backend.model.config._attn_implementation == ATTENTION_IMPLEMENTATION
        caches = [KVCacheState() for _ in prompts]
        logits = batched_forward(backend, caches, prompts)  # left padding: needs the mask
        out = [logits]
        for _ in range(3):
            logits = batched_forward(backend, caches, [[t] for t in logits.argmax(-1).tolist()])
            out.append(logits)
        return out

    for base, switched in zip(run(False), run(True)):
        torch.testing.assert_close(switched, base, atol=1e-5, rtol=0)


def test_kernel_selection_is_explicit():
    assert select_paged_attention_kernel("auto", torch.device("cpu"))[0] == "torch"
    with pytest.raises(ValueError, match="not available"):
        select_paged_attention_kernel("cuda-graphs", torch.device("cpu"))


def test_paged_metadata_requires_enabled_backend():
    backend = backend_for("gpt2")
    with pytest.raises(RuntimeError, match="enable_paged_attention"):
        backend.forward(torch.tensor([[1]]), paged_attention=object())


def test_decode_steps_run_the_kernel_and_prefill_does_not(monkeypatch):
    calls: List[int] = []
    reference = PAGED_ATTENTION_KERNELS["torch"]

    def counting(query, *args):
        calls.append(query.shape[0])
        return reference(query, *args)

    monkeypatch.setitem(PAGED_ATTENTION_KERNELS, "torch", counting)
    backend = backend_for("gpt2")  # 2 layers
    backend.enable_paged_attention("torch")
    pool = PagedKVPool(num_blocks=16, block_size=4)
    caches = [PagedKVCache(pool, "a"), PagedKVCache(pool, "b")]
    for cache in caches:
        cache.reserve(12)
    logits = batched_forward(backend, caches, [[1, 2, 3], [4, 5, 6, 7, 8]])
    assert calls == []  # prefill uses the gather path
    batched_forward(backend, caches, [[t] for t in logits.argmax(-1).tolist()])
    assert calls == [2, 2]  # one kernel call per layer, batch of 2
