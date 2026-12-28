"""Shared single-request execution loop for the experiment scripts.

Every experiment that times prefill and decode for one request at a time goes through
`run_greedy_request`, so that prefix reuse and paged KV storage are exercised by the
library implementations (`restore_prefix` / `snapshot_prefix`, `PagedKVCache`) rather
than re-implemented per script.
"""

from dataclasses import dataclass, field
import time
from typing import Any, List, Optional

import torch

from microgen.caching.prefix_cache import PrefixKVCache, restore_prefix, snapshot_prefix
from microgen.devices.base import Device


@dataclass
class RequestTiming:
    """Wall-clock timings (device-synchronized) for one request."""

    ttft_ms: float
    decode_ms: List[float] = field(default_factory=list)
    reused_prefix_tokens: int = 0

    @property
    def prefix_hit(self) -> bool:
        return self.reused_prefix_tokens > 0

    @property
    def mean_tpot_ms(self) -> float:
        return sum(self.decode_ms) / len(self.decode_ms) if self.decode_ms else 0.0


def check_fits_context(backend: Any, prompt_len: int, max_new_tokens: int) -> None:
    """Fail loudly instead of indexing past the model's position table."""
    limit = backend.max_sequence_length
    if limit is not None and prompt_len + max_new_tokens > limit:
        raise ValueError(
            f"Request needs {prompt_len + max_new_tokens} positions but the model supports {limit}."
        )


def run_greedy_request(
    backend: Any,
    device: Device,
    prompt_ids: List[int],
    max_new_tokens: int,
    cache: Any,
    prefix_cache: Optional[PrefixKVCache] = None,
    cache_prefix_len: int = 0,
) -> RequestTiming:
    """Prefill (reusing a cached prefix if available) then greedily decode `max_new_tokens - 1` steps.

    TTFT covers prefix restoration plus the prefill forward pass. When `prefix_cache` is
    given and `cache_prefix_len > 0`, the first `cache_prefix_len` prompt tokens are stored
    for later requests after TTFT is measured, mirroring a system-prompt cache.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty.")
    check_fits_context(backend, len(prompt_ids), max_new_tokens)
    torch_device = device.torch_device

    device.synchronize()
    t0 = time.perf_counter()
    reused = 0
    if prefix_cache is not None:
        match = prefix_cache.match_prefix(prompt_ids)
        if match is not None:
            # Keep one prompt token to run so the forward pass yields next-token logits.
            reused = min(match[0], len(prompt_ids) - 1)
            if reused > 0:
                restore_prefix(match[1], cache, reused)
    remaining = torch.tensor([prompt_ids[reused:]], dtype=torch.long, device=torch_device)
    logits, cache = backend.prefill(remaining, cache=cache)
    device.synchronize()
    timing = RequestTiming(ttft_ms=(time.perf_counter() - t0) * 1000.0, reused_prefix_tokens=reused)

    if prefix_cache is not None and cache_prefix_len > 0:
        prefix = prompt_ids[:cache_prefix_len]
        if not prefix_cache.contains(prefix):
            prefix_cache.insert(prefix, snapshot_prefix(cache, cache_prefix_len))

    current = torch.argmax(logits, dim=-1, keepdim=True)
    for _ in range(max_new_tokens - 1):
        t0 = time.perf_counter()
        logits, cache = backend.decode(current, cache=cache)
        device.synchronize()
        timing.decode_ms.append((time.perf_counter() - t0) * 1000.0)
        current = torch.argmax(logits, dim=-1, keepdim=True)
    return timing


def shared_prefix_length(prompts: List[List[int]]) -> int:
    """Length of the longest token prefix common to every prompt (the cacheable system prompt)."""
    if not prompts:
        return 0
    first = prompts[0]
    length = len(first)
    for prompt in prompts[1:]:
        limit = min(length, len(prompt))
        common = 0
        while common < limit and prompt[common] == first[common]:
            common += 1
        length = common
    return length
